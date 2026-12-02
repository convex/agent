import { v, type ObjectType } from "convex/values";
import type { FunctionHandle } from "convex/server";
import type { Doc, Id } from "./_generated/dataModel.js";
import {
  internalMutation,
  mutation,
  type MutationCtx,
} from "./_generated/server.js";
import {
  addMessagesArgs,
  addMessagesHandler,
  endOrphanedReply,
  orderedMessagesStream,
  pendingAt,
  publicMessage,
  reportSavedMessages,
  restartPending,
  writeMessage,
} from "./messages.js";
import {
  convexValueSize,
  createStream,
  getInScope,
  settleStream,
} from "./streams.js";
import type { MessageDoc } from "../validators.js";

// The durable module: a turn is answered by the one generation its job hands
// the turn's handle. Nothing here infers which generation that is.

export const REFUSED = "The turn ended or was retried";
const USED =
  "This turn's handle has a generation open or answered: pass it to one generation at a time";
const UNANSWERED = "The generation returned without answering";
const RESTARTING = "Restarting";
// How many times a retry runs a turn's job again.
const MAX_RETRIES = 2;
const MAX_RECORD_BYTES_PER_DELETE = 1024 * 1024;

type Args = ObjectType<typeof addMessagesArgs>;
type Turn = Doc<"turns">;
type Saved = {
  messages: MessageDoc[];
  streamId?: Id<"streamingMessages">;
  resume?: unknown;
};

const handleOf = (turnId: Id<"turns">, attempt: number) =>
  `${turnId}#${attempt}`;
const stepKey = (turnId: Id<"turns">, step: number) => `${turnId}:${step}`;

/**
 * The turn a handle names, read in the caller's thread: another thread's reads
 * as missing. "stale" is an earlier attempt's handle.
 */
async function turnOf(
  ctx: MutationCtx,
  handle: string | undefined,
  threadId: Id<"threads">,
): Promise<Turn | "stale" | null> {
  if (!handle) return null;
  const [id, attempt] = handle.split("#");
  const turnId = ctx.db.normalizeId("turns", id);
  const turn = turnId && (await getInScope(ctx, "turns", turnId, { threadId }));
  if (!turn) return null;
  return turn.attempt === Number(attempt) ? turn : "stale";
}

/**
 * The job's state when it never recorded its return. A missing row is
 * crashed: a running job always has its row, and a job that returned
 * recorded so before its row could expire. A job that succeeded without
 * recording (an action that is not a generateAction) returned.
 */
async function jobState(
  ctx: MutationCtx,
  jobId?: Id<"_scheduled_functions">,
): Promise<"running" | "returned" | "crashed"> {
  const job = jobId && (await ctx.db.system.get("_scheduled_functions", jobId));
  const kind = job ? job.state.kind : "missing";
  if (kind === "pending" || kind === "inProgress") return "running";
  return kind === "success" ? "returned" : "crashed";
}

/**
 * The rows the turn's generations wrote in its current segment (after an
 * approval, its continuation's), in order. Rows saved by hand with the handle
 * have no step: they are never a step's output.
 */
function rowsAt(
  ctx: MutationCtx,
  at: { threadId: Id<"threads">; order: number },
) {
  return orderedMessagesStream(ctx, {
    threadId: at.threadId,
    sortOrder: "asc",
    startOrder: at.order,
    startOrderBound: "eq",
  }).collect();
}

function segmentOf(rows: Doc<"messages">[], turn: Turn) {
  return rows.filter(
    (row) =>
      row.turnId === turn._id &&
      row.step !== undefined &&
      row.step >= turn.firstStep,
  );
}

/**
 * The rows at a turn's order that other turns wrote. Its generations don't
 * read them: like the AI SDK's regenerate, a turn answers its prompt, not
 * another turn's answer to it. A turn at another turn's row continues that
 * turn, and reads its rows.
 */
async function othersAt(ctx: MutationCtx, turn: Turn, rows: Doc<"messages">[]) {
  const lineage = new Set<Id<"turns">>();
  let t: Turn | null = turn;
  while (t && !lineage.has(t._id)) {
    lineage.add(t._id);
    t = t.follows ? await ctx.db.get("turns", t.follows) : null;
  }
  return rows
    .filter((row) => row.turnId !== undefined && !lineage.has(row.turnId))
    .map((row) => row._id);
}

function schedule(
  ctx: MutationCtx,
  turn: Pick<Turn, "threadId" | "action" | "promptMessageId" | "userId"> & {
    anchorMessageId?: Id<"messages">;
  },
  turnId: Id<"turns">,
  attempt: number,
): Promise<Id<"_scheduled_functions">> {
  // The app's generateAction: it records its own return (returned).
  return ctx.scheduler.runAfter(0, turn.action as FunctionHandle<"action">, {
    threadId: turn.threadId,
    promptMessageId: turn.anchorMessageId ?? turn.promptMessageId,
    turn: handleOf(turnId, attempt),
    userId: turn.userId,
  });
}

/**
 * Ends a row. A stop never reads the deltas of a stream its writer may still
 * be writing: it aborts the stream and takes the handle off the row, and the
 * row ends at the writer's next save, when its job returns, or when the
 * aborted stream is deleted, which ends it even if the job crashed.
 */
async function endRow(
  ctx: MutationCtx,
  row: Doc<"messages">,
  reason: string,
  stopsWriter: boolean,
) {
  const stream = row.streamId
    ? await ctx.db.get("streamingMessages", row.streamId)
    : null;
  // A stream a stop just aborted is ended the same way: the writer's save
  // carries its unflushed tail, as a plain generation's does.
  if (stopsWriter && stream && stream.state.kind !== "finished") {
    if (stream.state.kind === "streaming") {
      await settleStream(ctx, stream, { kind: "aborted", reason });
    }
    await writeMessage(ctx, row, { generationId: undefined });
    return;
  }
  await endOrphanedReply(ctx, row, reason);
}

/**
 * The turn's open rows end with the outcome's reason; the turn ends, and
 * its job, if queued, never starts. The Agent call that ends it hears the
 * rows it ends; otherwise the sender's Agent does.
 */
async function endTurn(
  ctx: MutationCtx,
  turn: Turn,
  kind: string,
  reason: string,
  how: { stop?: boolean; hook?: string; running?: boolean } = {},
) {
  const hook = how.hook ?? turn.onSaveMessages;
  // Ended first: the rows it ends report to the outcome's hook.
  await ctx.db.patch("turns", turn._id, {
    status: "ended",
    outcome: { kind, reason, onSaveMessages: hook },
  });
  // The job's own return needs no cancel. A queued job is no writer.
  const job =
    turn.jobId && !how.running
      ? await ctx.db.system.get("_scheduled_functions", turn.jobId)
      : null;
  if (job?.state.kind === "pending") await ctx.scheduler.cancel(job._id);
  const stopsWriter = !!how.stop && job?.state.kind === "inProgress";
  for (const row of await pendingAt(ctx, turn)) {
    if (row.turnId === turn._id) {
      await endRow(ctx, row, reason, stopsWriter);
    }
  }
}

/**
 * A generateAction's return, recorded by the action itself. A job that
 * threw leaves a failed turn a retry may run again, unless its generation
 * failed for good. One that returned after a retryable failure is failed,
 * unless something saved with the handle answered after it.
 */
export const returned = mutation({
  args: {
    threadId: v.id("threads"),
    turn: v.string(),
    error: v.optional(v.string()),
  },
  returns: v.object({ unused: v.boolean() }),
  handler: async (ctx, args): Promise<{ unused: boolean }> => {
    const turn = await turnOf(ctx, args.turn, args.threadId);
    if (!turn || turn === "stale") return { unused: false };
    if (turn.status === "ended") {
      // A stopped reply its writer left: the job is done writing it.
      await endStopped(ctx, turn);
      return { unused: false };
    }
    if (turn.status === "waiting") return { unused: false };
    const unused =
      turn.used !== turn.attempt && turn.handSaved !== turn.attempt;
    await endReturned(ctx, turn, args.error);
    return { unused };
  },
});

async function endReturned(ctx: MutationCtx, turn: Turn, error?: string) {
  const failure = turn.failure;
  const how = { running: true };
  if (failure?.kind === "final") {
    await endTurn(ctx, turn, "answered", failure.reason, how);
  } else if (error !== undefined) {
    await endTurn(ctx, turn, "failed", error, how);
  } else if (failure) {
    await endTurn(ctx, turn, "failed", failure.reason, how);
  } else {
    await endTurn(ctx, turn, "answered", UNANSWERED, how);
  }
}

/**
 * A write into a turn's row from anything but the generation holding
 * the handle on it. A handle of this turn that is not on the row is an
 * earlier or stopped attempt's; anyone else writes as on main.
 */
async function writeTurnRow(
  ctx: MutationCtx,
  row: Doc<"messages">,
  args: Args,
): Promise<Saved> {
  const handle = args.generationId;
  const own = handle?.startsWith(`${row.turnId}#`);
  // A pending turn row without a handle is one a stop took off its writer.
  const marked = row.status === "pending" && row.generationId === undefined;
  if (!own && !marked) {
    return addMessagesHandler(ctx, args, undefined, "plain", row);
  }
  const turn = await ctx.db.get("turns", row.turnId!);
  if (!own && turn && turn.status !== "ended") {
    return addMessagesHandler(ctx, args, undefined, "plain", row);
  }
  // A missing turn's rows are refused: its thread is being deleted.
  const stopped =
    turn?.status === "ended" &&
    (!own || handle === handleOf(turn._id, turn.attempt));
  if (!stopped) throw new Error(REFUSED);
  // A save into a reply a stop or delete ended while its generation ran
  // ends that reply, by handle or by hand; after the reply ended, its saves
  // return the row.
  if (row.status !== "pending") return { messages: [publicMessage(row)] };
  const reason = turn.outcome!.reason ?? "Stopped";
  const hook = turn.outcome!.onSaveMessages;
  const content = args.messages.filter((m) => m.status !== "pending");
  // The writer's content is the reply, its unflushed tail included; without
  // it, what the stream carried is (#531).
  if (content.length === 0) {
    await endOrphanedReply(ctx, row, reason);
    return { messages: [] };
  }
  return addMessagesHandler(
    ctx,
    {
      ...args,
      createStream: undefined,
      onSaveMessages: hook,
      messages: content.map((m) => ({
        ...m,
        status: "failed" as const,
        error: reason,
      })),
    },
    undefined,
    "plain",
    row,
  );
}

/**
 * The turn's replies a stop took off their writer end with the turn's
 * outcome, when their writer reports its end or its job returns.
 */
async function endStopped(ctx: MutationCtx, turn: Turn) {
  for (const row of await pendingAt(ctx, turn)) {
    if (row.turnId === turn._id && row.generationId === undefined) {
      await endOrphanedReply(ctx, row, turn.outcome?.reason ?? "Stopped");
    }
  }
}

export const endStoppedAt = internalMutation({
  args: { handle: v.string(), threadId: v.id("threads") },
  returns: v.null(),
  handler: async (ctx, { handle, threadId }): Promise<null> => {
    const turn = await turnOf(ctx, handle, threadId);
    if (turn && turn !== "stale" && turn.status === "ended") {
      await endStopped(ctx, turn);
    }
    return null;
  },
});

type Replay = { step: number; messages: MessageDoc[] }[];

function replayOf(rows: Doc<"messages">[], open?: number): Replay {
  const steps = new Map<number, MessageDoc[]>();
  for (const row of rows) {
    if (row.status !== "success" || row.step === open) continue;
    const list = steps.get(row.step!) ?? [];
    list.push(publicMessage(row));
    steps.set(row.step!, list);
  }
  return [...steps].map(([step, messages]) => ({ step, messages }));
}

function callsAt(ctx: MutationCtx, turnId: Id<"turns">, step: number) {
  return ctx.db
    .query("records")
    .withIndex("turnId_step", (q) => q.eq("turnId", turnId).eq("step", step))
    .collect()
    .then((records) =>
      records.map(({ toolCallId, toolName, input, output, content }) => ({
        toolCallId,
        toolName,
        input,
        output,
        content,
      })),
    );
}

/**
 * When a turn's prompt is a decision or tool output row, the step key of the
 * request it answers, found as search.ts's approvalContinuation finds it: the
 * row at its order that asked for those approvals or made those calls. The
 * approved calls the generation runs first record under this key, whichever
 * turn runs them, so a later turn at another decision of the same request
 * (or a send at a crashed continuation's decision) finds them and doesn't
 * run them again.
 */
function requestStepKeyOf(rows: Doc<"messages">[], promptId: Id<"messages">) {
  type Part = {
    type: string;
    approvalId?: string;
    toolCallId?: string;
  };
  const partsOf = (row: Doc<"messages">) =>
    Array.isArray(row.message?.content) ? (row.message.content as Part[]) : [];
  const prompt = rows.find((row) => row._id === promptId);
  if (prompt?.message?.role !== "tool") return undefined;
  const answered = new Set(
    partsOf(prompt).flatMap((p) =>
      p.type === "tool-approval-response" ? [p.approvalId] : [],
    ),
  );
  const outputs = new Set(
    partsOf(prompt).flatMap((p) =>
      p.type === "tool-result" ? [p.toolCallId] : [],
    ),
  );
  const request = rows
    .filter(
      (row) =>
        row.stepOrder < prompt.stepOrder &&
        row.message?.role === "assistant" &&
        partsOf(row).some(
          (p) =>
            (p.type === "tool-approval-request" &&
              answered.has(p.approvalId)) ||
            (p.type === "tool-call" && outputs.has(p.toolCallId)),
        ),
    )
    .at(-1);
  return request?.turnId && request.step !== undefined
    ? stepKey(request.turnId, request.step)
    : undefined;
}

/**
 * The begin of the generation holding the handle. Its rows are the
 * turn's: an earlier attempt's finished generation replays, and a crashed or
 * failed last step is adopted, its row pending again. Within one attempt the
 * handle opens one generation at a time: a later one adopts its failed step
 * (a fallback), and is refused while it is open or after it answered.
 */
async function begin(ctx: MutationCtx, args: Args): Promise<Saved> {
  const turn = await turnOf(ctx, args.turn, args.threadId);
  if (!turn || turn === "stale" || turn.status === "ended") {
    throw new Error(REFUSED);
  }
  const at = turn.anchorMessageId ?? turn.promptMessageId;
  if (
    (args.promptMessageId !== undefined && args.promptMessageId !== at) ||
    args.messages.length !== 1
  ) {
    throw new Error(
      "A turn's generation answers the turn's prompt: pass its promptMessageId and no new messages",
    );
  }
  const handle = args.turn!;
  const atOrder = await rowsAt(ctx, turn);
  // A segment's first generation has no rows yet.
  const rows = turn.used === undefined ? [] : segmentOf(atOrder, turn);
  const hidden = await othersAt(ctx, turn, atOrder);
  const requestStepKey = requestStepKeyOf(atOrder, at);
  await ctx.db.patch("turns", turn._id, {
    used: turn.attempt,
    failure: undefined,
  });
  const resume = (step: number, open?: number) => ({
    generationId: handle,
    step,
    stepKey: stepKey(turn._id, step),
    replay: replayOf(rows, open),
    ...(hidden.length > 0 ? { hidden } : {}),
    ...(requestStepKey ? { requestStepKey } : {}),
  });
  const last = rows.at(-1);
  const open =
    rows.find((r) => r.status === "pending") ??
    (last?.status === "failed" ? last : undefined);
  if (turn.used === turn.attempt && open?.status !== "failed") {
    throw new Error(USED);
  }
  if (last?.status === "success" && !open) {
    return { messages: [], resume: { ...resume(last.step!), done: true } };
  }
  if (open) {
    // The crashed or failed step: the same row, a new stream, nothing the old
    // one carried, and what its mutation tools recorded. It continues after
    // whatever was saved at the order since, so the reply is the order's last.
    const newest = atOrder.at(-1);
    const stepOrder =
      newest && newest._id !== open._id ? newest.stepOrder + 1 : open.stepOrder;
    const old =
      open.streamId && (await ctx.db.get("streamingMessages", open.streamId));
    if (old) {
      await settleStream(ctx, old, { kind: "aborted", reason: RESTARTING });
    }
    const streamId =
      args.createStream &&
      (await createStream(ctx, {
        ...args.createStream,
        threadId: open.threadId,
        userId: open.userId,
        order: open.order,
        stepOrder,
        turnId: turn._id,
      }));
    if (args.failPendingSteps) {
      await reportSavedMessages(
        ctx,
        args.onSaveMessages,
        await restartPending(ctx, await pendingAt(ctx, turn), open._id),
      );
    }
    const reopened = {
      generationId: handle,
      stepOrder,
      streamId: streamId || undefined,
      ...(open.status === "failed"
        ? {
            status: "pending" as const,
            error: undefined,
            message: { role: "assistant" as const, content: [] },
            text: undefined,
            textLengths: undefined,
            usage: undefined,
            finishReason: undefined,
            providerMetadata: undefined,
            reasoning: undefined,
            reasoningDetails: undefined,
            sources: undefined,
            warnings: undefined,
          }
        : {}),
    };
    await writeMessage(ctx, open, reopened);
    return {
      messages: [publicMessage({ ...open, ...reopened })],
      ...(streamId ? { streamId } : {}),
      resume: {
        ...resume(open.step!, open.step),
        calls: await callsAt(ctx, turn._id, open.step!),
      },
    };
  }
  const step = turn.firstStep;
  const saved = await addMessagesHandler(
    ctx,
    { ...args, promptMessageId: at, generationId: handle },
    undefined,
    { turnId: turn._id, step },
  );
  return { ...saved, resume: { ...resume(step, step), calls: [] } };
}

/**
 * Messages saved by hand with the turn's handle: they are the turn's, and an
 * answer to any earlier failure of its generation. They are not a step's
 * output, so a retry never replays them.
 */
async function answer(ctx: MutationCtx, args: Args): Promise<Saved> {
  const turn = await turnOf(ctx, args.turn, args.threadId);
  if (!turn || turn === "stale" || turn.status === "ended") {
    throw new Error(REFUSED);
  }
  const at = turn.anchorMessageId ?? turn.promptMessageId;
  if (args.promptMessageId !== undefined && args.promptMessageId !== at) {
    throw new Error(
      "A save with a turn's handle answers the turn's prompt: pass its promptMessageId or none",
    );
  }
  const saved = await addMessagesHandler(
    ctx,
    { ...args, promptMessageId: at },
    undefined,
    { turnId: turn._id },
  );
  await ctx.db.patch("turns", turn._id, {
    failure: undefined,
    handSaved: turn.attempt,
  });
  return saved;
}

/** A send with `generate`. */
async function send(
  ctx: MutationCtx,
  args: Args,
  follows?: Id<"turns">,
): Promise<Saved> {
  const { generate, ...rest } = args;
  if (rest.pendingMessageId !== undefined) {
    throw new Error(
      "A save with generate starts a turn, so it fills no pending message",
    );
  }
  if (rest.messages.length > 0 === (rest.promptMessageId !== undefined)) {
    throw new Error(
      "A save with generate starts a turn at its new prompt or at promptMessageId: pass one, not both",
    );
  }
  let saved: Saved = { messages: [] };
  let prompt: { _id: Id<"messages">; order: number };
  if (rest.messages.length > 0) {
    // A new message is the prompt, at its own order.
    saved = await addMessagesHandler(
      ctx,
      {
        ...rest,
        promptMessageId: undefined,
        messages: rest.messages.map((m, i) =>
          i === rest.messages.length - 1 ? { ...m, turnPrompt: true } : m,
        ),
      },
      undefined,
      "plain",
    );
    const last = saved.messages.at(-1)!;
    prompt = { _id: last._id as Id<"messages">, order: last.order };
  } else {
    const doc = await getInScope(ctx, "messages", rest.promptMessageId!, {
      threadId: rest.threadId,
    });
    if (!doc) throw new Error(`Prompt ${rest.promptMessageId} not found`);
    if (!doc.turnPrompt) {
      await writeMessage(ctx, doc, { turnPrompt: true });
    }
    prompt = doc;
    follows ??= doc.turnId;
  }
  // Turns at the prompt's order, and waiting turns before it, end. Both use
  // the sending call's hook. No live turn at another order is read.
  for (const status of ["live", "waiting"] as const) {
    const atOrder = await ctx.db
      .query("turns")
      .withIndex("threadId_status_order", (q) =>
        q
          .eq("threadId", rest.threadId)
          .eq("status", status)
          .eq("order", prompt.order),
      )
      .collect();
    for (const turn of atOrder) {
      await endTurn(ctx, turn, "replaced", RESTARTING, {
        hook: rest.onSaveMessages,
      });
    }
  }
  const waiting = await ctx.db
    .query("turns")
    .withIndex("threadId_status_order", (q) =>
      q
        .eq("threadId", rest.threadId)
        .eq("status", "waiting")
        .lt("order", prompt.order),
    )
    .collect();
  for (const turn of waiting) {
    await endTurn(ctx, turn, "replaced", RESTARTING, {
      hook: rest.onSaveMessages,
    });
  }
  // A retry reaches only a prompt's newest turn. A continuation's prompt is
  // its anchor.
  const failed = [
    ...(await ctx.db
      .query("turns")
      .withIndex("promptMessageId_status", (q) =>
        q.eq("promptMessageId", prompt._id).eq("status", "ended"),
      )
      .collect()),
    ...(await ctx.db
      .query("turns")
      .withIndex("anchorMessageId_status", (q) =>
        q.eq("anchorMessageId", prompt._id).eq("status", "ended"),
      )
      .collect()),
  ];
  for (const old of failed) {
    if (old.outcome?.kind === "failed") {
      await ctx.db.patch("turns", old._id, {
        outcome: { ...old.outcome, kind: "replaced" },
      });
    }
  }
  const turn = {
    threadId: rest.threadId,
    order: prompt.order,
    promptMessageId: prompt._id,
    action: generate!,
    userId: rest.userId || (await ctx.db.get("threads", rest.threadId))?.userId,
  };
  const turnId = await ctx.db.insert("turns", {
    ...turn,
    retries: 0,
    onSaveMessages: rest.onSaveMessages,
    status: "live",
    attempt: 1,
    follows,
    firstStep: 0,
  });
  const jobId = await schedule(ctx, turn, turnId, 1);
  await ctx.db.patch("turns", turnId, { jobId });
  return saved;
}

/** The saves addMessages routes here, with what it already read. */
export const save = internalMutation({
  args: {
    args: v.object(addMessagesArgs),
    pending: v.optional(v.any()),
  },
  returns: v.any(),
  handler: async (ctx, input): Promise<Saved> => {
    const { args } = input;
    const pending = (input.pending as Doc<"messages"> | undefined) ?? null;
    if (args.generate !== undefined) {
      if (args.turn !== undefined) {
        throw new Error("A save starts a turn or answers one, not both");
      }
      return send(ctx, args);
    }
    if (pending?.turnId) return writeTurnRow(ctx, pending, args);
    if (args.messages.every((m) => m.status !== "pending")) {
      return answer(ctx, args);
    }
    return begin(ctx, args);
  },
});

async function newestTurn(
  ctx: MutationCtx,
  threadId: Id<"threads">,
  promptMessageId?: Id<"messages">,
) {
  if (promptMessageId) {
    const all = [
      ...(await ctx.db
        .query("turns")
        .withIndex("promptMessageId_status", (q) =>
          q.eq("promptMessageId", promptMessageId),
        )
        .collect()),
      ...(await ctx.db
        .query("turns")
        .withIndex("anchorMessageId_status", (q) =>
          q.eq("anchorMessageId", promptMessageId),
        )
        .collect()),
    ];
    return (
      all
        .filter((turn) => turn.threadId === threadId)
        .sort((a, b) => b._creationTime - a._creationTime)[0] ?? null
    );
  }
  return ctx.db
    .query("turns")
    .withIndex("threadId", (q) => q.eq("threadId", threadId))
    .order("desc")
    .first();
}

/**
 * Runs the job again for a turn whose job did not return normally: it
 * threw, or it crashed and never recorded its return. True when the turn's
 * job runs after it: scheduled again, or still running.
 */
export const retry = internalMutation({
  args: {
    threadId: v.id("threads"),
    promptMessageId: v.optional(v.id("messages")),
    onSaveMessages: v.optional(v.string()),
  },
  returns: v.boolean(),
  handler: async (ctx, args): Promise<boolean> => {
    let turn = await newestTurn(ctx, args.threadId, args.promptMessageId);
    if (!turn || turn.status === "waiting") return false;
    if (turn.status === "live") {
      const state = await jobState(ctx, turn.jobId);
      if (state === "running") return true;
      // A final failure is the turn's answer, whether or not its job returned.
      if (state === "returned" || turn.failure?.kind === "final") {
        await endReturned(ctx, turn);
        turn = (await ctx.db.get("turns", turn._id))!;
      }
    }
    if (turn.status === "ended" && turn.outcome?.kind !== "failed") {
      return false;
    }
    if (turn.retries >= MAX_RETRIES) {
      await endTurn(ctx, turn, "exhausted", turn.outcome?.reason ?? "Crashed", {
        hook: args.onSaveMessages,
      });
      return false;
    }
    const attempt = turn.attempt + 1;
    // The earlier attempt's writer, if it still runs, holds no row.
    for (const row of await pendingAt(ctx, turn)) {
      if (row.turnId === turn._id && row.generationId !== undefined) {
        await writeMessage(ctx, row, { generationId: undefined });
      }
    }
    const jobId = await schedule(ctx, turn, turn._id, attempt);
    await ctx.db.patch("turns", turn._id, {
      status: "live",
      outcome: undefined,
      retries: turn.retries + 1,
      attempt,
      jobId,
    });
    return true;
  },
});

/**
 * A stop by order (abortByOrder) stops the turns at that order, with a stream
 * or without one: a queued job, or a generateText.
 */
export const stop = internalMutation({
  args: { threadId: v.id("threads"), order: v.number(), reason: v.string() },
  returns: v.boolean(),
  handler: async (ctx, args): Promise<boolean> => {
    const turns: Turn[] = [];
    for (const status of ["live", "waiting"] as const) {
      turns.push(
        ...(await ctx.db
          .query("turns")
          .withIndex("threadId_status_order", (q) =>
            q
              .eq("threadId", args.threadId)
              .eq("status", status)
              .eq("order", args.order),
          )
          .collect()),
      );
    }
    for (const turn of turns) {
      await endTurn(ctx, turn, "stopped", args.reason, { stop: true });
    }
    return turns.length > 0;
  },
});

/** A stop of a turn's stream (abort or abortByOrder) stops the turn. */
export const streamStopped = internalMutation({
  args: { turnIds: v.array(v.id("turns")), reason: v.string() },
  returns: v.null(),
  handler: async (ctx, args): Promise<null> => {
    for (const turnId of args.turnIds) {
      const turn = await ctx.db.get("turns", turnId);
      if (turn && turn.status !== "ended") {
        await endTurn(ctx, turn, "stopped", args.reason, { stop: true });
      }
    }
    return null;
  },
});

/**
 * A delete ends a turn when it took the turn's prompt or anchor, a pending
 * row of its reply, or the request row it waits on, and a failed turn when it
 * took its prompt or anchor. Older complete rows leave it alone.
 */
export const deleted = internalMutation({
  args: {
    touched: v.array(
      v.object({
        threadId: v.id("threads"),
        turnId: v.id("turns"),
        step: v.optional(v.number()),
        pending: v.optional(v.boolean()),
        messageId: v.optional(v.id("messages")),
      }),
    ),
    onSaveMessages: v.optional(v.string()),
  },
  returns: v.null(),
  handler: async (ctx, args): Promise<null> => {
    const ending = new Set<Id<"turns">>();
    for (const { threadId, turnId, step, pending, messageId } of args.touched) {
      const turn = await getInScope(ctx, "turns", turnId, { threadId });
      if (!turn || ending.has(turnId)) continue;
      if (turn.status === "ended") {
        // A failed turn whose prompt is gone can't be retried.
        if (step === undefined && turn.outcome?.kind === "failed") {
          ending.add(turnId);
          await ctx.db.patch("turns", turnId, {
            outcome: { ...turn.outcome, kind: "deleted" },
          });
        }
        continue;
      }
      // The request it waits on, by its own row: a decision's delete leaves
      // its call undecided, and the turn waiting.
      const awaited =
        turn.status === "waiting" &&
        messageId !== undefined &&
        messageId === turn.requestMessageId;
      if (step === undefined || pending || awaited) {
        ending.add(turnId);
        await endTurn(ctx, turn, "deleted", "Message deleted", {
          stop: true,
          hook: args.onSaveMessages,
        });
      }
    }
    return null;
  },
});

/**
 * Thread deletion, before its messages: the thread's turns end and go, so no
 * queued job starts and a running job's handle finds no turn, which reads as
 * ended.
 */
export async function deleteTurnsOf(
  ctx: MutationCtx,
  threadId: Id<"threads">,
  limit: number,
) {
  const turns = await ctx.db
    .query("turns")
    .withIndex("threadId", (q) => q.eq("threadId", threadId))
    .take(limit);
  // A turn's records share the deletion's limit and a byte budget with every
  // other turn's: a turn goes once the last of them has.
  let rows = 0;
  let bytes = 0;
  for (const turn of turns) {
    const job = turn.jobId
      ? await ctx.db.system.get("_scheduled_functions", turn.jobId)
      : null;
    if (job?.state.kind === "pending") await ctx.scheduler.cancel(job._id);
    const records: Id<"records">[] = [];
    let all = true;
    for await (const record of ctx.db
      .query("records")
      .withIndex("turnId_step", (q) => q.eq("turnId", turn._id))) {
      if (rows >= limit || bytes >= MAX_RECORD_BYTES_PER_DELETE) {
        all = false;
        break;
      }
      records.push(record._id);
      rows++;
      bytes += convexValueSize(record);
    }
    await Promise.all(records.map((id) => ctx.db.delete("records", id)));
    if (!all) return false;
    await ctx.db.delete("turns", turn._id);
  }
  return turns.length < limit;
}

/**
 * Every call the step's rows left open has its decision or its output, and
 * every approval the step asked for has its decision. A provider-executed
 * call gets no output here, but its approval request still needs a decision:
 * respond's send at an earlier answer would start a turn that runs the
 * approved calls, and the provider approval's later decision would start
 * another that runs them again.
 */
function allAnswered(stepRows: Doc<"messages">[]) {
  type Part = {
    type: string;
    approvalId?: string;
    toolCallId?: string;
    providerExecuted?: boolean;
  };
  const parts = stepRows.flatMap((r) =>
    Array.isArray(r.message?.content) ? (r.message.content as Part[]) : [],
  );
  const decided = new Set(
    parts
      .filter((p) => p.type === "tool-approval-response")
      .map((p) => p.approvalId),
  );
  const settled = new Set([
    ...parts.filter((p) => p.type === "tool-result").map((p) => p.toolCallId),
    ...parts
      .filter(
        (p) => p.type === "tool-approval-request" && decided.has(p.approvalId),
      )
      .map((p) => p.toolCallId),
  ]);
  return (
    parts
      .filter((p) => p.type === "tool-call" && !p.providerExecuted)
      .every((p) => settled.has(p.toolCallId)) &&
    parts
      .filter((p) => p.type === "tool-approval-request")
      .every((p) => decided.has(p.approvalId))
  );
}

/**
 * The rows of a request's step when no turn waits on it: the request and
 * every tool row saved after it at its order (its executed tools' results,
 * then decisions and outputs). It doesn't stop at a later assistant row:
 * addMessagesHandler saves a decision after the order's last row, so a reply
 * another turn or a plain generation wrote at the order first (a regenerate
 * at the prompt, a continuation of earlier decisions) sits between the
 * request and the decision. allAnswered reads only the request's calls, so
 * other steps' tool rows change nothing.
 */
async function requestStepRows(ctx: MutationCtx, request: Doc<"messages">) {
  return (await rowsAt(ctx, request)).filter(
    (r) =>
      r._id === request._id ||
      (r.stepOrder > request.stepOrder && r.message?.role === "tool"),
  );
}

/**
 * A decision. On the request a waiting turn asked in, it is the turn's: the
 * step's last decision continues the turn if any of its decisions carried
 * `generate`, and ends it otherwise. On any other request it is plain, and
 * with `generate` it is a send at the decision once every call of the
 * request's step has its decision or output; an earlier one starts nothing.
 */
export const respond = internalMutation({
  args: {
    threadId: v.id("threads"),
    agentName: v.optional(v.string()),
    requestMessageId: v.id("messages"),
    message: v.any(),
    onSaveMessages: v.optional(v.string()),
    generate: v.optional(v.string()),
  },
  returns: v.object({ messageId: v.id("messages") }),
  handler: async (ctx, args): Promise<{ messageId: Id<"messages"> }> => {
    const request = (await ctx.db.get("messages", args.requestMessageId))!;
    const turn = request.turnId
      ? await getInScope(ctx, "turns", request.turnId, {
          threadId: args.threadId,
        })
      : null;
    if (args.generate && turn?.outcome?.kind === "stopped") {
      throw new Error("The turn was stopped");
    }
    const awaited =
      turn !== null &&
      turn.status === "waiting" &&
      turn.requestMessageId === request._id;
    const saved = await addMessagesHandler(
      ctx,
      {
        threadId: args.threadId,
        agentName: args.agentName,
        promptMessageId: request._id,
        failPendingSteps: false,
        // The turn's decision may become its continuation's anchor.
        messages: [
          (awaited
            ? { message: args.message, turnPrompt: true }
            : { message: args.message }) as Args["messages"][number],
        ],
        onSaveMessages: args.onSaveMessages,
      },
      undefined,
      awaited ? { turnId: turn._id, step: request.step! } : "plain",
    );
    const messageId = saved.messages[0]._id as Id<"messages">;
    if (!awaited) {
      // A send here starts a turn that runs the approved calls, so it waits
      // for the step's last answer, as a waiting turn's continuation does: a
      // send at an earlier answer would run before the rest are decided, and
      // the next answer's send would replace that turn.
      if (args.generate && allAnswered(await requestStepRows(ctx, request))) {
        await send(
          ctx,
          {
            threadId: args.threadId,
            promptMessageId: messageId,
            messages: [],
            userId: turn?.userId,
            generate: args.generate,
            onSaveMessages: args.onSaveMessages,
          } as Args,
          // A decision on another turn's request continues that turn.
          turn?._id,
        );
      }
      return { messageId };
    }
    const continuation = args.generate
      ? { action: args.generate, onSaveMessages: args.onSaveMessages }
      : turn.continuation;
    const stepRows = segmentOf(await rowsAt(ctx, turn), turn).filter(
      (r) => r.step === request.step,
    );
    if (!allAnswered(stepRows)) {
      if (args.generate)
        await ctx.db.patch("turns", turn._id, { continuation });
      return { messageId };
    }
    if (!continuation) {
      await endTurn(ctx, turn, "answered", UNANSWERED, {
        hook: args.onSaveMessages,
      });
      return { messageId };
    }
    const attempt = turn.attempt + 1;
    const jobId = await schedule(
      ctx,
      { ...turn, action: continuation.action, anchorMessageId: messageId },
      turn._id,
      attempt,
    );
    // A new segment: its own attempts, retries and first step.
    await ctx.db.patch("turns", turn._id, {
      action: continuation.action,
      // The continuation's endings go to the hook of the call that named it.
      onSaveMessages: continuation.onSaveMessages,
      anchorMessageId: messageId,
      status: "live",
      attempt,
      retries: 0,
      jobId,
      used: undefined,
      firstStep: request.step! + 1,
      requestMessageId: undefined,
      continuation: undefined,
    });
    return { messageId };
  },
});

/**
 * Durable mutation tools: each call's mutation runs once per key, its result
 * recorded in the same transaction. A key of a turn's step is recorded
 * whoever runs it, so an approval continuation run plain still runs an
 * approved call once. A turn's handle that is stale, missing or ended, or a
 * key of a turn not in the thread, is refused, never run unrecorded. A handle
 * may run a key of another turn: an approved call keys under the turn that
 * asked for the approval.
 */
export const runMutation = mutation({
  args: {
    threadId: v.id("threads"),
    key: v.string(),
    handle: v.string(),
    args: v.any(),
    // The handle of the turn's generation running the tool, if one does.
    turn: v.optional(v.string()),
    toolCallId: v.string(),
    toolName: v.string(),
    input: v.any(),
    content: v.optional(v.any()),
  },
  returns: v.any(),
  handler: async (ctx, args) => {
    const [turnPart, stepPart] = args.key.split(":");
    const keyed = ctx.db.normalizeId("turns", turnPart);
    // The turn whose step the key names: the handle's own, or for approved
    // calls, the turn that asked for the approval (begin's requestStepKey).
    const turn =
      keyed &&
      (await getInScope(ctx, "turns", keyed, { threadId: args.threadId }));
    if (!turn) throw new Error(REFUSED);
    if (args.turn !== undefined) {
      // A generation holding a handle runs tools only while its attempt is
      // the turn's current one and the turn hasn't ended.
      const held = await turnOf(ctx, args.turn, args.threadId);
      if (!held || held === "stale" || held.status === "ended") {
        throw new Error(REFUSED);
      }
    }
    const record = await ctx.db
      .query("records")
      .withIndex("key", (q) => q.eq("key", args.key))
      .first();
    if (record) return record.output;
    const output = await ctx.runMutation(
      args.handle as FunctionHandle<"mutation">,
      args.args,
    );
    // Recorded whatever the turn's status, for the turn's life: a plain
    // continuation that reaches the key after the turn ended finds it.
    await ctx.db.insert("records", {
      key: args.key,
      turnId: turn._id,
      step: Number(stepPart),
      toolCallId: args.toolCallId,
      toolName: args.toolName,
      input: args.input,
      output: output ?? null,
      content: args.content,
    });
    return output;
  },
});
