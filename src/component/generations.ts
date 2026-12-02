import { v, type ObjectType } from "convex/values";
import type { FunctionHandle } from "convex/server";
import type { Doc, Id } from "./_generated/dataModel.js";
import { mutation, type MutationCtx } from "./_generated/server.js";
import {
  addMessagesArgs,
  addMessagesHandler,
  endOrphanedReply,
  orderedMessagesStream,
  pendingAt,
  publicMessage,
  replaceAnswer,
  reportSavedMessages,
  restartPending,
  writeMessage,
  type Saved,
} from "./messages.js";
import {
  convexValueSize,
  createStream,
  getInScope,
  settleStream,
} from "./streams.js";
import { cancelQueued, turnOfRow, turnsAt } from "./stamps.js";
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

/** What the turn answers: its continuation's anchor, else its prompt. */
const promptOf = (turn: Pick<Turn, "promptMessageId" | "anchorMessageId">) =>
  turn.anchorMessageId ?? turn.promptMessageId;
const handleOf = (turnId: Id<"turns">, attempt: number) =>
  `${turnId}#${attempt}`;
const stepKey = (turnId: Id<"turns">, step: number) => `${turnId}:${step}`;

/**
 * The turn a handle names, read in the caller's thread: another thread's, and
 * an earlier attempt's handle, read as missing.
 */
async function turnOf(
  ctx: MutationCtx,
  handle: string | undefined,
  threadId: Id<"threads">,
): Promise<Turn | null> {
  if (!handle) return null;
  const [id, attempt] = handle.split("#");
  const turnId = ctx.db.normalizeId("turns", id);
  const turn = turnId && (await getInScope(ctx, "turns", turnId, { threadId }));
  return turn?.attempt === Number(attempt) ? turn : null;
}

/** The live and waiting turns at an order. */
export async function openTurnsAt(
  ctx: MutationCtx,
  threadId: Id<"threads">,
  order: number,
) {
  const turns: Turn[] = [];
  for (const status of ["live", "waiting"] as const) {
    turns.push(
      ...(await ctx.db
        .query("turns")
        .withIndex("threadId_status_order", (q) =>
          q.eq("threadId", threadId).eq("status", status).eq("order", order),
        )
        .collect()),
    );
  }
  return turns;
}

/** The rows at a turn's or a message's order, in order. */
function rowsAt(
  ctx: MutationCtx,
  at: Pick<Doc<"messages">, "threadId" | "order">,
) {
  return orderedMessagesStream(ctx, {
    threadId: at.threadId,
    sortOrder: "asc",
    startOrder: at.order,
    startOrderBound: "eq",
  }).collect();
}

/**
 * The rows the turn's generations wrote in its current segment (after an
 * approval, its continuation's), in order.
 */
function segmentOf(rows: Doc<"messages">[], turn: Turn) {
  return rows.filter(
    (row) => row.turnId === turn._id && row.step! >= turn.firstStep,
  );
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
    promptMessageId: promptOf(turn),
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
  const job = how.running ? null : await cancelQueued(ctx, turn.jobId);
  const stopsWriter = !!how.stop && job?.state.kind === "inProgress";
  for (const row of await rowsOf(ctx, turn)) {
    await endRow(ctx, row, reason, stopsWriter);
  }
}

/** The turn's pending rows. */
async function rowsOf(ctx: MutationCtx, turn: Turn) {
  return (await pendingAt(ctx, turn)).filter((row) => row.turnId === turn._id);
}

/**
 * A generateAction's return, recorded by the action itself. A job that
 * threw leaves a failed turn a retry may run again, unless its generation
 * failed for good. One that returned after a retryable failure is failed.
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
    if (turn?.status !== "live") {
      if (turn?.status === "ended") await writerEnded(ctx, turn);
      return { unused: false };
    }
    const unused = turn.used !== turn.attempt;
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
  // The turn's own generation saving its step: its handle is on its row,
  // which only a pending row carries.
  if (handle !== undefined && handle === row.generationId) {
    return saveStep(ctx, row, args);
  }
  const own = handle?.startsWith(`${row.turnId}#`);
  // A pending turn row without a handle is one a stop took off its writer.
  const marked = row.status === "pending" && row.generationId === undefined;
  if (!own && !marked) {
    return addMessagesHandler(ctx, args, undefined, undefined, row);
  }
  const turn = await ctx.db.get("turns", row.turnId!);
  // A missing turn's rows are refused: its thread is being deleted.
  if (turn?.status !== "ended") {
    if (!own && turn) {
      return addMessagesHandler(ctx, args, undefined, undefined, row);
    }
    throw new Error(REFUSED);
  }
  if (own && handle !== handleOf(turn._id, turn.attempt)) {
    throw new Error(REFUSED);
  }
  // After the reply ended, its writer's saves return the row.
  if (row.status !== "pending") return { messages: [publicMessage(row)] };
  return writerEnded(ctx, turn, { args, row });
}

/**
 * A stopped or deleted turn's writer reports its end: a save into its reply,
 * by handle or by hand, its generation's failure, or its job's return. The
 * replies the stop took off their writer end with the turn's outcome: with
 * what the save carries, its unflushed tail included, else with what their
 * stream carried (#531).
 */
async function writerEnded(
  ctx: MutationCtx,
  turn: Turn,
  save?: { args: Args; row: Doc<"messages"> },
): Promise<Saved> {
  const { reason, onSaveMessages } = turn.outcome!;
  const content = save?.args.messages.filter((m) => m.status !== "pending");
  if (save && content!.length > 0) {
    return addMessagesHandler(
      ctx,
      {
        ...save.args,
        createStream: undefined,
        onSaveMessages,
        messages: content!.map((m) => ({
          ...m,
          status: "failed" as const,
          error: reason,
        })),
      },
      undefined,
      undefined,
      save.row,
    );
  }
  const rows = save
    ? [save.row]
    : (await rowsOf(ctx, turn)).filter((r) => !r.generationId);
  for (const row of rows) {
    await endOrphanedReply(ctx, row, reason);
  }
  return { messages: [] };
}

/**
 * A turn generation's failure, reported with its handle: a retryable one a
 * retry may answer, a final one the turn's answer. A stopped turn's writer
 * ends with it.
 */
export async function generationFailed(
  ctx: MutationCtx,
  args: {
    handle: string;
    threadId: Id<"threads">;
    failure: { kind: "retryable" | "final"; reason: string };
  },
) {
  const turn = await turnOf(ctx, args.handle, args.threadId);
  if (turn?.status === "ended") await writerEnded(ctx, turn);
  else if (turn)
    await ctx.db.patch("turns", turn._id, { failure: args.failure });
}

/**
 * The saved message that asks for a tool approval, which its turn waits on.
 * A client tool's call asks for nothing: its step ends the turn. A
 * provider-executed call's approval is the provider's.
 */
type Part = {
  type: string;
  approvalId?: string;
  toolCallId?: string;
  providerExecuted?: boolean;
};
const partsOf = (m: { message?: { content: unknown } }) =>
  Array.isArray(m.message?.content) ? (m.message.content as Part[]) : [];

export function approvalRequestOf(
  saved: { _id: string; message?: { content: unknown } }[],
) {
  return saved.find((m) => {
    const parts = partsOf(m);
    const provider = new Set(
      parts
        .filter((p) => p.type === "tool-call" && p.providerExecuted)
        .map((p) => p.toolCallId),
    );
    return parts.some(
      (p) => p.type === "tool-approval-request" && !provider.has(p.toolCallId),
    );
  })?._id as Id<"messages"> | undefined;
}

async function saveStep(
  ctx: MutationCtx,
  row: Doc<"messages">,
  args: Args,
): Promise<Saved> {
  const stamp = { turnId: row.turnId!, step: row.step! };
  const saved = await addMessagesHandler(ctx, args, undefined, stamp, row);
  if (saved.messages.at(-1)?.status === "pending") {
    const step = stamp.step + 1;
    return { ...saved, resume: { step, stepKey: stepKey(stamp.turnId, step) } };
  }
  const requestMessageId = approvalRequestOf(saved.messages);
  if (requestMessageId) {
    await ctx.db.patch("turns", stamp.turnId, {
      status: "waiting",
      requestMessageId,
    });
  }
  return saved;
}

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
    .then((records) => records.map(({ content }) => ({ content })));
}

/**
 * The begin of the generation holding the handle. Its rows are the
 * turn's: an earlier attempt's finished generation replays, and a crashed or
 * failed last step is adopted, its row pending again. Within one attempt the
 * handle opens one generation at a time: a later one adopts its failed step
 * (a fallback), and is refused while it is open or after it answered.
 */
async function begin(
  ctx: MutationCtx,
  args: Args,
  turn: Turn,
  at: Id<"messages">,
  pending: Doc<"messages"> | null,
): Promise<Saved> {
  if (args.messages.length !== 1 || args.messages[0].status !== "pending") {
    throw new Error("A turn's generation saves no new messages");
  }
  const handle = args.turn!;
  const atOrder = await rowsAt(ctx, turn);
  const rows = segmentOf(atOrder, turn);
  await ctx.db.patch("turns", turn._id, {
    used: turn.attempt,
    failure: undefined,
  });
  const resume = (step: number, open?: number) => ({
    generationId: handle,
    step,
    stepKey: stepKey(turn._id, step),
    replay: replayOf(rows, open),
    // A continuation's approved calls are its request step's.
    ...(turn.anchorMessageId
      ? { requestStepKey: stepKey(turn._id, turn.firstStep - 1) }
      : {}),
  });
  const last = rows.at(-1);
  const open = rows.find(
    (r) => r.status === "pending" || (r === last && r.status === "failed"),
  );
  if (turn.used === turn.attempt && open?.status !== "failed") {
    throw new Error(USED);
  }
  if (!open) {
    if (last) {
      return { messages: [], resume: { ...resume(last.step!), done: true } };
    }
    const step = turn.firstStep;
    const saved = await addMessagesHandler(
      ctx,
      { ...args, promptMessageId: at, generationId: handle },
      undefined,
      { turnId: turn._id, step },
      pending,
    );
    return { ...saved, resume: { ...resume(step, step), calls: [] } };
  }
  // The crashed or failed step: the same row, a new stream, nothing the old
  // one carried, and what its mutation tools recorded. It continues after
  // whatever was saved at the order since, so the reply is the order's last.
  const newest = atOrder.at(-1)!;
  const stepOrder =
    newest._id !== open._id ? newest.stepOrder + 1 : open.stepOrder;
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
    streamId,
    // A failed step's row is pending again; a pending one is already so.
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
  };
  await writeMessage(ctx, open, reopened);
  return {
    messages: [publicMessage({ ...open, ...reopened })],
    streamId,
    resume: {
      ...resume(open.step!, open.step),
      calls: await callsAt(ctx, turn._id, open.step!),
    },
  };
}

/** A send with `generate`. Its turn becomes its prompt's answer. */
async function send(ctx: MutationCtx, args: Args): Promise<Saved> {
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
  let prompt: Pick<Doc<"messages">, "_id" | "order" | "status">;
  if (rest.messages.length > 0) {
    // A new message is the prompt, at its own order.
    saved = await addMessagesHandler(ctx, {
      ...rest,
      promptMessageId: undefined,
    });
    const last = saved.messages.at(-1)!;
    prompt = {
      _id: last._id as Id<"messages">,
      order: last.order,
      status: last.status,
    };
  } else {
    const doc = await getInScope(ctx, "messages", rest.promptMessageId!, {
      threadId: rest.threadId,
    });
    if (!doc) throw new Error(`Prompt ${rest.promptMessageId} not found`);
    await replaceAnswer(ctx, doc, rest.onSaveMessages);
    prompt = doc;
  }
  // Turns at the prompt's order, and waiting turns before it, end. Both use
  // the sending call's hook. No live turn at another order is read.
  const waiting = await ctx.db
    .query("turns")
    .withIndex("threadId_status_order", (q) =>
      q
        .eq("threadId", rest.threadId)
        .eq("status", "waiting")
        .lt("order", prompt.order),
    )
    .collect();
  for (const turn of [
    ...(await openTurnsAt(ctx, rest.threadId, prompt.order)),
    ...waiting,
  ]) {
    await endTurn(ctx, turn, "replaced", RESTARTING, {
      hook: rest.onSaveMessages,
    });
  }
  // A retry reaches only a prompt's newest turn. A continuation's prompt is
  // its anchor. The prompt's open turns ended above.
  for (const old of await turnsAt(ctx, prompt._id)) {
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
    firstStep: 0,
  });
  const jobId = await schedule(ctx, turn, turnId, 1);
  await ctx.db.patch("turns", turnId, { jobId });
  await writeMessage(ctx, prompt, { turnPrompt: true, answer: turnId });
  return saved;
}

/** The saves addMessages routes here, with what it already read. */
export async function save(
  ctx: MutationCtx,
  args: Args,
  pending: Doc<"messages"> | null,
): Promise<Saved> {
  if (args.generate !== undefined) {
    if (args.turn !== undefined) {
      throw new Error("A save starts a turn or answers one, not both");
    }
    return send(ctx, args);
  }
  // Its row is gone: a new answer to its prompt replaced the turn, or a
  // delete took the row.
  if (args.pendingMessageId !== undefined && !pending) {
    throw new Error(REFUSED);
  }
  if (pending?.turnId) return writeTurnRow(ctx, pending, args);
  const turn = await turnOf(ctx, args.turn, args.threadId);
  if (!turn || turn.status === "ended") throw new Error(REFUSED);
  const at = promptOf(turn);
  if (args.promptMessageId !== undefined && args.promptMessageId !== at) {
    throw new Error(
      "A save with a turn's handle answers the turn's prompt: pass its promptMessageId or none",
    );
  }
  return begin(ctx, args, turn, at, pending);
}

async function newestTurn(
  ctx: MutationCtx,
  threadId: Id<"threads">,
  promptMessageId?: Id<"messages">,
) {
  if (promptMessageId) {
    return (await turnsAt(ctx, promptMessageId))
      .filter((turn) => turn.threadId === threadId)
      .sort((a, b) => b._creationTime - a._creationTime)[0];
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
export async function retry(
  ctx: MutationCtx,
  args: {
    threadId: Id<"threads">;
    promptMessageId?: Id<"messages">;
    onSaveMessages?: string;
  },
): Promise<boolean> {
  let turn = await newestTurn(ctx, args.threadId, args.promptMessageId);
  if (!turn) return false;
  if (turn.status === "live") {
    // A job that never recorded its return and has no row crashed: a job
    // that returned recorded so before its row could expire. One that
    // succeeded without recording (not a generateAction) returned.
    const kind = (await ctx.db.system.get("_scheduled_functions", turn.jobId!))
      ?.state.kind;
    if (kind === "pending" || kind === "inProgress") return true;
    // A final failure is the turn's answer, whether or not its job returned.
    if (kind === "success" || turn.failure?.kind === "final") {
      await endReturned(ctx, turn);
      turn = (await ctx.db.get("turns", turn._id))!;
    }
  }
  // A waiting turn, or one that ended other than failed, has no job to retry.
  if (turn.status !== "live" && turn.outcome?.kind !== "failed") {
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
  for (const row of await rowsOf(ctx, turn)) {
    if (row.generationId !== undefined) {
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
}

/**
 * A stop: by order (abortByOrder) of the open turns there, with a stream or
 * without one, like a queued job or a generateText; by stream (abort) of the
 * stream's turn.
 */
export async function stop(
  ctx: MutationCtx,
  turns: (Turn | null)[],
  reason: string,
): Promise<boolean> {
  const open = turns.filter(
    (turn): turn is Turn => turn !== null && turn.status !== "ended",
  );
  for (const turn of open) {
    await endTurn(ctx, turn, "stopped", reason, { stop: true });
  }
  return open.length > 0;
}

/**
 * A delete ends a turn when it took the turn's prompt or anchor (`prompted`),
 * a pending row of its reply, or the request row it waits on, and a failed
 * turn when it took its prompt or anchor. Older complete rows leave it alone.
 * Each turn is read again, so one the delete ended already is left.
 */
export async function endTurnsDeleted(
  ctx: MutationCtx,
  rows: Doc<"messages">[],
  prompted: Turn[],
  onSaveMessages: string | undefined,
) {
  const touched: {
    threadId: Id<"threads">;
    turnId: Id<"turns">;
    row?: Doc<"messages">;
  }[] = [
    ...rows.flatMap((row) =>
      row.step !== undefined
        ? [{ threadId: row.threadId, turnId: row.turnId!, row }]
        : [],
    ),
    ...prompted.map((turn) => ({ threadId: turn.threadId, turnId: turn._id })),
  ];
  for (const { threadId, turnId, row } of touched) {
    const turn = await getInScope(ctx, "turns", turnId, { threadId });
    if (!turn) continue;
    if (turn.status === "ended") {
      // A failed turn whose prompt is gone can't be retried.
      if (!row && turn.outcome?.kind === "failed") {
        await ctx.db.patch("turns", turnId, {
          outcome: { ...turn.outcome, kind: "deleted" },
        });
      }
      continue;
    }
    // The request a waiting turn waits on, by its own row: a decision's
    // delete leaves its call undecided, and the turn waiting.
    if (!row || row.status === "pending" || row._id === turn.requestMessageId) {
      await endTurn(ctx, turn, "deleted", "Message deleted", {
        stop: true,
        hook: onSaveMessages,
      });
    }
  }
}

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
    await cancelQueued(ctx, turn.jobId);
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
 * A decision. Nothing generates before the request's step has every call
 * decided or answered. On the request a waiting turn asked in, it is the
 * turn's: the step's last decision continues the turn if any of its decisions
 * carried `generate`, and ends it otherwise. On any other request it is plain,
 * and the last decision with `generate` is a send at it.
 */
export async function respond(
  ctx: MutationCtx,
  args: {
    threadId: Id<"threads">;
    agentName?: string;
    request: Doc<"messages">;
    message: Args["messages"][number]["message"];
    onSaveMessages?: string;
    generate?: string;
  },
): Promise<{ messageId: Id<"messages"> }> {
  const { request } = args;
  const turn = await turnOfRow(ctx, request);
  if (args.generate && turn?.outcome?.kind === "stopped") {
    throw new Error("The turn was stopped");
  }
  const awaited =
    turn?.status === "waiting" && turn.requestMessageId === request._id;
  const saved = await addMessagesHandler(
    ctx,
    {
      threadId: args.threadId,
      agentName: args.agentName,
      promptMessageId: request._id,
      failPendingSteps: false,
      // The turn's decision may become its continuation's anchor, which
      // the turn answers.
      messages: [
        (awaited
          ? { message: args.message, turnPrompt: true, answer: turn._id }
          : { message: args.message }) as Args["messages"][number],
      ],
      onSaveMessages: args.onSaveMessages,
    },
    undefined,
    awaited ? { turnId: turn._id, step: request.step! } : undefined,
  );
  const messageId = saved.messages[0]._id as Id<"messages">;
  // The request's step: its row and what was saved after it at its order.
  const stepRows = (await rowsAt(ctx, request)).filter(
    (r) => r.stepOrder >= request.stepOrder,
  );
  const parts = stepRows.flatMap(partsOf);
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
  // Every call the step left open has its decision or its output, and every
  // approval it asked for has its decision, a provider-executed call's too.
  const allAnswered = parts.every((p) =>
    p.type === "tool-call" && !p.providerExecuted
      ? settled.has(p.toolCallId)
      : p.type !== "tool-approval-request" || decided.has(p.approvalId),
  );
  const continuation = args.generate
    ? { action: args.generate, onSaveMessages: args.onSaveMessages }
    : turn?.continuation;
  if (!allAnswered) {
    if (awaited && args.generate) {
      await ctx.db.patch("turns", turn._id, { continuation });
    }
    return { messageId };
  }
  if (!awaited) {
    if (args.generate) {
      await send(ctx, {
        threadId: args.threadId,
        promptMessageId: messageId,
        messages: [],
        userId: turn?.userId,
        generate: args.generate,
        onSaveMessages: args.onSaveMessages,
      } as Args);
    }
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
}

/**
 * Durable mutation tools: each call's mutation runs once per key, its result
 * recorded in the same transaction. A key of a turn's step is recorded
 * whoever runs it, so an approval continuation run plain still runs an
 * approved call once. A turn's handle that is stale, missing or ended, or a
 * key of another turn, is refused, never run unrecorded.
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
    const turn =
      keyed &&
      (await getInScope(ctx, "turns", keyed, { threadId: args.threadId }));
    // Without a handle: the turn whose step an approval continuation runs.
    if (
      !turn ||
      (args.turn !== undefined &&
        (args.turn !== handleOf(turn._id, turn.attempt) ||
          turn.status === "ended"))
    ) {
      throw new Error(REFUSED);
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
