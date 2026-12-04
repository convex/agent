import { v, type ObjectType } from "convex/values";
import type { FunctionHandle } from "convex/server";
import type { Doc, Id } from "./_generated/dataModel.js";
import {
  mutation,
  type MutationCtx,
  type QueryCtx,
} from "./_generated/server.js";
import {
  addMessagesArgs,
  addMessagesHandler,
  deleteMessage,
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
  createStream,
  getInScope,
  readWithin,
  settleStream,
  spend,
  type DeleteBudget,
} from "./streams.js";
import { cancelQueued, turnsAt } from "./stamps.js";
import type { MessageDoc } from "../validators.js";

// The durable module: a turn is answered by the one generation its job hands
// the turn's handle. Nothing here infers which generation that is.

export const REFUSED = "The turn ended or was retried";
export const USED =
  "This turn's handle has a generation open or answered: pass it to one generation at a time";
const UNANSWERED = "The generation returned without answering";
const RESTARTING = "Restarting";
// How many times a retry runs a turn's job again.
const MAX_RETRIES = 2;

type Args = ObjectType<typeof addMessagesArgs>;
type Turn = Doc<"turns">;

const handleOf = (turnId: Id<"turns">, attempt: number) =>
  `${turnId}#${attempt}`;
const stepKey = (turnId: Id<"turns">, step: number) => `${turnId}:${step}`;

/**
 * The turn a handle names, read in the caller's thread: another thread's, and
 * an earlier attempt's handle, read as missing.
 */
async function turnOf(
  ctx: QueryCtx,
  handle: string | undefined,
  threadId: Id<"threads">,
): Promise<Turn | null> {
  if (!handle) return null;
  const [id, attempt] = handle.split("#");
  const turnId = ctx.db.normalizeId("turns", id);
  const turn = turnId && (await getInScope(ctx, "turns", turnId, { threadId }));
  return turn?.attempt === Number(attempt) ? turn : null;
}

/** The live turns at an order. */
export function openTurnsAt(
  ctx: MutationCtx,
  threadId: Id<"threads">,
  order: number,
) {
  return ctx.db
    .query("turns")
    .withIndex("threadId_status_order", (q) =>
      q.eq("threadId", threadId).eq("status", "live").eq("order", order),
    )
    .collect();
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

function schedule(
  ctx: MutationCtx,
  turn: Pick<Turn, "threadId" | "action" | "promptMessageId" | "userId">,
  turnId: Id<"turns">,
  attempt: number,
): Promise<Id<"_scheduled_functions">> {
  // The app's generateAction: it records its own return (returned).
  return ctx.scheduler.runAfter(0, turn.action as FunctionHandle<"action">, {
    threadId: turn.threadId,
    promptMessageId: turn.promptMessageId,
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
  kind: NonNullable<Turn["outcome"]>["kind"],
  reason: string,
  how: { stop?: boolean; hook?: string; running?: boolean } = {},
) {
  const hook = how.hook ?? turn.onSaveMessages;
  // Ended first: the rows it ends report to the outcome's hook.
  await ctx.db.patch("turns", turn._id, ended(kind, reason, hook));
  // The job's own return needs no cancel. A queued job is no writer.
  const job = how.running ? null : await cancelQueued(ctx, turn.job.id);
  const stopsWriter = !!how.stop && job?.state.kind === "inProgress";
  for (const row of await rowsOf(ctx, turn)) {
    await endRow(ctx, row, reason, stopsWriter);
  }
}

/** A turn's ending. */
export const ended = (
  kind: NonNullable<Turn["outcome"]>["kind"],
  reason: string,
  onSaveMessages?: string,
) => ({
  status: "ended" as const,
  outcome: { kind, reason, onSaveMessages },
});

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
  returns: v.null(),
  handler: async (ctx, args) => {
    const turn = await turnOf(ctx, args.turn, args.threadId);
    if (!turn || turn.status === "ended") {
      if (turn) await writerEnded(ctx, turn);
      return null;
    }
    await endReturned(ctx, turn, args.error);
    return null;
  },
});

async function endReturned(ctx: MutationCtx, turn: Turn, error?: string) {
  const failure = turn.job.failure;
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
 * A write into a turn's row from anything but a generation of the turn: as
 * on main, unless a stop took the row off its writer.
 */
async function writeTurnRow(
  ctx: MutationCtx,
  row: Doc<"messages">,
  args: Args,
): Promise<Saved> {
  // A pending turn row without a handle is one a stop took off its writer.
  if (row.status !== "pending" || row.generationId !== undefined) {
    return addMessagesHandler(ctx, args, undefined, undefined, row);
  }
  const turn = await ctx.db.get("turns", row.turnId!);
  // A missing turn's rows are refused: its thread is being deleted.
  if (!turn) throw new Error(REFUSED);
  if (turn.status !== "ended") {
    return addMessagesHandler(ctx, args, undefined, undefined, row);
  }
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
      { turnId: turn._id, step: save.row.step },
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
 * A turn generation's failure, reported with its handle and id: a retryable
 * one a retry may answer, a final one the turn's answer. Only the turn's
 * current generation's counts, and ends its reply, and only while the turn is
 * live. A stopped turn's writer ends with it.
 */
export async function generationFailed(
  ctx: MutationCtx,
  args: {
    handle: string;
    generation: number;
    threadId: Id<"threads">;
    failure: { kind: "retryable" | "final"; reason: string };
    end: () => Promise<void>;
  },
) {
  const turn = await turnOf(ctx, args.handle, args.threadId);
  // A missing turn's reply ends: its thread is being deleted.
  if (turn && turn.job.generation !== args.generation) return;
  await args.end();
  if (!turn) return;
  if (turn.status === "ended") await writerEnded(ctx, turn);
  else if (turn.status === "live") {
    await ctx.db.patch("turns", turn._id, {
      job: { ...turn.job, failure: args.failure, generation: undefined },
    });
  }
}

/**
 * A step's save by the turn's generation `k`: only while `k` is the turn's
 * generation and the step is open. A saved step closes; one saved failed
 * stays open, and leaves the turn as it was. A save that adds a pending row
 * opens the next step for it.
 */
async function saveStep(
  ctx: MutationCtx,
  args: Args,
  pending: Doc<"messages"> | null,
): Promise<Saved> {
  const turn = await turnOf(ctx, args.turn, args.threadId);
  const step = args.step;
  if (
    !turn ||
    turn.job.generation !== args.generation ||
    (pending && pending.turnId !== turn._id)
  ) {
    throw new Error(REFUSED);
  }
  if (turn.status === "ended") {
    if (!pending) throw new Error(REFUSED);
    // After the reply ended, its writer's saves return the row.
    if (pending.status !== "pending")
      return { messages: [publicMessage(pending)] };
    return writerEnded(ctx, turn, { args, row: pending });
  }
  if (step === undefined || turn.openStep !== step) throw new Error(REFUSED);
  const failed = args.messages.some((m) => m.status === "failed");
  const continues = !failed && args.messages.at(-1)?.status === "pending";
  const next = continues ? turn.nextStep : undefined;
  const saved = await addMessagesHandler(
    ctx,
    atPrompt(args, turn.promptMessageId),
    undefined,
    { turnId: turn._id, step, next },
    pending,
  );
  if (failed) return saved;
  await ctx.db.patch("turns", turn._id, {
    openStep: next,
    nextStep: next !== undefined ? next + 1 : turn.nextStep,
  });
  return next !== undefined ? { ...saved, resume: { step: next } } : saved;
}

type Replay = { step: number; messages: MessageDoc[] }[];

/** The saved steps, in step order. A step whose rows are gone has none. */
function replayOf(rows: Doc<"messages">[], open?: number): Replay {
  const steps = new Map<number, MessageDoc[]>();
  for (const row of rows) {
    if (row.status !== "success" || row.step === open) continue;
    const list = steps.get(row.step!) ?? [];
    list.push(publicMessage(row));
    steps.set(row.step!, list);
  }
  return [...steps]
    .sort(([a], [b]) => a - b)
    .map(([step, messages]) => ({ step, messages }));
}

/**
 * The step's content as far as its calls read it: its one record with the
 * most. Each record holds its call's result too, so reading them all can read
 * more than a transaction may.
 */
async function callsAt(ctx: QueryCtx, turnId: Id<"turns">, step: number) {
  const record = await ctx.db
    .query("records")
    .withIndex("turnId_step_contentParts", (q) =>
      q.eq("turnId", turnId).eq("step", step),
    )
    .order("desc")
    .first();
  return record ? [{ content: record.content }] : [];
}

/**
 * The begin of a generation holding the turn's handle: it takes the turn's
 * next generation id, one at a time. Its rows are the turn's: the saved steps
 * replay, and its open step, if any, is its first, adopting its row and what
 * its mutation tools recorded. With none open, it replays only: its last save
 * answered the turn.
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
  if (turn.job.generation !== undefined) {
    throw new Error(USED);
  }
  const handle = args.turn!;
  const generation = turn.generations + 1;
  const atOrder = await rowsAt(ctx, turn);
  const rows = atOrder.filter((row) => row.turnId === turn._id);
  const open = turn.openStep;
  await ctx.db.patch("turns", turn._id, {
    generations: generation,
    job: { ...turn.job, generation, failure: undefined },
  });
  const resume = {
    generationId: handle,
    generation,
    turnId: turn._id,
    promptMessageId: at,
    replay: replayOf(rows, open),
  };
  if (open === undefined) return { messages: [], resume };
  // An earlier attempt's open step is retaken with what its mutation tools
  // recorded.
  const steps = [{ step: open, calls: await callsAt(ctx, turn._id, open) }];
  // The open step's row: the first its writer left, else a new one. A failed
  // step saved a row per message: the rest leave with the failure.
  const [row, ...rest] = rows.filter(
    (r) => r.status !== "success" && (r.step === undefined || r.step === open),
  );
  if (!row) {
    const saved = await addMessagesHandler(
      ctx,
      { ...args, promptMessageId: at, generationId: handle },
      undefined,
      { turnId: turn._id, step: open },
      pending,
    );
    return { ...saved, resume: { ...resume, steps } };
  }
  const left = rest.filter((r) => r.step === open && r.status === "failed");
  for (const r of left) await deleteMessage(ctx, r);
  await reportSavedMessages(
    ctx,
    args.onSaveMessages,
    left.map((doc) => ({ kind: "delete" as const, doc })),
  );
  // The same row, a new stream, nothing the old one carried. It continues
  // after whatever was saved at the order since, so the reply is the order's
  // last.
  const newest = atOrder.filter((r) => !left.includes(r)).at(-1)!;
  const stepOrder =
    newest._id !== row._id ? newest.stepOrder + 1 : row.stepOrder;
  const old =
    row.streamId && (await ctx.db.get("streamingMessages", row.streamId));
  if (old) {
    await settleStream(ctx, old, { kind: "aborted", reason: RESTARTING });
  }
  const streamId =
    args.createStream &&
    (await createStream(ctx, {
      ...args.createStream,
      threadId: row.threadId,
      userId: row.userId,
      order: row.order,
      stepOrder,
      turnId: turn._id,
    }));
  if (args.failPendingSteps) {
    await reportSavedMessages(
      ctx,
      args.onSaveMessages,
      await restartPending(ctx, await pendingAt(ctx, turn), row._id),
    );
  }
  const reopened = {
    generationId: handle,
    stepOrder,
    streamId,
    step: open,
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
  await writeMessage(ctx, row, reopened);
  return {
    messages: [publicMessage({ ...row, ...reopened })],
    streamId,
    resume: { ...resume, steps },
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
  let prompt: Pick<Doc<"messages">, "_id" | "order" | "status" | "embeddingId">;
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
      embeddingId: last.embeddingId as Doc<"messages">["embeddingId"],
    };
  } else {
    const doc = await getInScope(ctx, "messages", rest.promptMessageId!, {
      threadId: rest.threadId,
    });
    if (!doc) throw new Error(`Prompt ${rest.promptMessageId} not found`);
    await replaceAnswer(ctx, doc, rest.onSaveMessages);
    prompt = doc;
  }
  // A live turn at the prompt's order is replaced, its ending reported to the
  // sending call's hook. No live turn at another order is read.
  for (const turn of await openTurnsAt(ctx, rest.threadId, prompt.order)) {
    await endTurn(ctx, turn, "replaced", RESTARTING, {
      hook: rest.onSaveMessages,
    });
  }
  // A retry reaches only a prompt's newest turn. The prompt's live turns
  // ended above.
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
    job: {},
    generations: 0,
    nextStep: 1,
    openStep: 0,
  });
  const id = await schedule(ctx, turn, turnId, 1);
  await ctx.db.patch("turns", turnId, { job: { id } });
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
  if (args.generation !== undefined) return saveStep(ctx, args, pending);
  if (pending?.turnId) return writeTurnRow(ctx, pending, args);
  const turn = await turnOf(ctx, args.turn, args.threadId);
  if (!turn || turn.status === "ended") throw new Error(REFUSED);
  const at = turn.promptMessageId;
  return begin(ctx, atPrompt(args, at), turn, at, pending);
}

/** A save with a turn's handle answers the turn's prompt. */
function atPrompt(args: Args, at: Id<"messages">): Args {
  if (args.promptMessageId !== undefined && args.promptMessageId !== at) {
    throw new Error(
      "A save with a turn's handle answers the turn's prompt: pass its promptMessageId or none",
    );
  }
  return { ...args, promptMessageId: at };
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
  if (turn.status !== "ended") {
    // A job that never recorded its return and has no row crashed: a job
    // that returned recorded so before its row could expire. One that
    // succeeded without recording (not a generateAction) returned.
    const kind = (await ctx.db.system.get("_scheduled_functions", turn.job.id!))
      ?.state.kind;
    if (kind === "pending" || kind === "inProgress") return true;
    // A final failure is the turn's answer, whether or not its job returned.
    if (kind === "success" || turn.job.failure?.kind === "final") {
      await endReturned(ctx, turn);
      turn = (await ctx.db.get("turns", turn._id))!;
    }
  }
  // A turn that ended other than failed has no job to retry.
  if (turn.status === "ended" && turn.outcome?.kind !== "failed") {
    return false;
  }
  if (turn.retries >= MAX_RETRIES) {
    await endTurn(ctx, turn, "exhausted", turn.outcome?.reason ?? "Crashed", {
      hook: args.onSaveMessages,
    });
    return false;
  }
  // The earlier attempt's writer, if it still runs, holds no row.
  for (const row of await rowsOf(ctx, turn)) {
    if (row.generationId !== undefined) {
      await writeMessage(ctx, row, { generationId: undefined });
    }
  }
  await nextAttempt(ctx, turn, {
    status: "live",
    outcome: undefined,
    retries: turn.retries + 1,
  });
  return true;
}

/** The turn's job runs again as its next attempt, which replaces its job. */
async function nextAttempt(ctx: MutationCtx, turn: Turn, patch: Partial<Turn>) {
  const attempt = turn.attempt + 1;
  const id = await schedule(ctx, { ...turn, ...patch }, turn._id, attempt);
  await ctx.db.patch("turns", turn._id, { ...patch, attempt, job: { id } });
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
 * A delete ends a turn when it took the turn's prompt (`prompted`) or a
 * pending row of its reply, and a failed turn when it took its prompt. Older
 * complete rows leave it alone. Each turn is read again, so one the delete
 * ended already is left.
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
    if (!row || row.status === "pending") {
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
  budget: DeleteBudget,
) {
  for await (const turn of ctx.db
    .query("turns")
    .withIndex("threadId", (q) => q.eq("threadId", threadId))) {
    const left = spend(budget, turn);
    await cancelQueued(ctx, turn.job.id);
    // Ended before its records go: a handle running between this deletion's
    // transactions is refused, not run again at a deleted key.
    if (turn.status !== "ended") {
      await ctx.db.patch("turns", turn._id, ended("deleted", "Thread deleted"));
    }
    // A turn goes after the last of its records, so none outlives it. Each
    // step deletes at least one of them, or the turn, even past the budget's
    // rows, as readWithin reads at least one row.
    const records = await readWithin(
      budget,
      ctx.db
        .query("records")
        .withIndex("turnId_step_contentParts", (q) => q.eq("turnId", turn._id)),
    );
    await Promise.all(
      records.page.map((record) => ctx.db.delete("records", record._id)),
    );
    if (!records.isDone) return false;
    await ctx.db.delete("turns", turn._id);
    if (!left) return false;
  }
  return true;
}

/**
 * Durable mutation tools: each call's mutation runs once per key, its result
 * recorded in the same transaction. The key is the turn's step and the call's;
 * only the turn's generation `k`, in an open step, runs one. Anything else is
 * refused, never run unrecorded.
 */
export const runMutation = mutation({
  args: {
    threadId: v.id("threads"),
    handle: v.string(),
    args: v.any(),
    // The turn's handle, and its generation running the tool.
    turn: v.string(),
    generation: v.number(),
    step: v.number(),
    toolCallId: v.string(),
    content: v.optional(v.any()),
  },
  returns: v.any(),
  handler: async (ctx, args) => {
    const turn = await turnOf(ctx, args.turn, args.threadId);
    if (
      !turn ||
      turn.status === "ended" ||
      turn.job.generation !== args.generation ||
      turn.openStep !== args.step
    ) {
      throw new Error(REFUSED);
    }
    const key = `${stepKey(turn._id, args.step)}:${args.toolCallId}`;
    const record = await ctx.db
      .query("records")
      .withIndex("key", (q) => q.eq("key", key))
      .first();
    // A deploy between attempts may change the call's mutation: the key's
    // effect already ran, so its record answers.
    if (record) return record.output;
    const output = await ctx.runMutation(
      args.handle as FunctionHandle<"mutation">,
      args.args,
    );
    await ctx.db.insert("records", {
      key,
      turnId: turn._id,
      step: args.step,
      output: output ?? null,
      content: args.content,
      contentParts: Array.isArray(args.content) ? args.content.length : 0,
    });
    return output;
  },
});
