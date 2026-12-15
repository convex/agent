import { omitUndefined } from "../shared.js";
import { v, type Infer, type ObjectType } from "convex/values";
import {
  decodeStoredValue,
  encodeStoredValue,
} from "../streaming/storedToolValue.js";
import {
  convexValueSize,
  MAX_RECORD_INLINE_BYTES,
} from "../streaming/valueSize.js";
import type { FunctionHandle } from "convex/server";
import { internal } from "./_generated/api.js";
import type { Doc, Id } from "./_generated/dataModel.js";
import {
  internalMutation,
  mutation,
  type MutationCtx,
  type QueryCtx,
} from "./_generated/server.js";
import {
  addMessagesHandler,
  approvalClaim,
  deleteMessages,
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
import { changeRefcounts } from "./files.js";
import { vFailureKind } from "./schema.js";
import { addMessagesArgs, vOnSaveMessages, vSaved } from "./saveArgs.js";
import { omit, pick } from "convex-helpers";
import { cancelQueued, turnOfRow, turnsAt } from "./stamps.js";
import type { MessageDoc, OnSaveMessagesArgs } from "../validators.js";
import { stepWaits } from "../shared.js";

// The durable module: a turn is answered by the one generation its job hands
// the turn's handle. Nothing here infers which generation that is.
//
// The words used here:
// - turn: the reply to one prompt, one row in `turns`. `send` creates it.
// - job: the app's generateAction, scheduled once per attempt.
// - attempt: one scheduling of the job. `turn.attempt` counts them.
// - handle: the string `${turnId}#${attempt}` the job is scheduled with. An
//   earlier attempt's handle reads as missing (turnOf).
// - generation: one streamText call inside a job, numbered by `begin`. Only
//   the generation whose number is `turn.job.generation` may write.
// - step: one model call and its tool calls. `turn.openStep` is the step
//   being written; `saveStep` closes it.
// - segment: the steps between two approvals. `turn.firstStep` starts it.
// - anchor: the decision message an approval continuation answers.
//
// A job calls three mutations in order: `begin`, `saveStep` once per step,
// and `returned`. After a retry, an earlier attempt's handle no longer
// matches, and a superseded generation's number no longer matches, so their
// writes are refused. A stop ends the turn without refusing: a later save is
// accepted and told the writer has ended (`writerEnded`).

export const REFUSED = "The turn ended or was retried";
export const USED =
  "This turn's handle has a generation open or answered: pass it to one generation at a time";
const UNANSWERED = "The generation returned without answering";
const ANSWERED = "Answered";
const UNDECIDED = "Its decisions carried no generate";
const RESTARTING = "Restarting";
const CRASHED = "Crashed";
// How many times a turn's job runs again, automatically or by a retry.
const MAX_RETRIES = 4;
// The delay before each automatic run again: one run per delay.
const RETRY_DELAYS_MS = [2_000, 10_000];
// When `watchJob` checks a job after it was due to start: at 10, 30 and 60
// seconds, then each minute while the job is waiting or running. An action
// in the Convex runtime may run 30 minutes, so the checks stop after an hour
// of checks that found it running.
const WATCH_DELAYS_MS = [10_000, 20_000, 30_000];
const WATCH_EVERY_MS = 60_000;
const MAX_WATCH_CHECKS = 60;

type Args = ObjectType<typeof addMessagesArgs>;
type Turn = Doc<"turns">;
type Outcome = Extract<Turn, { status: "ended" }>["outcome"];

/** A turn's fields without its status and the fields only that status has. */
function everyStatusFields(turn: Turn) {
  const {
    _id,
    _creationTime,
    status: _status,
    outcome: _outcome,
    requestMessageId: _requestMessageId,
    continuation: _continuation,
    ...fields
  } = turn as Turn & {
    outcome?: unknown;
    requestMessageId?: unknown;
    continuation?: unknown;
  };
  return fields;
}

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

/**
 * The turn of a caller holding its handle, while the caller's generation is
 * the turn's and the turn hasn't ended; anything else such a caller does is
 * refused. A plain caller, with no handle, has none.
 */
export async function runnerOf(
  ctx: QueryCtx,
  args: { threadId: Id<"threads">; turn?: string; generation?: number },
): Promise<Turn | null> {
  if (args.turn === undefined) return null;
  const runner = await turnOf(ctx, args.turn, args.threadId);
  if (
    !runner ||
    runner.status === "ended" ||
    args.generation === undefined ||
    runner.job.generation !== args.generation
  ) {
    throw new Error(REFUSED);
  }
  return runner;
}

/**
 * Refuses any caller but the turn's own generation at a step of a turn that
 * hasn't ended: a plain caller, or another turn's generation. An ended turn's
 * step is continued as a plain one's.
 */
export async function fenceAt(
  ctx: MutationCtx,
  runner: Turn | null,
  key: { turnId: Id<"turns"> } | undefined,
) {
  if (!key || key.turnId === runner?._id) return;
  const turn = await ctx.db.get("turns", key.turnId);
  if (turn && turn.status !== "ended") throw new Error(REFUSED);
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
  afterStepOrder?: number,
) {
  return orderedMessagesStream(
    ctx,
    omitUndefined({
      threadId: at.threadId,
      sortOrder: "asc",
      startOrder: at.order,
      startOrderBound: "eq",
      afterStepOrder,
    }),
  ).collect();
}

/**
 * The step that asked for the approvals a decision answers: its approved
 * calls are that step's, whichever generation runs them. A plain
 * generation's request has no step, so its approved calls go unrecorded and
 * their claims alone keep them to one run.
 */
export async function requestStepOf(
  ctx: QueryCtx,
  decision: Doc<"messages"> | null | undefined,
) {
  if (decision?.message?.role !== "tool" || !decision.parentMessageId) {
    return undefined;
  }
  const request = await ctx.db.get("messages", decision.parentMessageId);
  return request?.turnId && request.step !== undefined
    ? { turnId: request.turnId, step: request.step }
    : undefined;
}

async function schedule(
  ctx: MutationCtx,
  turn: Pick<Turn, "threadId" | "action" | "promptMessageId" | "userId"> & {
    anchorMessageId?: Id<"messages">;
  },
  turnId: Id<"turns">,
  attempt: number,
  delayMs = 0,
): Promise<Id<"_scheduled_functions">> {
  // The app's generateAction: it records its own return (returned).
  const job = await ctx.scheduler.runAfter(
    delayMs,
    turn.action as FunctionHandle<"action">,
    {
      threadId: turn.threadId,
      promptMessageId: promptOf(turn),
      turn: handleOf(turnId, attempt),
      userId: turn.userId,
    },
  );
  // A job that dies without throwing, as one out of memory does, never calls
  // `returned`. `watchJob` reads the job's state, so its turn doesn't wait for
  // the reply's stream to time out.
  await ctx.scheduler.runAfter(
    delayMs + WATCH_DELAYS_MS[0],
    internal.generations.watchJob,
    { turnId, job, check: 0 },
  );
  return job;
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
  kind: Outcome["kind"],
  reason: string,
  how: { stop?: boolean; hook?: string; running?: boolean } = {},
) {
  // Ended first: the rows it ends report to the outcome's hook.
  await markEnded(ctx, turn, kind, reason, how.hook);
  // The job's own return needs no cancel. A queued job is no writer.
  const job = how.running ? null : await cancelQueued(ctx, turn.job.id);
  const stopsWriter = !!how.stop && job?.state.kind === "inProgress";
  for (const row of await rowsOf(ctx, turn)) {
    await endRow(ctx, row, reason, stopsWriter);
  }
}

/**
 * A turn's ending, the one place a turn ends: its hook, the ending call's or
 * else the turn's, hears it in the same transaction. A turn that had already
 * ended, like a failed one a retry finds out of retries, isn't heard again.
 */
export async function markEnded(
  ctx: MutationCtx,
  turn: Turn,
  kind: Outcome["kind"],
  reason: string,
  onSaveMessages?: string,
) {
  const hook = onSaveMessages ?? turn.onSaveMessages;
  await ctx.db.patch("turns", turn._id, {
    status: "ended",
    outcome: omitUndefined<Outcome>({ kind, reason, onSaveMessages: hook }),
    requestMessageId: undefined,
    continuation: undefined,
  });
  if (turn.status === "ended" || !hook) return;
  await ctx.scheduler.runAfter(
    0,
    hook as FunctionHandle<"mutation", OnSaveMessagesArgs>,
    {
      threadId: turn.threadId,
      messages: [],
      ended: { promptMessageId: turn.promptMessageId, outcome: kind, reason },
    },
  );
}

/** The turn's pending rows. */
async function rowsOf(ctx: MutationCtx, turn: Turn) {
  return (await pendingAt(ctx, turn)).filter((row) => row.turnId === turn._id);
}

/**
 * A generateAction's return, recorded by the action itself, with what lets
 * its attempt run again: its own error's kind, or "retryable" for a job that
 * leaves failures to retryGeneration. A job that threw leaves a failed turn a
 * retry may run again, unless its generation failed for good. One that
 * returned after a retryable failure is failed. A transient failure of a live
 * turn with no generation open runs the job again, after a delay, while
 * delays are left, unless another generation of its attempt failed otherwise.
 */
export const returned = mutation({
  args: {
    threadId: v.id("threads"),
    turn: v.string(),
    error: v.optional(v.string()),
    failure: v.optional(vFailureKind),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    const turn = await turnOf(ctx, args.turn, args.threadId);
    if (!turn || turn.status === "ended" || turn.status === "waiting") {
      if (turn?.status === "ended") await writerEnded(ctx, turn);
      return null;
    }
    const job =
      args.failure ?? (args.error === undefined ? undefined : "retryable");
    // A generation still open when the job returned may still be writing.
    await jobOver(
      ctx,
      turn,
      job,
      args.error,
      turn.job.generation !== undefined,
    );
    return null;
  },
});

/** Runs a returned or crashed job again if all its failures allow it. */
async function jobOver(
  ctx: MutationCtx,
  turn: Turn,
  job: Failure["kind"] | undefined,
  error: string | undefined,
  writing: boolean,
) {
  const prior = turn.job.failure?.kind;
  const kind =
    job === undefined || (prior !== undefined && outranks(prior, job))
      ? prior
      : job;
  const delayMs =
    !writing && kind === "transient"
      ? RETRY_DELAYS_MS[turn.retries]
      : undefined;
  if (delayMs === undefined) await endReturned(ctx, turn, error);
  else await runAgain(ctx, turn, delayMs);
}

/**
 * Where a live turn's current attempt is, as its scheduled job tells:
 * - delayed: an automatic run waiting out its delay. It hasn't started, and
 *   it was counted when it was scheduled.
 * - queued: due, and waiting for the scheduler to start it.
 * - running: started.
 * - returned: it succeeded without recording its return.
 * - crashed: it failed without recording its return.
 * - lost: its job's row expired, or it was cancelled.
 */
type Attempt =
  | { phase: "delayed"; jobId: Id<"_scheduled_functions"> }
  | { phase: "queued" }
  | { phase: "running" }
  | { phase: "returned" }
  | { phase: "crashed"; error: string }
  | { phase: "lost" };

async function attemptOf(ctx: QueryCtx, turn: Turn): Promise<Attempt> {
  const job =
    turn.job.id === undefined
      ? null
      : await ctx.db.system.get("_scheduled_functions", turn.job.id);
  switch (job?.state.kind) {
    case "pending":
      return job.scheduledTime > Date.now()
        ? { phase: "delayed", jobId: job._id }
        : { phase: "queued" };
    case "inProgress":
      return { phase: "running" };
    case "success":
      return { phase: "returned" };
    case "failed":
      return { phase: "crashed", error: job.state.error || CRASHED };
    case "canceled":
    case undefined:
      return { phase: "lost" };
  }
}

/**
 * Whether a live turn's job crashed: it failed without recording its return,
 * so no writer of it runs. A crash is a transient failure unless the step it
 * cut off started an `execute` tool, or the job leaves failures to
 * retryGeneration.
 */
export async function crashed(ctx: MutationCtx, turn: Turn) {
  if (turn.status !== "live") return false;
  const attempt = await attemptOf(ctx, turn);
  if (attempt.phase !== "crashed") return false;
  const { held } = turn.job;
  const kind =
    held === "job" || (held !== undefined && held === turn.openStep)
      ? "retryable"
      : "transient";
  await jobOver(ctx, turn, kind, attempt.error, false);
  return true;
}

/**
 * Checks a turn's job while the turn is live and the job is the turn's
 * current one, and ends its attempt as `retry` would once it has stopped
 * without recording its return. A job not yet started is checked again each
 * WATCH_EVERY_MS; a running one after the next of WATCH_DELAYS_MS, then each
 * WATCH_EVERY_MS, for MAX_WATCH_CHECKS checks.
 */
export const watchJob = internalMutation({
  args: {
    turnId: v.id("turns"),
    job: v.id("_scheduled_functions"),
    check: v.number(),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    const turn = await ctx.db.get("turns", args.turnId);
    if (turn?.status !== "live" || turn.job.id !== args.job) return null;
    const attempt = await attemptOf(ctx, turn);
    switch (attempt.phase) {
      case "delayed":
      case "queued":
        await ctx.scheduler.runAfter(
          WATCH_EVERY_MS,
          internal.generations.watchJob,
          args,
        );
        return null;
      case "running":
        if (args.check >= MAX_WATCH_CHECKS) return null;
        await ctx.scheduler.runAfter(
          WATCH_DELAYS_MS[args.check + 1] ?? WATCH_EVERY_MS,
          internal.generations.watchJob,
          { ...args, check: args.check + 1 },
        );
        return null;
      case "crashed":
        await crashed(ctx, turn);
        return null;
      case "returned":
        await endReturned(ctx, turn);
        return null;
      case "lost":
        return null;
    }
  },
});

/**
 * Leaves a crash of the turn's job to retryGeneration: the job calls this as
 * it starts if it set `retryFailures: false`, and otherwise before its step
 * runs its first `execute` tool, which a crash's rerun would run again. An
 * approved `execute` call holds its step as it is claimed.
 */
export const holdCrash = mutation({
  args: {
    threadId: v.id("threads"),
    turn: v.string(),
    step: v.optional(v.number()),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    const turn = await turnOf(ctx, args.turn, args.threadId);
    if (turn?.status === "live") await hold(ctx, turn, args.step ?? "job");
    return null;
  },
});

export async function hold(ctx: MutationCtx, turn: Turn, at: number | "job") {
  if (turn.job.held === "job") return;
  await ctx.db.patch("turns", turn._id, { job: { ...turn.job, held: at } });
}

/**
 * The one way a turn's job runs again, as its next attempt, which counts:
 * by a retry at once, or automatically after a delay.
 */
async function runAgain(ctx: MutationCtx, turn: Turn, delayMs = 0) {
  // The earlier attempt's writer, if it still runs, holds no row.
  for (const row of await rowsOf(ctx, turn)) {
    if (row.generationId !== undefined) {
      await writeMessage(ctx, row, { generationId: undefined });
    }
  }
  await nextAttempt(ctx, turn, { retries: turn.retries + 1 }, delayMs);
}

async function endReturned(
  ctx: MutationCtx,
  turn: Turn,
  error?: string,
  hook?: string,
) {
  const failure = turn.job.failure;
  const how = { running: true, ...(hook !== undefined && { hook }) };
  // A failure no retry may run again is out of retries.
  const failed = turn.retries >= MAX_RETRIES ? "exhausted" : "failed";
  if (failure?.kind === "final") {
    await endTurn(ctx, turn, "exhausted", failure.reason, how);
  } else if (error !== undefined) {
    await endTurn(ctx, turn, failed, error, how);
  } else if (failure) {
    await endTurn(ctx, turn, failed, failure.reason, how);
  } else if (turn.openStep !== undefined) {
    // It returned with its step open, as a retry whose stopWhen ends before
    // it does: a retry may answer it.
    await endTurn(ctx, turn, failed, UNANSWERED, how);
  } else {
    // Its last save closed its step: it answered.
    await endTurn(ctx, turn, "answered", ANSWERED, how);
  }
}

/**
 * A write into a turn's row from anything but a generation of the turn: as
 * on main, unless a stop took the row off its writer.
 */
export async function writeTurnRow(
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
  turn: Extract<Turn, { status: "ended" }>,
  save?: { args: Args; row: Doc<"messages"> },
): Promise<Saved> {
  const { reason, onSaveMessages } = turn.outcome;
  const content = save?.args.messages.filter((m) => m.status !== "pending");
  if (save && content!.length > 0) {
    return addMessagesHandler(
      ctx,
      omitUndefined({
        ...save.args,
        createStream: undefined,
        onSaveMessages,
        messages: content!.map((m) => ({
          ...m,
          status: "failed" as const,
          error: reason,
        })),
      }),
      undefined,
      omitUndefined({ turnId: turn._id, step: save.row.step }),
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

type Failure = { kind: Infer<typeof vFailureKind>; reason: string };

/**
 * An attempt's failures rank transient < retryable < final, and the attempt
 * keeps its worst: a later report replaces it unless it is strictly milder.
 */
const RANK = { transient: 0, retryable: 1, final: 2 } as const;
const outranks = (a: Failure["kind"], b: Failure["kind"]) => RANK[a] > RANK[b];

/**
 * A turn generation's failure, reported with its handle and id: a retryable
 * one a retry may answer, a final one ends the turn. Only the turn's
 * current generation's counts, and ends its reply, and only while the turn is
 * live. A stopped turn's writer ends with it.
 */
export async function generationFailed(
  ctx: MutationCtx,
  args: {
    handle: string;
    generation: number;
    threadId: Id<"threads">;
    failure: Failure;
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
    const prior = turn.job.failure;
    await ctx.db.patch("turns", turn._id, {
      job: omitUndefined({
        ...turn.job,
        failure:
          prior !== undefined && outranks(prior.kind, args.failure.kind)
            ? prior
            : args.failure,
        generation: undefined,
      }),
    });
  }
}

type Part = {
  type: string;
  approvalId?: string;
  toolCallId?: string;
  providerExecuted?: boolean;
};
const partsOf = (m: { message?: { content: unknown } }) =>
  Array.isArray(m.message?.content) ? (m.message.content as Part[]) : [];

/**
 * A step's save by the turn's generation `k`: only while `k` is the turn's
 * generation and the step is open. A saved step closes; one saved failed
 * stays open, and leaves the turn as it was. A save that adds a pending row
 * opens the next step for it.
 */
async function saveTurnStep(
  ctx: MutationCtx,
  args: Args,
  writer: { turn: string; generation: number; step?: number },
  pending: Doc<"messages"> | null,
): Promise<Saved> {
  const turn = await turnOf(ctx, writer.turn, args.threadId);
  const step = writer.step;
  if (
    !turn ||
    turn.job.generation !== writer.generation ||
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
    atPrompt(args, promptOf(turn)),
    undefined,
    omitUndefined({ turnId: turn._id, step, next }),
    pending,
  );
  // A save into a row something else failed fails every row it writes.
  if (saved.messages.some((m) => m.status === "failed")) return saved;
  // A last step that asks for approvals ends the generation: the turn waits
  // on the row asking. One that waits only on a client's output answers it.
  const waits = continues ? undefined : stepWaits(saved.messages);
  const request =
    waits?.kind === "awaitsApproval"
      ? saved.messages.find((m) =>
          partsOf(m).some(
            (p) =>
              p.type === "tool-approval-request" &&
              waits.approvals.has(p.approvalId!),
          ),
        )
      : undefined;
  await ctx.db.patch("turns", turn._id, {
    openStep: next,
    nextStep: next !== undefined ? next + 1 : turn.nextStep,
    ...(request && {
      status: "waiting",
      requestMessageId: request._id as Id<"messages">,
    }),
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
async function beginGeneration(
  ctx: MutationCtx,
  args: Args,
  handle: string,
  turn: Turn,
  at: Id<"messages">,
): Promise<Saved> {
  if (turn.job.generation !== undefined) {
    throw new Error(USED);
  }
  const generation = turn.generations + 1;
  const atOrder = await rowsAt(ctx, turn);
  // The current segment's rows: after an approval, its continuation's.
  const rows = atOrder.filter(
    (row) =>
      row.turnId === turn._id &&
      (row.step === undefined || row.step >= turn.firstStep),
  );
  const open = turn.openStep;
  await ctx.db.patch("turns", turn._id, {
    generations: generation,
    job: { ...turn.job, generation },
  });
  const resume = {
    generationId: handle,
    generation,
    turnId: turn._id,
    promptMessageId: at,
    order: turn.order,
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
      null,
    );
    return { ...saved, resume: { ...resume, steps } };
  }
  const left = rest.filter((r) => r.step === open && r.status === "failed");
  await deleteMessages(ctx, left);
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
    (await createStream(
      ctx,
      omitUndefined({
        ...args.createStream,
        threadId: row.threadId,
        userId: row.userId,
        order: row.order,
        stepOrder,
        savedSteps: 0,
        turnId: turn._id,
      }),
    ));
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
  return omitUndefined({
    messages: [publicMessage(omitUndefined({ ...row, ...reopened }))],
    streamId,
    resume: { ...resume, steps },
  });
}

/** A send with `generate`. Its turn becomes its prompt's answer. */
export async function send(ctx: MutationCtx, args: Args): Promise<Saved> {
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
    saved = await addMessagesHandler(
      ctx,
      omitUndefined({
        ...rest,
        order: rest.order ?? "next",
        promptMessageId: undefined,
      }),
    );
    const last = saved.messages.at(-1)!;
    prompt = omitUndefined({
      _id: last._id as Id<"messages">,
      order: last.order,
      status: last.status,
      embeddingId: last.embeddingId as Doc<"messages">["embeddingId"],
    });
  } else {
    const doc = await getInScope(ctx, "messages", rest.promptMessageId!, {
      threadId: rest.threadId,
    });
    if (!doc) throw new Error(`Prompt ${rest.promptMessageId} not found`);
    await reportSavedMessages(
      ctx,
      rest.onSaveMessages,
      await replaceAnswer(ctx, doc, doc.answer, rest.onSaveMessages),
    );
    prompt = doc;
  }
  if (prompt.status === "failed") {
    throw new Error(`Prompt ${prompt._id} failed: no prompt holds it`);
  }
  // Turns at the prompt's order, and waiting turns before it, end. Both use
  // the sending call's hook.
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
    await endTurn(
      ctx,
      turn,
      "replaced",
      RESTARTING,
      omitUndefined({
        hook: rest.onSaveMessages,
      }),
    );
  }
  // Every live turn of the thread is read, at any order: a job that crashed
  // with no stream left to time out, before its begin or after its
  // generation ended, is noticed only here, and its turn runs again or ends
  // as a stream's timeout would do. A live turn whose job didn't crash is
  // left as it is.
  const live = await ctx.db
    .query("turns")
    .withIndex("threadId_status_order", (q) =>
      q.eq("threadId", rest.threadId).eq("status", "live"),
    )
    .collect();
  for (const turn of live) await crashed(ctx, turn);
  // A retry reaches only a prompt's newest turn. A continuation's prompt is
  // its anchor. The prompt's open turns ended above.
  for (const old of await turnsAt(ctx, prompt._id)) {
    if (old.status === "ended" && old.outcome.kind === "failed") {
      await ctx.db.patch("turns", old._id, {
        outcome: { ...old.outcome, kind: "replaced" },
      });
    }
  }
  const userId =
    rest.userId || (await ctx.db.get("threads", rest.threadId))?.userId;
  const turn = {
    threadId: rest.threadId,
    order: prompt.order,
    promptMessageId: prompt._id,
    action: generate!,
    ...(userId !== undefined && { userId }),
  };
  const turnId = await ctx.db.insert(
    "turns",
    omitUndefined({
      ...turn,
      retries: 0,
      onSaveMessages: rest.onSaveMessages,
      status: "live",
      attempt: 1,
      job: {},
      generations: 0,
      nextStep: 1,
      openStep: 0,
      firstStep: 0,
    }),
  );
  const id = await schedule(ctx, turn, turnId, 1);
  await ctx.db.patch("turns", turnId, { job: { id } });
  await writeMessage(ctx, prompt, { turnPrompt: true, answer: turnId });
  return saved;
}

/**
 * A generation's first call, with the handle its job was scheduled with. It
 * takes the turn's next generation number. Only when a step is open does it
 * add the pending row its reply streams into, or reopen the one an earlier
 * attempt left. It returns the saved steps, which the generation replays
 * without a model call, and the open step, if any, which it runs first.
 */
export const begin = mutation({
  args: {
    turn: v.string(),
    ...pick(addMessagesArgs, [
      "threadId",
      "userId",
      "promptMessageId",
      "failPendingSteps",
      "createStream",
    ]),
    onSaveMessages: vOnSaveMessages,
  },
  returns: vSaved,
  handler: async (ctx, { turn: handle, ...args }): Promise<Saved> => {
    const turn = await turnOf(ctx, handle, args.threadId);
    if (!turn || turn.status === "ended") throw new Error(REFUSED);
    const at = promptOf(turn);
    const pending = {
      message: { role: "assistant" as const, content: [] },
      status: "pending" as const,
    };
    return beginGeneration(
      ctx,
      atPrompt({ ...args, messages: [pending] }, at),
      handle,
      turn,
      at,
    );
  },
});

/**
 * A generation's save of the step it has open. `turn` and `generation` are
 * the handle and number its begin returned. A save from an earlier attempt or
 * an earlier generation, or of a step that isn't open, throws REFUSED.
 */
export const saveStep = mutation({
  args: {
    turn: v.string(),
    generation: v.number(),
    step: v.optional(v.number()),
    ...omit(addMessagesArgs, [
      "generate",
      "idempotencyKey",
      "order",
      "reuseReply",
      "replaceReply",
      "createStream",
    ]),
  },
  returns: vSaved,
  handler: async (ctx, { turn, generation, step, ...args }): Promise<Saved> => {
    const pending = args.pendingMessageId
      ? await getInScope(ctx, "messages", args.pendingMessageId, {
          threadId: args.threadId,
        })
      : null;
    // The row is gone: a new answer to its prompt replaced the turn, or a
    // delete took the row.
    if (args.pendingMessageId !== undefined && !pending) {
      throw new Error(REFUSED);
    }
    return saveTurnStep(
      ctx,
      args,
      omitUndefined({ turn, generation, step }),
      pending,
    );
  },
});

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
  if (turn.status === "live") {
    // A job that never recorded its return and has no row crashed: a job
    // that returned recorded so before its row could expire. One that
    // succeeded without recording (not a generateAction) returned.
    const attempt = await attemptOf(ctx, turn);
    if (attempt.phase === "queued" || attempt.phase === "running") {
      return true;
    }
    if (attempt.phase === "delayed") {
      // The same attempt, at once: it was counted when it was scheduled.
      await ctx.scheduler.cancel(attempt.jobId);
      const id = await schedule(ctx, turn, turn._id, turn.attempt);
      await ctx.db.patch("turns", turn._id, { job: { ...turn.job, id } });
      return true;
    }
    // A final failure ends the turn, whether or not its job returned.
    if (attempt.phase === "returned" || turn.job.failure?.kind === "final") {
      await endReturned(ctx, turn, undefined, args.onSaveMessages);
      turn = (await ctx.db.get("turns", turn._id))!;
    }
  }
  // A waiting turn, or one that ended other than failed, has no job to retry.
  if (
    turn.status === "waiting" ||
    (turn.status === "ended" && turn.outcome.kind !== "failed")
  ) {
    return false;
  }
  if (turn.retries >= MAX_RETRIES) {
    const reason = turn.status === "ended" ? turn.outcome.reason : CRASHED;
    await endTurn(
      ctx,
      turn,
      "exhausted",
      reason,
      omitUndefined({
        hook: args.onSaveMessages,
      }),
    );
    return false;
  }
  await runAgain(ctx, turn);
  return true;
}

/**
 * The turn's job runs again as its next attempt, which replaces its job. The
 * turn is live again: an ended turn's outcome and a waiting turn's request and
 * continuation are removed.
 */
async function nextAttempt(
  ctx: MutationCtx,
  turn: Turn,
  patch: Partial<
    Pick<
      Turn,
      | "action"
      | "anchorMessageId"
      | "retries"
      | "firstStep"
      | "openStep"
      | "nextStep"
    >
  > & {
    // `respond` passes `onSaveMessages: undefined` on purpose: spread over the
    // stored turn in the `ctx.db.replace` below, it removes the turn's old
    // hook, so a continuation named without a hook reports to none.
    onSaveMessages?: string | undefined;
  },
  delayMs = 0,
) {
  const attempt = turn.attempt + 1;
  const id = await schedule(
    ctx,
    { ...turn, ...patch },
    turn._id,
    attempt,
    delayMs,
  );
  // Replaced, not patched: a live turn's schema has no `outcome`,
  // `requestMessageId` or `continuation`, and convex-test rejects a patch
  // that names a field the new status doesn't have, even as undefined. Read
  // again so the replace keeps any write this mutation already made.
  const current = (await ctx.db.get("turns", turn._id))!;
  await ctx.db.replace(
    "turns",
    turn._id,
    // `omitUndefined` runs after the spreads, so `patch.onSaveMessages:
    // undefined` still removes the stored hook, as `ctx.db.replace` did when
    // it dropped the undefined field itself.
    omitUndefined({
      ...everyStatusFields(current),
      ...patch,
      status: "live",
      attempt,
      job: { id },
    }),
  );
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
 * any row of a live turn's reply, a failed one waiting to run again included,
 * or the request row a waiting turn waits on, and a failed turn when it took
 * its prompt or anchor. A waiting turn's other rows leave it alone. Each turn
 * is read again, so one the delete ended already is left.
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
      if (!row && turn.outcome.kind === "failed") {
        await ctx.db.patch("turns", turnId, {
          outcome: { ...turn.outcome, kind: "deleted" },
        });
      }
      continue;
    }
    // The request a waiting turn waits on, by its own row: a decision's
    // delete leaves its call undecided, and the turn waiting.
    if (!row || turn.status === "live" || row._id === turn.requestMessageId) {
      await endTurn(
        ctx,
        turn,
        "deleted",
        "Message deleted",
        omitUndefined({
          stop: true,
          hook: onSaveMessages,
        }),
      );
    }
  }
}

/**
 * Thread deletion, first: the thread's turns end, so no queued job starts and
 * a running job's handle is refused, not run again at a deleted key.
 */
export async function endTurnsOf(
  ctx: MutationCtx,
  threadId: Id<"threads">,
  budget: DeleteBudget,
  onSaveMessages: string | undefined,
) {
  for (const status of ["live", "waiting"] as const) {
    const open = await readWithin(
      budget,
      ctx.db
        .query("turns")
        .withIndex("threadId_status_order", (q) =>
          q.eq("threadId", threadId).eq("status", status),
        ),
    );
    for (const turn of open.page) {
      await cancelQueued(ctx, turn.job.id);
      await markEnded(ctx, turn, "deleted", "Thread deleted", onSaveMessages);
    }
    if (!open.isDone) return false;
  }
  return true;
}

/**
 * Thread deletion, after its messages and approval claims: the ended turns
 * go with their records. An approved call's run needs its claim and a new
 * claim its decision, so none runs again at a key whose record went.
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
    // A turn goes after the last of its records, so none outlives it. Each
    // step deletes at least one of them, or the turn, even past the budget's
    // rows. A record's files are released with it, not summed with the
    // other records', so the budget counts them before the next record.
    for await (const record of ctx.db
      .query("records")
      .withIndex("turnId_step_contentParts", (q) => q.eq("turnId", turn._id))) {
      const files = await changeRefcounts(ctx, [
        { previous: record.fileIds ?? [], next: [] },
      ]);
      if (record.storedOutput !== undefined) {
        await ctx.storage.delete(record.storedOutput.storageId);
      }
      await ctx.db.delete("records", record._id);
      const spent = [record, ...files].map((doc) => spend(budget, doc));
      if (spent.includes(false)) return false;
    }
    await ctx.db.delete("turns", turn._id);
    if (!left) return false;
  }
  return true;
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
  if (
    args.generate &&
    turn?.status === "ended" &&
    turn.outcome.kind === "stopped"
  ) {
    throw new Error("The turn was stopped");
  }
  const awaited =
    turn?.status === "waiting" && turn.requestMessageId === request._id;
  const saved = await addMessagesHandler(
    ctx,
    omitUndefined({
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
    }),
    undefined,
    awaited ? { turnId: turn._id, step: request.step! } : undefined,
  );
  const messageId = saved.messages[0]._id as Id<"messages">;
  // The request's step: its row and what was saved after it at its order.
  // The awaited request's are those stamped with its step, as each of its
  // decisions is; a plain generation can save at the same order.
  const stepRows = [
    request,
    ...(await rowsAt(ctx, request, request.stepOrder)),
  ].filter(
    (r) => !awaited || (r.turnId === request.turnId && r.step === request.step),
  );
  const allAnswered = stepWaits(stepRows).kind === "answered";
  const continuation = args.generate
    ? {
        action: args.generate,
        ...(args.onSaveMessages !== undefined && {
          onSaveMessages: args.onSaveMessages,
        }),
      }
    : awaited
      ? turn.continuation
      : undefined;
  if (!allAnswered) {
    if (awaited && args.generate) {
      await ctx.db.patch("turns", turn._id, { continuation });
    }
    return { messageId };
  }
  if (!awaited) {
    if (args.generate) {
      await send(
        ctx,
        omitUndefined({
          threadId: args.threadId,
          promptMessageId: messageId,
          messages: [],
          userId: turn?.userId,
          generate: args.generate,
          onSaveMessages: args.onSaveMessages,
        }) as Args,
      );
    }
    return { messageId };
  }
  if (!continuation) {
    // The app continues it, as without durability: nothing answered it.
    await endTurn(
      ctx,
      turn,
      "stopped",
      UNDECIDED,
      omitUndefined({
        hook: args.onSaveMessages,
      }),
    );
    return { messageId };
  }
  // A new segment: its own attempts, retries and first step, open.
  await nextAttempt(ctx, turn, {
    action: continuation.action,
    // The continuation's endings go to the hook of the call that named it.
    onSaveMessages: continuation.onSaveMessages,
    anchorMessageId: messageId,
    retries: 0,
    firstStep: turn.nextStep,
    openStep: turn.nextStep,
    nextStep: turn.nextStep + 1,
  });
  return { messageId };
}

/** The mutation return value that `insertRecord` saved for a call. */
async function outputOfRecord(ctx: MutationCtx, record: Doc<"records">) {
  if (record.storedOutput === undefined) return record.output;
  const blob = await ctx.storage.get(record.storedOutput.storageId);
  if (!blob) {
    throw new Error(`The recorded output of ${record.key} is missing its file`);
  }
  return decodeStoredValue(await blob.text(), record.storedOutput.encoding);
}

/**
 * A call's record, which owns the files its step's content stores. A record
 * also holds its step's model content, and a thread's deletion reads every
 * record of a turn, so an output over MAX_RECORD_INLINE_BYTES goes to file
 * storage, with `ctx.storage.store`, which a mutation has from convex 1.48.
 */
async function insertRecord(
  ctx: MutationCtx,
  record: Omit<
    Doc<"records">,
    "_id" | "_creationTime" | "contentParts" | "storedOutput"
  >,
) {
  const stored =
    convexValueSize(record.output) > MAX_RECORD_INLINE_BYTES
      ? { output: null, storedOutput: await storeOutput(ctx, record.output) }
      : {};
  const parts: { fileId?: Id<"files"> }[] = Array.isArray(record.content)
    ? record.content
    : [];
  const fileIds = [
    ...new Set(parts.flatMap((p) => (p.fileId ? [p.fileId] : []))),
  ];
  await changeRefcounts(ctx, [{ previous: [], next: fileIds }]);
  await ctx.db.insert("records", {
    ...record,
    ...stored,
    contentParts: parts.length,
    ...(fileIds.length ? { fileIds } : {}),
  });
}

async function storeOutput(ctx: MutationCtx, output: unknown) {
  const { text, encoding } = encodeStoredValue(output);
  return { storageId: await ctx.storage.store(new Blob([text])), encoding };
}

/**
 * A tool call's idempotency key, for an effect outside Convex. The model's calls
 * are recorded first: a retry of the step runs these calls again, with these
 * ids, and doesn't ask the model for new ones.
 */
export const callKey = mutation({
  args: {
    threadId: v.id("threads"),
    turn: v.string(),
    generation: v.number(),
    step: v.number(),
    toolCallId: v.string(),
    content: v.any(),
  },
  returns: v.string(),
  handler: async (ctx, args): Promise<string> => {
    const turn = await runnerOf(ctx, args);
    if (turn?.openStep !== args.step) throw new Error(REFUSED);
    const callKey = `${stepKey(turn._id, args.step)}:${args.toolCallId}`;
    // runMutation's records are at keys that start with a turn's id, which has
    // no ":", so no call id can make one of them equal this.
    const key = `key:${callKey}`;
    const record = await ctx.db
      .query("records")
      .withIndex("key", (q) => q.eq("key", key))
      .first();
    if (!record) {
      await insertRecord(ctx, {
        key,
        turnId: turn._id,
        step: args.step,
        output: null,
        content: args.content,
      });
    }
    return callKey;
  },
});

/** Where a call's mutation is recorded, as its caller names it. */
const vCallAt = {
  threadId: v.id("threads"),
  // The runner's turn's handle and generation, and the open step it runs.
  turn: v.optional(v.string()),
  generation: v.optional(v.number()),
  step: v.optional(v.number()),
  // An approved call's: its approval, and the generation that claimed it.
  approvalId: v.optional(v.string()),
  generationId: v.optional(v.string()),
  toolCallId: v.string(),
};

type RecordAt =
  /** Its record's key: the open step's, or an approved call's claim's. */
  | { kind: "keyed"; key: string; turnId: Id<"turns">; step: number }
  /** A plain request's approved call: its claim alone keeps it to one run. */
  | { kind: "claimed" }
  | { kind: "refused" };

/**
 * Where a call's mutation is recorded: the step the runner's generation `k`
 * has open, or an approved call's, the step that asked for it, which its
 * claim holds, whichever step the retry now runs. Only the claimer reaches
 * an approved call's record, and only while its own turn's generation is
 * `k`.
 */
async function recordAt(
  ctx: QueryCtx,
  args: ObjectType<typeof vCallAt>,
): Promise<RecordAt> {
  const runner = await runnerOf(ctx, args);
  let at: { turnId: Id<"turns">; step: number };
  if (args.approvalId !== undefined) {
    const claim = await approvalClaim(ctx, args.threadId, args.approvalId);
    if (!claim || claim.generationId !== args.generationId) {
      return { kind: "refused" };
    }
    if (!claim.key) return { kind: "claimed" };
    // A claim whose turn is gone has lost its records.
    if (!(await ctx.db.get("turns", claim.key.turnId))) {
      return { kind: "refused" };
    }
    at = claim.key;
  } else if (args.step !== undefined && runner?.openStep === args.step) {
    at = { turnId: runner._id, step: args.step };
  } else {
    return { kind: "refused" };
  }
  return {
    kind: "keyed",
    key: `${stepKey(at.turnId, at.step)}:${args.toolCallId}`,
    ...at,
  };
}

/**
 * What a call's mutation returned, if it ran, wherever it was recorded: a
 * retry replays it for a call whose tool it no longer has.
 */
export const recordedOutput = mutation({
  args: vCallAt,
  returns: v.union(v.null(), v.object({ output: v.any() })),
  handler: async (ctx, args) => {
    const at = await recordAt(ctx, args);
    switch (at.kind) {
      case "keyed": {
        const record = await ctx.db
          .query("records")
          .withIndex("key", (q) => q.eq("key", at.key))
          .first();
        return record && { output: await outputOfRecord(ctx, record) };
      }
      case "claimed":
      case "refused":
        return null;
    }
  },
});

/**
 * Durable mutation tools: each call's mutation runs once per key, its result
 * recorded in the same transaction, where recordAt puts it. Anything else is
 * refused, never run unrecorded.
 */
export const runMutation = mutation({
  args: {
    ...vCallAt,
    // The tool's mutation, as a function handle, and the args to run it with.
    mutation: v.string(),
    args: v.any(),
    content: v.optional(v.any()),
  },
  returns: v.any(),
  handler: async (ctx, args) => {
    const at = await recordAt(ctx, args);
    switch (at.kind) {
      case "refused":
        throw new Error(REFUSED);
      case "claimed":
        return await ctx.runMutation(
          args.mutation as FunctionHandle<"mutation">,
          args.args,
        );
      case "keyed": {
        const record = await ctx.db
          .query("records")
          .withIndex("key", (q) => q.eq("key", at.key))
          .first();
        // A deploy between attempts may change the call's mutation: the
        // key's effect already ran, so its record answers.
        if (record) return await outputOfRecord(ctx, record);
        const output = await ctx.runMutation(
          args.mutation as FunctionHandle<"mutation">,
          args.args,
        );
        // Recorded whatever the turn's status, for the turn's life: a plain
        // continuation that reaches the key after the turn ended finds it.
        await insertRecord(ctx, {
          key: at.key,
          turnId: at.turnId,
          step: at.step,
          output: output ?? null,
          content: args.content,
        });
        return output;
      }
    }
  },
});
