import { convexValueSize } from "../streaming/valueSize.js";
import { assert, omit, pick } from "convex-helpers";
import { v } from "convex/values";
import {
  type MessageWithMetadataInternal,
  type StreamDelta,
  type StreamMessage,
  vStreamDelta,
  vStreamMessage,
} from "../validators.js";
import { internal } from "./_generated/api.js";
import { endOrphanedReply, pendingAt, rowsAt } from "./messages.js";
import * as generations from "./generations.js";
import { cancelQueued } from "./stamps.js";
import type { Doc, Id } from "./_generated/dataModel.js";
import {
  internalMutation,
  mutation,
  type MutationCtx,
  query,
  type QueryCtx,
  action,
} from "./_generated/server.js";
import schema from "./schema.js";
import { stream } from "convex-helpers/server/stream";
import { mergedStream } from "convex-helpers/server/stream";
import { paginator } from "convex-helpers/server/pagination";
import type {
  TransactionLimits,
  TransactionMetrics,
  WithoutSystemFields,
} from "convex/server";
import { projectPersistedUIMessageChunkSteps } from "../streaming/materializePersistedUIMessageChunks.js";
import { collectContiguousStreamParts } from "../streaming/persistedUIMessageChunks.js";
import { changeRefcount } from "./files.js";

const SECOND = 1000;
const MINUTE = 60 * SECOND;

export const MAX_DELTAS_PER_REQUEST = 1000;
const MAX_DELTAS_PER_STREAM = 100;
// A backstop shared across a step's streams. finalizeMessage recovers under
// transactionLimits of half of each limit's remaining room less one document,
// at most 7 MiB and 15,999 documents, so those trip first where Convex
// enforces transaction limits.
export const MAX_MATERIALIZATION_BYTES = 8 * 1024 * 1024;
export const MAX_MATERIALIZATION_ROWS = 16_000;
export const MAX_MATERIALIZATION_STREAMS = 10;

// Convex logs a warning once a transaction passes 80% of a limit, so batches
// stop there. That also leaves room for the work after them, and for a step
// rolled back on its cap, since a limit trips on the read that crosses it.
const BATCH_SHARE_OF_LIMITS = 0.8;
const BATCH_METRICS = [
  "bytesRead",
  "bytesWritten",
  "databaseQueries",
  "documentsRead",
  "documentsWritten",
  "functionsScheduled",
  "scheduledFunctionArgsBytes",
] as const;

/**
 * Repeats `step` while the transaction has room for another step as large as
 * the ones before it. Each repeat is a sub-transaction capped at what is left
 * of the batch's share of the limits, so a step that turns out larger is
 * rolled back and left to the next transaction instead of failing this one.
 */
export async function repeatWhileHeadroom<R extends { isDone: boolean }>(
  ctx: MutationCtx,
  result: R,
  stepsSoFar: number,
  step: (result: R, transactionLimits: TransactionLimits) => Promise<R>,
): Promise<R> {
  let previous: TransactionMetrics | undefined;
  const largest: TransactionLimits = {};
  while (!result.isDone) {
    const metrics = await ctx.meta.getTransactionMetrics();
    const limits: TransactionLimits = {};
    for (const key of BATCH_METRICS) {
      const { used, remaining } = metrics[key];
      const cost = previous ? used - previous[key].used : used / stepsSoFar;
      largest[key] = Math.max(largest[key] ?? 0, cost);
      limits[key] =
        Math.floor((used + remaining) * BATCH_SHARE_OF_LIMITS) - used;
      if (limits[key] <= 0 || limits[key] < largest[key]) return result;
    }
    previous = metrics;
    try {
      result = await step(result, limits);
    } catch (error) {
      if (isTransactionLimitError(error)) return result;
      throw error;
    }
  }
  return result;
}

// A nested call over its transactionLimits throws a plain Error with no code
// or data, so its message is the only signal. Each limit's message, from
// Convex and from convex-test, carries "(limit: N)" or "(limit: N bytes)".
function isTransactionLimitError(error: unknown) {
  return (
    error instanceof Error && /\(limit: \d+(?: bytes)?\)/.test(error.message)
  );
}

// Half the 16 MiB read limit across a request's cursors.
const MAX_DELTA_BYTES_PER_REQUEST = 8 * 1024 * 1024;
export const MAX_BYTES_READ_PER_DELETE = 1024 * 1024;

/**
 * What a deletion step may still read. Its bytes are shared by every table it
 * deletes from, so the step reads at most MAX_BYTES_READ_PER_DELETE in all.
 */
export type DeleteBudget = { rows: number; bytes: number };
export const deleteBudget = (
  rows: number,
  bytes = MAX_BYTES_READ_PER_DELETE,
): DeleteBudget => ({ rows, bytes });

/** Counts a document read against the budget: false once it is spent. */
export function spend(budget: DeleteBudget, doc: unknown) {
  budget.rows -= 1;
  budget.bytes -= convexValueSize(doc);
  return budget.rows > 0 && budget.bytes > 0;
}

/**
 * A range's documents, iterated, not paginated: repeatWhileHeadroom runs a
 * deletion under a transactionLimits cap, and on Convex cloud a .paginate()
 * whose first document crosses the cap fails the whole transaction instead of
 * throwing a limit error the caller can catch. Rows go as they are read, so
 * each page starts at the range's first remaining row, and no cursor is
 * needed. The range is done only if it was read to its end.
 */
export async function readWithin<T>(
  budget: DeleteBudget,
  docs: AsyncIterable<T>,
) {
  const page: T[] = [];
  for await (const doc of docs) {
    page.push(doc);
    if (!spend(budget, doc)) return { page, isDone: false };
  }
  return { page, isDone: true };
}
// Pages are read twice (paginate, then delete), so this is ~8 MiB per transaction.
const MAX_SYNC_DELETE_PAGES = 4;
const TIMEOUT_INTERVAL = 10 * MINUTE;
const DELETE_STREAM_DELAY = MINUTE * 5; // 5 minutes

const deltaValidator = schema.tables.streamDeltas.validator;
const streamFileRefValidator = v.object({
  url: v.string(),
  fileId: v.id("files"),
});

export const addDelta = mutation({
  args: {
    ...deltaValidator.fields,
    fileRefs: v.optional(v.array(streamFileRefValidator)),
  },
  returns: v.boolean(),
  handler: async (ctx, args) => {
    const stream = await ctx.db.get("streamingMessages", args.streamId);
    if (!stream) {
      console.warn("Stream not found", args.streamId);
      return false;
    }
    if (stream.state.kind !== "streaming") {
      return false;
    }
    const { fileRefs, ...delta } = args;
    if (fileRefs?.length) {
      const previous = stream.fileRefs ?? [];
      // The persisted chunks refer to files by URL. Several URLs can still
      // resolve to one durable file, but a URL must resolve to exactly one.
      const refsByUrl = new Map(previous.map((ref) => [ref.url, ref] as const));
      for (const ref of fileRefs) {
        const existing = refsByUrl.get(ref.url);
        if (existing && existing.fileId !== ref.fileId) {
          throw new Error(`Stream file URL maps to multiple files: ${ref.url}`);
        }
        refsByUrl.set(ref.url, ref);
      }
      const next = [...refsByUrl.values()];
      await changeRefcount(
        ctx,
        previous.map(({ fileId }) => fileId),
        next.map(({ fileId }) => fileId),
      );
      await ctx.db.patch("streamingMessages", args.streamId, {
        fileRefs: next,
      });
    }
    await ctx.db.insert("streamDeltas", delta);
    await heartbeatStream(ctx, stream);
    return true;
  },
});

export const listDeltas = query({
  args: {
    threadId: v.id("threads"),
    cursors: v.array(
      v.object({ streamId: v.id("streamingMessages"), cursor: v.number() }),
    ),
  },
  returns: v.array(vStreamDelta),
  handler: async (ctx, args): Promise<StreamDelta[]> => {
    let totalDeltas = 0;
    let bytesRemaining = MAX_DELTA_BYTES_PER_REQUEST;
    const deltas: StreamDelta[] = [];
    for (const cursor of args.cursors) {
      const stream = await getInScope(
        ctx,
        "streamingMessages",
        cursor.streamId,
        {
          threadId: args.threadId,
        },
      );
      // Clients can retain cursors after a stream has been cleaned up.
      if (!stream) continue;
      // Uses paginator: queries may only call built-in .paginate() once per
      // transaction, and this reads one page per stream.
      const { page } = await paginator(ctx.db, schema)
        .query("streamDeltas")
        .withIndex("streamId_start_end", (q) =>
          q.eq("streamId", cursor.streamId).gte("start", cursor.cursor),
        )
        .paginate({
          numItems: Math.min(
            MAX_DELTAS_PER_STREAM,
            MAX_DELTAS_PER_REQUEST - totalDeltas,
          ),
          maximumBytesRead: bytesRemaining,
          cursor: null,
        });
      totalDeltas += page.length;
      for (const d of page) {
        bytesRemaining -= convexValueSize(d);
        deltas.push(pick(d, ["streamId", "start", "end", "parts"]));
      }
      if (totalDeltas >= MAX_DELTAS_PER_REQUEST || bytesRemaining <= 0) {
        break;
      }
    }
    return deltas;
  },
});

export const create = mutation({
  args: omit(schema.tables.streamingMessages.validator.fields, [
    "state",
    "fileRefs",
    "onSaveMessages",
    "turnId",
    "saved",
    "savedSteps",
  ]),
  returns: v.id("streamingMessages"),
  handler: async (ctx, args) => {
    // A deletion aborts the live streams it reads as it deletes the thread
    // row, so reading the row here keeps a racing stream from slipping in after.
    const thread = await ctx.db.get("threads", args.threadId);
    assert(thread, `Thread ${args.threadId} not found`);
    return createStream(ctx, args);
  },
});

export async function createStream(
  ctx: MutationCtx,
  fields: Omit<
    WithoutSystemFields<Doc<"streamingMessages">>,
    "state" | "fileRefs" | "saved"
  >,
) {
  const state = { kind: "streaming" as const, lastHeartbeat: Date.now() };
  // TODO: enforce order/stepOrder uniqueness?
  const streamId = await ctx.db.insert("streamingMessages", {
    ...fields,
    state,
  });
  const timeoutFnId = await ctx.scheduler.runAfter(
    TIMEOUT_INTERVAL,
    internal.streams.timeoutStream,
    { streamId },
  );
  await ctx.db.patch("streamingMessages", streamId, {
    state: { ...state, timeoutFnId },
  });
  return streamId;
}

/**
 * The stream states each public status lists. A stream awaiting its reply's
 * fill reads as "aborted", and is listed with the live ones too: it shows in
 * the reply's place until the fill writes what it streamed into the reply.
 */
const LISTED: Record<
  StreamMessage["status"],
  Doc<"streamingMessages">["state"]["kind"][]
> = {
  streaming: ["streaming", "awaitingFill"],
  finished: ["finished"],
  aborted: ["aborted", "awaitingFill"],
};

export const list = query({
  args: {
    threadId: v.id("threads"),
    startOrder: v.optional(v.number()),
    statuses: v.optional(
      v.array(
        v.union(
          v.literal("streaming"),
          v.literal("finished"),
          v.literal("aborted"),
        ),
      ),
    ),
  },
  returns: v.array(vStreamMessage),
  handler: async (ctx, args) => {
    const kinds = new Set(
      (args.statuses ?? ["streaming"]).flatMap((status) => LISTED[status]),
    );
    const messages = await mergedStream(
      [...kinds].map((kind) =>
        stream(ctx.db, schema)
          .query("streamingMessages")
          .withIndex("threadId_state_order_stepOrder", (q) =>
            q
              .eq("threadId", args.threadId)
              .eq("state.kind", kind)
              .gte("order", args.startOrder ?? 0),
          )
          .order("desc"),
      ),
      ["order", "stepOrder"],
    ).take(100);

    return messages.map((m) => publicStreamMessage(m));
  },
});

function publicStreamMessage(m: Doc<"streamingMessages">): StreamMessage {
  return {
    streamId: m._id,
    ...(m.state.kind === "streaming" || m.state.kind === "finished"
      ? { status: m.state.kind }
      : { status: "aborted", abortReason: m.state.reason }),
    ...pick(m, [
      "format",
      "order",
      "stepOrder",
      "saved",
      "userId",
      "agentName",
      "model",
      "provider",
      "providerOptions",
    ]),
  };
}

function liveStreamsAt(
  ctx: QueryCtx,
  at: { threadId: Id<"threads">; order: number },
) {
  return ctx.db
    .query("streamingMessages")
    .withIndex("threadId_state_order_stepOrder", (q) =>
      q
        .eq("threadId", at.threadId)
        .eq("state.kind", "streaming")
        .eq("order", at.order),
    )
    .take(100);
}

export async function abortStreamsAtOrder(
  ctx: MutationCtx,
  args: { threadId: Id<"threads">; order: number; reason: string },
  keep?: Set<Id<"streamingMessages">>,
) {
  const streams = await liveStreamsAt(ctx, args);
  const ending = streams.filter((stream) => !keep?.has(stream._id));
  for (const stream of ending) {
    await settleStream(ctx, stream, { kind: "aborted", reason: args.reason });
  }
  return ending.length > 0;
}

export const abortByOrder = mutation({
  args: { threadId: v.id("threads"), order: v.number(), reason: v.string() },
  returns: v.boolean(),
  handler: async (ctx, args): Promise<boolean> => {
    const turns = await generations.openTurnsAt(ctx, args.threadId, args.order);
    const stopped = await generations.stop(ctx, turns, args.reason);
    const streams = await liveStreamsAt(ctx, args);
    for (const stream of streams) {
      await stopStream(ctx, stream, args.reason);
    }
    return streams.length > 0 || stopped;
  },
});

export const abort = mutation({
  args: {
    streamId: v.id("streamingMessages"),
    reason: v.string(),
    finalDelta: v.optional(deltaValidator),
  },
  returns: v.boolean(),
  handler: async (ctx, args) => {
    const stream = await getStream(ctx, args.streamId);
    if (!stream.turnId) {
      return stopStream(ctx, stream, args.reason, args.finalDelta);
    }
    const aborted = await settleStream(
      ctx,
      stream,
      { kind: "aborted", reason: args.reason },
      args.finalDelta,
    );
    // A stream that already ended, like an earlier step's, stops nothing.
    if (aborted) {
      const turn = await ctx.db.get("turns", stream.turnId);
      await generations.stop(ctx, [turn], args.reason);
    }
    return aborted;
  },
});

export async function abortById(
  ctx: MutationCtx,
  args: {
    streamId: Id<"streamingMessages">;
    reason: string;
    finalDelta?: WithoutSystemFields<Doc<"streamDeltas">>;
  },
) {
  return settleStream(
    ctx,
    await getStream(ctx, args.streamId),
    { kind: "aborted", reason: args.reason },
    args.finalDelta,
  );
}

/**
 * A thread, a user's messages and streams as user search finds them (by their
 * own userId), or both: one in either is in scope.
 */
export type Scope =
  | { threadId: Id<"threads">; userId?: string }
  | { threadId?: Id<"threads">; userId: string };

/**
 * Stops a plain stream that is still streaming. The pending reply carrying it
 * ends with it, keeping what it streamed, in _endStoppedReply: the stop reads
 * only the stream, as its writer may still be adding deltas, and a read of
 * them here would conflict with every one it adds.
 */
async function stopStream(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
  reason: string,
  finalDelta?: WithoutSystemFields<Doc<"streamDeltas">>,
) {
  const end = { kind: "awaitingFill" as const, reason };
  if (!(await settleStream(ctx, stream, end, finalDelta))) {
    return false;
  }
  await ctx.scheduler.runAfter(0, internal.streams._endStoppedReply, {
    streamId: stream._id,
  });
  return true;
}

/**
 * Ends the reply a stop left pending, filled with what its stream carried, in
 * one transaction. Its writer adds no delta once the stop committed. Until
 * then the stream is listed with the live ones, in the pending reply's place.
 * Whatever ends the reply first, like the writer's save or a restart, ends it
 * with the stop's reason (stopOf), and that ending's own fill, if any, writes
 * what streamed. A reply this fill can't read the stream for in one
 * transaction is filled by a later one, or ends unfilled.
 */
export const _endStoppedReply = internalMutation({
  args: { streamId: v.id("streamingMessages") },
  returns: v.null(),
  handler: async (ctx, { streamId }) => {
    const stream = await ctx.db.get("streamingMessages", streamId);
    // A fill since, for an ending of the reply that came first, made it
    // "aborted".
    if (stream?.state.kind !== "awaitingFill") return null;
    if (!(await endStreamReply(ctx, stream, stream.state.reason, "now"))) {
      await scheduleStreamCleanup(ctx, streamId);
    }
    return null;
  },
});

/**
 * Reads a message or stream in a scope. One outside it reads as missing, before
 * anything else of it is read, so a caller learns nothing outside its scope.
 */
export async function getInScope<
  TableName extends "messages" | "streamingMessages" | "turns",
>(
  ctx: QueryCtx,
  table: TableName,
  id: Id<TableName>,
  scope: Scope,
): Promise<Doc<TableName> | null> {
  const doc = await ctx.db.get(table, id);
  const inScope =
    (!!scope.threadId && doc?.threadId === scope.threadId) ||
    (!!scope.userId &&
      (doc as { userId?: string } | null)?.userId === scope.userId);
  return inScope ? doc : null;
}

export async function getStream(
  ctx: MutationCtx,
  streamId: Id<"streamingMessages">,
) {
  const stream = await ctx.db.get("streamingMessages", streamId);
  if (!stream) {
    throw new Error(`Stream not found: ${streamId}`);
  }
  return stream;
}

/**
 * Ends a stream that is still streaming, writing its final delta. One that
 * already ended is left as it is and gets no delta, since a finish can race
 * the stream's timeout.
 */
export async function settleStream(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
  end:
    | { kind: "finished"; endedAt: number }
    | { kind: "aborted"; reason: string }
    | { kind: "awaitingFill"; reason: string },
  finalDelta?: WithoutSystemFields<Doc<"streamDeltas">>,
) {
  if (finalDelta && finalDelta.streamId !== stream._id) {
    throw new Error(
      `Final delta is for stream ${finalDelta.streamId}, not ${stream._id}`,
    );
  }
  if (stream.state.kind !== "streaming") {
    return false;
  }
  if (finalDelta) {
    await ctx.db.insert("streamDeltas", finalDelta);
  }
  await cleanupTimeoutFn(ctx, stream);
  if (end.kind === "awaitingFill") {
    await ctx.db.patch("streamingMessages", stream._id, { state: end });
    return true;
  }
  const cleanupFnId = await scheduleStreamDeletion(ctx, stream._id);
  await ctx.db.patch("streamingMessages", stream._id, {
    state: { ...end, cleanupFnId },
  });
  return true;
}

/**
 * Holds the stream of a reply an orphan's ending fails for the reply's fill,
 * which reads its deltas and then schedules its deletion: a deletion scheduled
 * before is called off.
 */
export async function holdForFill(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
  reason: string,
) {
  switch (stream.state.kind) {
    case "streaming":
      await settleStream(ctx, stream, { kind: "awaitingFill", reason });
      return;
    case "awaitingFill":
      return;
    case "finished":
    case "aborted":
      await cancelQueued(ctx, stream.state.cleanupFnId);
      await ctx.db.patch("streamingMessages", stream._id, {
        state: { kind: "awaitingFill", reason },
      });
  }
}

/** Schedules an ended stream's deletion, once its reply's fill read it. */
export async function scheduleStreamCleanup(
  ctx: MutationCtx,
  streamId: Id<"streamingMessages">,
) {
  const stream = await ctx.db.get("streamingMessages", streamId);
  if (!stream || stream.state.kind === "streaming") return;
  const cleanupFnId = await scheduleStreamDeletion(ctx, streamId);
  await ctx.db.patch("streamingMessages", streamId, {
    state:
      stream.state.kind === "awaitingFill"
        ? { kind: "aborted", reason: stream.state.reason, cleanupFnId }
        : { ...stream.state, cleanupFnId },
  });
}

async function cleanupTimeoutFn(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
) {
  if (stream.state.kind === "streaming" && stream.state.timeoutFnId) {
    const timeoutFn = await ctx.db.system.get(
      "_scheduled_functions",
      stream.state.timeoutFnId,
    );
    if (timeoutFn?.state.kind === "pending") {
      await ctx.scheduler.cancel(stream.state.timeoutFnId);
    }
  }
}

// The stream's own writer ending it with an error.
export const fail = mutation({
  args: {
    streamId: v.id("streamingMessages"),
    reason: v.string(),
    finalDelta: v.optional(deltaValidator),
  },
  returns: v.boolean(),
  handler: abortById,
});

export const finish = mutation({
  args: {
    streamId: v.id("streamingMessages"),
    finalDelta: v.optional(deltaValidator),
  },
  returns: v.null(),
  handler: finishHandler,
});

export async function finishHandler(
  ctx: MutationCtx,
  args: {
    streamId: Id<"streamingMessages">;
    finalDelta?: WithoutSystemFields<Doc<"streamDeltas">>;
  },
) {
  const stream = await getStream(ctx, args.streamId);
  const end = { kind: "finished" as const, endedAt: Date.now() };
  if (!(await settleStream(ctx, stream, end, args.finalDelta))) {
    console.warn(
      `Stream trying to finish ${args.streamId} but is ${stream.state.kind}`,
    );
  }
}

export const heartbeat = mutation({
  args: { streamId: v.id("streamingMessages") },
  returns: v.null(),
  handler: async (ctx, args) => {
    const stream = await ctx.db.get("streamingMessages", args.streamId);
    if (!stream) {
      console.warn("Stream not found", args.streamId);
      return;
    }
    await heartbeatStream(ctx, stream);
  },
});

async function releaseStreamFileOwnership(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
) {
  if (!stream.fileRefs?.length) return;
  await changeRefcount(
    ctx,
    stream.fileRefs.map(({ fileId }) => fileId),
    [],
  );
}

/** A stream that leaves every list now: its deltas go after. */
export async function removeStream(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
) {
  await releaseStreamFileOwnership(ctx, stream);
  await cleanupTimeoutFn(ctx, stream);
  if (stream.state.kind === "finished" || stream.state.kind === "aborted") {
    await cancelQueued(ctx, stream.state.cleanupFnId);
  }
  await ctx.db.delete("streamingMessages", stream._id);
  await ctx.scheduler.runAfter(0, internal.streams._deleteStreamAsync, {
    streamId: stream._id,
  });
}

async function scheduleStreamDeletion(
  ctx: MutationCtx,
  streamId: Id<"streamingMessages">,
) {
  return ctx.scheduler.runAfter(
    DELETE_STREAM_DELAY,
    internal.streams._deleteStreamAsync,
    { streamId },
  );
}

async function heartbeatStream(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
): Promise<void> {
  if (stream.state.kind !== "streaming") {
    return;
  }
  if (Date.now() - stream.state.lastHeartbeat < TIMEOUT_INTERVAL / 4) {
    // Debounce heartbeating.
    return;
  }
  if (!stream.state.timeoutFnId) {
    throw new Error("Stream has no timeout function");
  }
  const timeoutFn = await ctx.db.system.get(
    "_scheduled_functions",
    stream.state.timeoutFnId,
  );
  if (!timeoutFn) {
    throw new Error("Timeout function not found");
  }
  if (timeoutFn.state.kind !== "pending") {
    throw new Error("Timeout function is not pending");
  }
  await ctx.scheduler.cancel(stream.state.timeoutFnId);
  const timeoutFnId = await ctx.scheduler.runAfter(
    TIMEOUT_INTERVAL,
    internal.streams.timeoutStream,
    { streamId: stream._id },
  );
  await ctx.db.patch("streamingMessages", stream._id, {
    state: { kind: "streaming", lastHeartbeat: Date.now(), timeoutFnId },
  });
}

export const timeoutStream = internalMutation({
  args: { streamId: v.id("streamingMessages") },
  returns: v.null(),
  handler: timeoutStreamHandler,
});

export async function timeoutStreamHandler(
  ctx: MutationCtx,
  args: { streamId: Id<"streamingMessages"> },
) {
  const stream = await ctx.db.get("streamingMessages", args.streamId);
  if (!stream || stream.state.kind !== "streaming") {
    console.warn("Stream not found", args.streamId);
    return;
  }
  const reply = await replyCarrying(ctx, stream);
  // A crashed job reports nothing: its reply's stream timing out is the sign.
  // It stays armed until a rerun's begin replaces it, so a rerun that crashes
  // before then is noticed too.
  const turn = reply?.turnId && (await ctx.db.get("turns", reply.turnId));
  if (turn && (await generations.crashed(ctx, turn))) {
    const after = await ctx.db.get("streamingMessages", stream._id);
    if (after?.state.kind === "streaming") {
      const timeoutFnId = await ctx.scheduler.runAfter(
        TIMEOUT_INTERVAL,
        internal.streams.timeoutStream,
        { streamId: stream._id },
      );
      await ctx.db.patch("streamingMessages", stream._id, {
        state: { ...after.state, timeoutFnId },
      });
    }
    return;
  }
  if (reply) return endOrphanedReply(ctx, reply, "Stream timed out");
  const cleanupFnId = await scheduleStreamDeletion(ctx, args.streamId);
  await ctx.db.patch("streamingMessages", args.streamId, {
    state: { kind: "aborted", reason: "timeout", cleanupFnId },
  });
}

async function deletePageForStreamId(
  ctx: MutationCtx,
  args: { streamId: Id<"streamingMessages">; cursor?: string },
  budget = deleteBudget(MAX_DELTAS_PER_REQUEST),
) {
  const deltas = {
    ...(await readWithin(
      budget,
      ctx.db
        .query("streamDeltas")
        .withIndex("streamId_start_end", (q) =>
          q.eq("streamId", args.streamId),
        ),
    )),
    continueCursor: "",
  };
  await Promise.all(
    deltas.page.map((d) => ctx.db.delete("streamDeltas", d._id)),
  );
  if (deltas.isDone) {
    const stream = await ctx.db.get("streamingMessages", args.streamId);
    if (stream) {
      spend(budget, stream);
      await releaseStreamFileOwnership(ctx, stream);
      await cleanupTimeoutFn(ctx, stream);
      if (
        (stream.state.kind === "finished" || stream.state.kind === "aborted") &&
        stream.state.cleanupFnId
      ) {
        const scheduledFunction = await ctx.db.system.get(
          "_scheduled_functions",
          stream.state.cleanupFnId,
        );
        if (scheduledFunction?.state.kind === "pending") {
          await ctx.scheduler.cancel(stream.state.cleanupFnId);
        }
      }
      await ctx.db.delete("streamingMessages", args.streamId);
    }
  }
  return deltas;
}

export async function releaseStreamFileOwnershipByIds(
  ctx: MutationCtx,
  streamIds: Id<"streamingMessages">[],
) {
  for (const streamId of new Set(streamIds)) {
    const stream = await ctx.db.get("streamingMessages", streamId);
    if (!stream?.fileRefs?.length) continue;
    await releaseStreamFileOwnership(ctx, stream);
    await ctx.db.patch("streamingMessages", streamId, { fileRefs: undefined });
  }
}

export async function deleteStreamsPageForThreadId(
  ctx: MutationCtx,
  args: { threadId: Id<"threads">; streamOrder?: number; deltaCursor?: string },
  budget = deleteBudget(MAX_DELTAS_PER_REQUEST),
) {
  const allStreamMessages =
    schema.tables.streamingMessages.validator.fields.state.members
      .flatMap((state) => state.fields.kind.value)
      .filter((stateKind) => stateKind !== "streaming")
      .map((stateKind) =>
        stream(ctx.db, schema)
          .query("streamingMessages")
          .withIndex("threadId_state_order_stepOrder", (q) =>
            q
              .eq("threadId", args.threadId)
              .eq("state.kind", stateKind)
              .gte("order", args.streamOrder ?? 0),
          ),
      );
  let deltaCursor = args.deltaCursor;
  const streamMessage = await mergedStream(allStreamMessages, [
    "order",
    "stepOrder",
  ]).first();
  if (!streamMessage) {
    // A live stream's writer conflicts with any read of its deltas, so it is
    // aborted and left to its own cleanup, last so that no later page in this
    // transaction reads them. All of them at once when the budget reaches
    // them all, told by reading one past it, since a later step would find
    // the ones aborted here and read their deltas. Past the budget, a later
    // step does, after their writers were told to stop.
    const live: Doc<"streamingMessages">[] = [];
    let isDone = true;
    for await (const liveStream of ctx.db
      .query("streamingMessages")
      .withIndex("threadId_state_order_stepOrder", (q) =>
        q.eq("threadId", args.threadId).eq("state.kind", "streaming"),
      )) {
      if (live.length > 0 && (budget.rows <= 0 || budget.bytes <= 0)) {
        isDone = false;
        break;
      }
      live.push(liveStream);
      spend(budget, liveStream);
    }
    for (const liveStream of live) {
      await settleStream(ctx, liveStream, {
        kind: "aborted",
        reason: "Thread deleted",
      });
    }
    return { isDone, streamOrder: undefined, deltaCursor: undefined };
  }
  spend(budget, streamMessage);
  await endDeletedStreamReply(ctx, streamMessage._id);
  const result = await deletePageForStreamId(
    ctx,
    { streamId: streamMessage._id, cursor: deltaCursor },
    budget,
  );
  if (result.isDone) {
    deltaCursor = undefined;
  }
  return { isDone: false, streamOrder: streamMessage.order, deltaCursor };
}

const deleteThreadStreamsArgs = {
  threadId: v.id("threads"),
  streamOrder: v.optional(v.number()),
  deltaCursor: v.optional(v.string()),
};
const deleteThreadStreamsReturns = v.object({
  isDone: v.boolean(),
  streamOrder: v.optional(v.number()),
  deltaCursor: v.optional(v.string()),
});
type DeleteThreadStreamsResult = {
  isDone: boolean;
  streamOrder?: number;
  deltaCursor?: string;
};

export const deleteStreamsPageForThreadIdMutation = internalMutation({
  args: deleteThreadStreamsArgs,
  returns: deleteThreadStreamsReturns,
  handler: deleteStreamsPageForThreadId,
});

export const deleteAllStreamsForThreadIdAsync = mutation({
  args: deleteThreadStreamsArgs,
  returns: deleteThreadStreamsReturns,
  handler: (ctx, args) => deleteAllStreamsForThreadIdBatch(ctx, args, false),
});

export const _deleteAllStreamsForThreadIdAsync = internalMutation({
  args: deleteThreadStreamsArgs,
  returns: deleteThreadStreamsReturns,
  handler: (ctx, args) => deleteAllStreamsForThreadIdBatch(ctx, args, true),
});

async function deleteAllStreamsForThreadIdBatch(
  ctx: MutationCtx,
  args: { threadId: Id<"threads">; streamOrder?: number; deltaCursor?: string },
  repeat: boolean,
): Promise<DeleteThreadStreamsResult> {
  let result: DeleteThreadStreamsResult = await deleteStreamsPageForThreadId(
    ctx,
    args,
  );
  if (repeat) {
    result = await repeatWhileHeadroom(
      ctx,
      result,
      1,
      (previous, transactionLimits): Promise<DeleteThreadStreamsResult> =>
        ctx.runMutation(
          internal.streams.deleteStreamsPageForThreadIdMutation,
          {
            threadId: args.threadId,
            streamOrder: previous.streamOrder,
            deltaCursor: previous.deltaCursor,
          },
          { transactionLimits },
        ),
    );
  }
  if (!result.isDone) {
    await ctx.scheduler.runAfter(
      0,
      internal.streams._deleteAllStreamsForThreadIdAsync,
      {
        threadId: args.threadId,
        streamOrder: result.streamOrder,
        deltaCursor: result.deltaCursor,
      },
    );
  }
  return result;
}

type DeleteStreamPageResult = { isDone: boolean; cursor: string };

async function deleteStreamPage(
  ctx: MutationCtx,
  args: { streamId: Id<"streamingMessages">; cursor?: string },
): Promise<DeleteStreamPageResult> {
  const deltas = await deletePageForStreamId(ctx, args);
  return { isDone: deltas.isDone, cursor: deltas.continueCursor };
}

export const _deleteStreamPage = internalMutation({
  args: { streamId: v.id("streamingMessages"), cursor: v.optional(v.string()) },
  returns: v.object({ isDone: v.boolean(), cursor: v.string() }),
  handler: deleteStreamPage,
});

function repeatStreamPages(
  ctx: MutationCtx,
  streamId: Id<"streamingMessages">,
  result: DeleteStreamPageResult,
  pages: number,
) {
  return repeatWhileHeadroom(
    ctx,
    result,
    pages,
    (previous, transactionLimits): Promise<DeleteStreamPageResult> =>
      ctx.runMutation(
        internal.streams._deleteStreamPage,
        { streamId, cursor: previous.cursor },
        { transactionLimits },
      ),
  );
}

export const deleteStreamSync = mutation({
  args: { streamId: v.id("streamingMessages") },
  returns: v.null(),
  handler: async (ctx, args) => {
    if (await endDeletedStreamReply(ctx, args.streamId)) return null;
    let result = await deleteStreamPage(ctx, args);
    let pages = 1;
    for (; !result.isDone && pages < MAX_SYNC_DELETE_PAGES; pages++) {
      result = await deleteStreamPage(ctx, { ...args, cursor: result.cursor });
    }
    result = await repeatStreamPages(ctx, args.streamId, result, pages);
    if (!result.isDone) {
      throw new Error(
        `Stream ${args.streamId} has too many deltas to delete in one transaction; use deleteStreamAsync`,
      );
    }
    return null;
  },
});

const deleteStreamArgs = {
  streamId: v.id("streamingMessages"),
  cursor: v.optional(v.string()),
};

export const deleteStreamAsync = mutation({
  args: deleteStreamArgs,
  returns: v.null(),
  handler: (ctx, args) => deleteStreamBatch(ctx, args, false),
});

export const _deleteStreamAsync = internalMutation({
  args: deleteStreamArgs,
  returns: v.null(),
  handler: (ctx, args) => deleteStreamBatch(ctx, args, true),
});

async function deleteStreamBatch(
  ctx: MutationCtx,
  args: { streamId: Id<"streamingMessages">; cursor?: string },
  repeat: boolean,
): Promise<null> {
  if (!args.cursor && (await endDeletedStreamReply(ctx, args.streamId))) {
    return null;
  }
  let result = await deleteStreamPage(ctx, args);
  if (repeat) {
    result = await repeatStreamPages(ctx, args.streamId, result, 1);
  }
  if (!result.isDone) {
    await ctx.scheduler.runAfter(0, internal.streams._deleteStreamAsync, {
      streamId: args.streamId,
      cursor: result.cursor,
    });
  }
  return null;
}

/**
 * A reply still pending when its stream is deleted has lost its writer, or is
 * about to: it ends failed, with the abort's reason if a stop ended the
 * stream. A stream's own deletion leaves it and its deltas until the reply's
 * fill has read them, whether the deletion, a stop or a timeout ended the
 * reply, and the fill schedules their deletion: returns whether a fill holds
 * the stream so. A thread's stream deletion does not wait, and the fill finds
 * the stream gone.
 */
async function endDeletedStreamReply(
  ctx: MutationCtx,
  streamId: Id<"streamingMessages">,
) {
  const stream = await ctx.db.get("streamingMessages", streamId);
  if (!stream) return false;
  return endStreamReply(
    ctx,
    stream,
    stream.state.kind === "aborted" || stream.state.kind === "awaitingFill"
      ? stream.state.reason
      : "Stream deleted",
  );
}

/**
 * Ends the pending reply a stream carries, if any: returns whether a fill
 * holds the stream, this ending's or an earlier one's.
 */
async function endStreamReply(
  ctx: MutationCtx,
  stream: Doc<"streamingMessages">,
  error: string,
  fill?: "now",
) {
  const reply = await replyCarrying(ctx, stream);
  if (!reply) {
    const ended = await rowsAt(ctx, stream, "failed");
    return ended.some((m) => m.fillFrom === stream._id);
  }
  await endOrphanedReply(ctx, reply, error, fill);
  return true;
}

async function replyCarrying(ctx: QueryCtx, stream: Doc<"streamingMessages">) {
  return (await pendingAt(ctx, stream)).find((m) => m.streamId === stream._id);
}

export const deleteAllStreamsForThreadIdSync = action({
  args: { threadId: v.id("threads") },
  returns: v.null(),
  handler: async (ctx, args) => {
    let result = await ctx.runMutation(
      internal.streams.deleteStreamsPageForThreadIdMutation,
      args,
    );
    while (!result.isDone) {
      result = await ctx.runMutation(
        internal.streams.deleteStreamsPageForThreadIdMutation,
        {
          ...args,
          streamOrder: result.streamOrder,
          deltaCursor: result.deltaCursor,
        },
      );
    }
  },
});

export async function getStreamingMessages(
  ctx: MutationCtx,
  threadId: Id<"threads">,
  order: number,
  stepOrder: number,
): Promise<Doc<"streamingMessages">[]> {
  return mergedStream(
    (["aborted", "awaitingFill", "streaming", "finished"] as const).map(
      (state) =>
        stream(ctx.db, schema)
          .query("streamingMessages")
          .withIndex("threadId_state_order_stepOrder", (q) =>
            q
              .eq("threadId", threadId)
              .eq("state.kind", state)
              .eq("order", order)
              .lte("stepOrder", stepOrder),
          )
          .order("desc"),
    ),
    ["stepOrder"],
  ).take(MAX_MATERIALIZATION_STREAMS + 1);
}

export async function getStreamingMessagesWithMetadata(
  ctx: MutationCtx,
  {
    threadId,
    order,
    stepOrder,
  }: { threadId: Id<"threads">; order: number; stepOrder: number },
  metadata: { status: "success" | "failed"; error?: string },
  // Just these streams, not every stream at the reply's position.
  streams?: Id<"streamingMessages">[],
): Promise<{
  messages: MessageWithMetadataInternal[];
  // The step of its stream each message is from, where the stream counts
  // the steps its writer saved.
  steps: (number | undefined)[];
  materializationFailures: Array<{
    streamId: Id<"streamingMessages">;
    reason: string;
  }>;
  streamsToRelease: Id<"streamingMessages">[];
  // How many steps each stream that counts its saved steps carried.
  stepCounts: { streamId: Id<"streamingMessages">; steps: number }[];
}> {
  const streamingMessages = streams
    ? (
        await Promise.all(
          streams.map((id) => ctx.db.get("streamingMessages", id)),
        )
      ).filter((s) => s !== null)
    : await getStreamingMessages(ctx, threadId, order, stepOrder);
  const failure = (streamId: Id<"streamingMessages">, reason: string) => ({
    messages: [],
    steps: [],
    materializationFailures: [{ streamId, reason }],
    streamsToRelease: [],
    stepCounts: [],
  });
  if (streamingMessages.length > MAX_MATERIALIZATION_STREAMS) {
    return failure(
      streamingMessages[0]._id,
      `Order ${order} has more than ${MAX_MATERIALIZATION_STREAMS} streams to recover`,
    );
  }
  let bytesRemaining = MAX_MATERIALIZATION_BYTES;
  let rowsRemaining = MAX_MATERIALIZATION_ROWS;
  const messages: MessageWithMetadataInternal[] = [];
  const steps: (number | undefined)[] = [];
  const streamsToRelease: Id<"streamingMessages">[] = [];
  const stepCounts: { streamId: Id<"streamingMessages">; steps: number }[] = [];
  for (const streamingMessage of streamingMessages) {
    try {
      // Iterated, not paginated: finalizeMessage reads these under a
      // transactionLimits cap, and on Convex cloud a .paginate() whose first
      // document crosses the cap fails the whole transaction with a system
      // error instead of throwing a limit error the caller can catch.
      const deltas: Doc<"streamDeltas">[] = [];
      for await (const delta of ctx.db
        .query("streamDeltas")
        .withIndex("streamId_start_end", (q) =>
          q.eq("streamId", streamingMessage._id),
        )) {
        bytesRemaining -= convexValueSize(delta);
        if (--rowsRemaining < 0 || bytesRemaining < 0) {
          throw new Error(
            `Delta logs for order ${order} exceed ${MAX_MATERIALIZATION_BYTES} bytes or ${MAX_MATERIALIZATION_ROWS} documents at stream ${streamingMessage._id}`,
          );
        }
        deltas.push(delta);
      }
      const { parts } = collectContiguousStreamParts(deltas);
      const bySteps = projectPersistedUIMessageChunkSteps(
        publicStreamMessage(streamingMessage),
        parts,
        metadata,
        streamingMessage.fileRefs,
        streamingMessage.toolResultRows === "perResult",
      );
      const projected = bySteps.flatMap((stepMessages, step) =>
        stepMessages.map((message) => ({ message, step })),
      );
      const { savedSteps } = streamingMessage;
      if (savedSteps !== undefined) {
        stepCounts.push({
          streamId: streamingMessage._id,
          steps: bySteps.length,
        });
      }
      // A stream that doesn't count its saved steps had one message saved
      // per stepOrder up to the reply's.
      const unsaved =
        savedSteps === undefined
          ? projected.slice(stepOrder - streamingMessage.stepOrder)
          : projected.filter(({ step }) => step >= savedSteps);
      for (const { message, step } of unsaved) {
        messages.push(message);
        steps.push(savedSteps === undefined ? undefined : step);
      }
      streamsToRelease.push(streamingMessage._id);
    } catch (error) {
      return failure(
        streamingMessage._id,
        error instanceof Error ? error.message : String(error),
      );
    }
  }
  return {
    messages,
    steps,
    materializationFailures: [],
    streamsToRelease,
    stepCounts,
  };
}
