import { omitUndefined } from "../shared.js";
import { assert, omit, pick } from "convex-helpers";
import { mergedStream, stream } from "convex-helpers/server/stream";
import {
  paginationOptsValidator,
  type FunctionHandle,
  type TransactionLimits,
  type WithoutSystemFields,
} from "convex/server";
import { ConvexError, type Infer, type ObjectType } from "convex/values";
import {
  DEFAULT_MESSAGE_RANGE,
  DEFAULT_RECENT_MESSAGES,
  extractText,
  isTool,
  sortedByThread,
  stepWaits,
  withDerivedReasoning,
  type StepWaits,
} from "../shared.js";
import {
  vMessageDoc,
  vMessageStatus,
  vPaginationResult,
  vProviderOptions,
  vToolContent,
  vToolResultPart,
  type MessageDoc,
  type OnSaveMessagesArgs,
} from "../validators.js";
import { api, internal } from "./_generated/api.js";
import type { Doc, Id } from "./_generated/dataModel.js";
import {
  action,
  internalMutation,
  internalQuery,
  mutation,
  type MutationCtx,
  query,
  type QueryCtx,
} from "./_generated/server.js";
import { schema, v, vFailureKind } from "./schema.js";
import { insertVector, searchVectors } from "./vector/index.js";
import {
  getVectorIdInfo,
  validateVectorDimension,
  type VectorTableId,
  vVectorId,
} from "./vector/tables.js";
import { changeRefcounts, type FileOwnership } from "./files.js";
import * as generations from "./generations.js";
import { leaveOutText, withText } from "../messageText.js";
import {
  getInScope,
  getStreamingMessages,
  getStreamingMessagesWithMetadata,
  releaseStreamFileOwnershipByIds,
  abortStreamsAtOrder,
  createStream,
  holdForFill,
  removeStream,
  scheduleStreamCleanup,
  settleStream,
  deleteBudget,
  readWithin,
} from "./streams.js";
import { partial } from "convex-helpers/validators";
import { cancelQueued, heldFrom, turnOfRow, turnsAt } from "./stamps.js";
import { addMessagesArgs, vOnSaveMessages, vSaved } from "./saveArgs.js";
import {
  APPROVAL_LOOKUP_MESSAGES,
  planToolCallResponses,
} from "../approvals.js";

export { vOnSaveMessages };

type SavedMessage = {
  kind: OnSaveMessagesArgs["messages"][number]["kind"];
  doc: Pick<Doc<"messages">, "order" | "stepOrder" | "status"> & {
    _id: string;
    threadId: string;
  };
};

// One scheduled function per thread, so each thread's hook runs and fails in
// its own transaction. Only ids and positions are passed: whole docs could
// exceed the scheduler's argument limit on a large delete.
export async function reportSavedMessages(
  ctx: MutationCtx,
  onSaveMessages: string | undefined,
  saved: SavedMessage[],
) {
  if (!onSaveMessages) return;
  const byThread = new Map<string, OnSaveMessagesArgs["messages"]>();
  for (const { kind, doc } of saved) {
    const messages = byThread.get(doc.threadId) ?? [];
    messages.push({
      kind,
      messageId: doc._id,
      order: doc.order,
      stepOrder: doc.stepOrder,
      status: doc.status,
    });
    byThread.set(doc.threadId, messages);
  }
  for (const [threadId, messages] of byThread) {
    await ctx.scheduler.runAfter(
      0,
      onSaveMessages as FunctionHandle<"mutation", OnSaveMessagesArgs>,
      { threadId, messages },
    );
  }
}

/** A save's restart of the pending rows at its order, but its own. */
export async function restartPending(
  ctx: MutationCtx,
  pendingMessages: Doc<"messages">[],
  own: Id<"messages"> | undefined,
): Promise<SavedMessage[]> {
  const restarted: Doc<"messages">[] = [];
  for (const m of pendingMessages) {
    if (m._id === own) continue;
    if (await heldFrom(ctx, m)) continue;
    restarted.push(m);
  }
  const saved = await failPending(
    ctx,
    restarted.filter((m) => !m.streamId),
    "Restarting",
  );
  for (const m of restarted) {
    if (m.streamId) await endOrphanedReply(ctx, m, "Restarting");
  }
  return saved;
}

export function publicMessage(message: Doc<"messages">): MessageDoc {
  const {
    parentMessageId: _parentMessageId,
    stepId: _stepId,
    files: _files,
    streamId: _streamId,
    generationId: _generationId,
    fillFrom: _fillFrom,
    filledFrom: _filledFrom,
    fillStep: _fillStep,
    turnId: _turnId,
    step: _step,
    turnPrompt: _turnPrompt,
    answer: _answer,
    replyKey: _replyKey,
    ...doc
  } = withText(message);
  return withDerivedReasoning(doc);
}

export const REPLACED = "Replaced by a new answer to its prompt";

/**
 * A new answer at the prompt replaces the old one, as the AI SDK's regenerate
 * does: a new turn's send replaces the answer of `turn`, the turn the prompt's
 * pointer names, and every finished one no turn wrote. A plain generation with
 * `regenerate: true` replaces only its own reply, whose rows `replaces` takes.
 * An unfinished one, ending in a tool result or an open tool call, is what a
 * plain generation continues, so it stays. The rows answering those go too,
 * whoever wrote them, except another plain generation's pending reply, which
 * the restart fails. Each turn that wrote a row that goes, or began at one,
 * ends, and its streams at the order go.
 */
export async function replaceAnswer(
  ctx: MutationCtx,
  prompt: Doc<"messages">,
  turn: Id<"turns"> | undefined,
  onSaveMessages: string | undefined,
  replaces: (row: Doc<"messages">) => boolean = () => true,
): Promise<SavedMessage[]> {
  const rows = await orderedMessagesStream(ctx, {
    threadId: prompt.threadId,
    sortOrder: "asc",
    startOrder: prompt.order,
    startOrderBound: "eq",
    afterStepOrder: prompt.stepOrder,
  }).collect();
  const plain = answering(prompt, rows, (row) => !row.turnId && replaces(row));
  const last = plain.filter((row) => row.status === "success").at(-1);
  const plainGoes =
    last?.message?.role === "assistant" &&
    stepWaits([last]).kind === "answered";
  const deleted = [
    ...(turn ? answering(prompt, rows, (row) => row.turnId === turn) : []),
    ...(plainGoes
      ? plain.filter((row) => row.turnId || row.status !== "pending")
      : []),
  ];
  const ended = new Set(turn ? [turn] : []);
  for (const row of deleted) {
    if (row.turnId) ended.add(row.turnId);
    if (row.turnPrompt) {
      for (const at of await turnsAt(ctx, row._id)) ended.add(at._id);
    }
  }
  await deleteMessages(ctx, deleted);
  for (const id of ended) {
    const doc = await getInScope(ctx, "turns", id, {
      threadId: prompt.threadId,
    });
    // A failed one too, so no retry runs it again.
    if (doc && (doc.status !== "ended" || doc.outcome?.kind === "failed")) {
      await generations.markEnded(
        ctx,
        doc,
        "replaced",
        REPLACED,
        onSaveMessages,
      );
      await cancelQueued(ctx, doc.job.id);
    }
  }
  if (deleted.length === 0 && ended.size === 0) return [];
  // A plain stream starts at its reply's first row.
  const plainSteps = new Set(
    deleted.filter((row) => !row.turnId).map((row) => row.stepOrder),
  );
  for (const kind of [
    "streaming",
    "finished",
    "aborted",
    "awaitingFill",
  ] as const) {
    const streams = await ctx.db
      .query("streamingMessages")
      .withIndex("threadId_state_order_stepOrder", (q) =>
        q
          .eq("threadId", prompt.threadId)
          .eq("state.kind", kind)
          .eq("order", prompt.order)
          .gt("stepOrder", prompt.stepOrder),
      )
      .collect();
    for (const stream of streams) {
      // A plain generation's open stream ends with its pending reply.
      if (
        stream.turnId
          ? ended.has(stream.turnId)
          : kind !== "streaming" && plainSteps.has(stream.stepOrder)
      ) {
        await removeStream(ctx, stream);
      }
    }
  }
  return deleted.map((doc) => ({ kind: "delete" as const, doc }));
}

/** The prompt's answers `direct` takes, and every row answering those. */
function answering(
  prompt: Doc<"messages">,
  rows: Doc<"messages">[],
  direct: (row: Doc<"messages">) => boolean,
) {
  const answers = new Set<Id<"messages"> | undefined>([prompt._id]);
  const answer: Doc<"messages">[] = [];
  // A row comes after the row it answers.
  for (const row of rows) {
    if (!answers.has(row.parentMessageId)) continue;
    if (row.parentMessageId === prompt._id && !direct(row)) continue;
    answers.add(row._id);
    answer.push(row);
  }
  return answer;
}

export async function deleteMessages(
  ctx: MutationCtx,
  messages: Doc<"messages">[],
) {
  for (const message of messages) {
    await ctx.db.delete("messages", message._id);
    if (message.embeddingId) {
      const { tableName } = getVectorIdInfo(ctx, message.embeddingId);
      await ctx.db.delete(tableName, message.embeddingId);
    }
  }
  await changeRefcounts(
    ctx,
    messages.map((m) => ({ previous: m.fileIds ?? [], next: [] })),
  );
}

/**
 * Deleting a message strands any generation still writing to its order, which
 * would otherwise only surface as a missing-parent failure when that generation
 * finalizes. Aborting the stream lets the in-flight run stop on its own. Its
 * pending messages are failed here, as a run whose prompt is gone abandons its
 * saves and never settles them.
 */
async function stopGenerationsAtDeleted(
  ctx: MutationCtx,
  deleted: (Doc<"messages"> | null)[],
) {
  const seen = new Set<string>();
  const failed: SavedMessage[] = [];
  const prompted: Doc<"turns">[] = [];
  for (const message of deleted) {
    if (!message) continue;
    // A turn before its first save has no row here: its prompt finds it.
    if (message.turnPrompt) prompted.push(...(await turnsAt(ctx, message._id)));
    const key = `${message.threadId}:${message.order}`;
    if (seen.has(key)) continue;
    seen.add(key);
    const pending: Doc<"messages">[] = [];
    const held = new Set<Id<"streamingMessages">>();
    for (const row of await pendingAt(ctx, message)) {
      if (!(await heldFrom(ctx, row))) pending.push(row);
      else if (row.streamId) held.add(row.streamId);
    }
    await abortStreamsAtOrder(
      ctx,
      {
        threadId: message.threadId,
        order: message.order,
        reason: "Message deleted",
      },
      held,
    );
    failed.push(...(await failPending(ctx, pending, "Message deleted")));
  }
  return { failed, prompted };
}

async function failPending(
  ctx: MutationCtx,
  messages: Doc<"messages">[],
  error: string,
  fillFrom?: Id<"streamingMessages">,
): Promise<SavedMessage[]> {
  const patch = { status: "failed" as const, error, fillFrom };
  await Promise.all(
    messages.map(async (m) => {
      await writeMessage(ctx, m, patch);
      await endRowStream(ctx, m, patch);
    }),
  );
  return messages.map((m) => ({ kind: "update", doc: { ...m, ...patch } }));
}

export const deleteByIds = mutation({
  args: {
    messageIds: v.array(v.id("messages")),
    onSaveMessages: vOnSaveMessages,
  },
  returns: v.array(v.id("messages")),
  handler: async (ctx, args) => {
    const deleted = await Promise.all(
      [...new Set(args.messageIds)].map((id) => ctx.db.get("messages", id)),
    );
    const found = deleted.filter((m) => m !== null);
    await deleteMessages(ctx, found);
    const { failed, prompted } = await stopGenerationsAtDeleted(ctx, deleted);
    await generations.endTurnsDeleted(
      ctx,
      found,
      prompted,
      args.onSaveMessages,
    );
    await reportSavedMessages(ctx, args.onSaveMessages, [
      ...found.map((doc) => ({ kind: "delete" as const, doc })),
      ...failed,
    ]);
    return found.map((m) => m._id);
  },
});

export const messageStatuses = vMessageDoc.fields.status.members.map(
  (m) => m.value,
);

const STREAM_RECOVERY_FAILURE =
  "Failed to recover persisted assistant stream output";

/**
 * Writes an existing row: every write of one goes through here (lint). A row
 * leaving pending keeps no stream link and no generation. Its stream is its
 * generation's: only a generation's own ending ends it (endRowStream). The
 * row's fill mark is what the caller passes, so any write but an orphan's
 * ending clears it, and the pending fill writes nothing. A failed row keeps no
 * vector, and a vector the row no longer names is deleted. A replace keeps
 * only the turn stamps in `next`, and the row's own prompt stamps.
 */
/**
 * A patch for `writeMessage`. Unlike `Partial`, an optional field may be set
 * to `undefined`: `ctx.db.patch` removes such a field from the row, and
 * callers clear `generationId`, `fillFrom`, `text` and others that way.
 */
export type MessagePatch = {
  [K in keyof WithoutSystemFields<
    Doc<"messages">
  >]?: undefined extends WithoutSystemFields<Doc<"messages">>[K]
    ? WithoutSystemFields<Doc<"messages">>[K] | undefined
    : WithoutSystemFields<Doc<"messages">>[K];
};

export async function writeMessage(
  ctx: MutationCtx,
  stored: Pick<
    Doc<"messages">,
    | "_id"
    | "status"
    | "streamId"
    | "generationId"
    | "embeddingId"
    | "turnPrompt"
    | "answer"
  >,
  next: MessagePatch,
  write: "patch" | "replace" = "patch",
) {
  const leaves =
    stored.status === "pending" &&
    next.status !== undefined &&
    next.status !== "pending";
  // Both marks belong to the fill: any other write clears them.
  const { fillFrom, filledFrom, fillStep } = next;
  const named =
    write === "replace" || "embeddingId" in next
      ? next.embeddingId
      : stored.embeddingId;
  const embeddingId =
    (next.status ?? stored.status) === "failed" ? undefined : named;
  for (const id of new Set([stored.embeddingId, named])) {
    if (id && id !== embeddingId) {
      await ctx.db.delete(getVectorIdInfo(ctx, id).tableName, id);
    }
  }
  if (write === "replace") {
    await ctx.db.replace(
      "messages",
      stored._id,
      omitUndefined({
        ...(next as WithoutSystemFields<Doc<"messages">>),
        embeddingId,
        streamId: leaves ? undefined : stored.streamId,
        generationId: leaves ? undefined : stored.generationId,
        fillFrom,
        filledFrom,
        fillStep,
        turnPrompt: stored.turnPrompt,
        answer: stored.answer,
      }),
    );
  } else {
    const embedding =
      "embeddingId" in next || embeddingId !== stored.embeddingId
        ? { embeddingId }
        : {};
    await ctx.db.patch(
      "messages",
      stored._id,
      leaves
        ? {
            ...next,
            ...embedding,
            streamId: undefined,
            generationId: undefined,
            fillFrom,
            filledFrom,
            fillStep,
          }
        : { ...next, ...embedding, fillFrom, filledFrom, fillStep },
    );
  }
}

/** A generation ending its pending row failed ends the row's stream with it. */
async function endRowStream(
  ctx: MutationCtx,
  stored: Doc<"messages">,
  next: { status?: string; error?: string },
) {
  if (stored.status === "pending" && next.status === "failed") {
    await endLinkedStream(ctx, stored.streamId, {
      kind: "aborted",
      reason: next.error ?? "The message failed",
    });
  }
}

async function markPendingMessageFailed(
  ctx: MutationCtx,
  message: Doc<"messages">,
  error: string,
  onSaveMessages: string | undefined,
) {
  await reportSavedMessages(
    ctx,
    onSaveMessages,
    await failPending(ctx, [message], error),
  );
}

export const deleteByOrder = mutation({
  args: {
    threadId: v.id("threads"),
    startOrder: v.number(),
    startStepOrder: v.optional(v.number()),
    endOrder: v.number(),
    endStepOrder: v.optional(v.number()),
    onSaveMessages: vOnSaveMessages,
  },
  returns: v.object({
    isDone: v.boolean(),
    lastOrder: v.optional(v.number()),
    lastStepOrder: v.optional(v.number()),
  }),
  handler: async (
    ctx,
    args,
  ): Promise<{
    isDone: boolean;
    lastOrder?: number;
    lastStepOrder?: number;
  }> => {
    const { page: messages, isDone } = await readWithin(
      deleteBudget(64),
      orderedMessagesStream(ctx, {
        threadId: args.threadId,
        sortOrder: "asc",
        startOrder: args.startOrder,
        startOrderBound: "gte",
      }).narrow({
        lowerBound: args.startStepOrder
          ? [args.startOrder, args.startStepOrder]
          : [args.startOrder],
        lowerBoundInclusive: true,
        upperBound: args.endStepOrder
          ? [args.endOrder, args.endStepOrder]
          : [args.endOrder],
        upperBoundInclusive: false,
      }),
    );
    await deleteMessages(ctx, messages);
    const { failed, prompted } = await stopGenerationsAtDeleted(ctx, messages);
    await generations.endTurnsDeleted(
      ctx,
      messages,
      prompted,
      args.onSaveMessages,
    );
    await reportSavedMessages(ctx, args.onSaveMessages, [
      ...messages.map((doc) => ({ kind: "delete" as const, doc })),
      ...failed,
    ]);
    return omitUndefined({
      isDone,
      lastOrder: messages.at(-1)?.order,
      lastStepOrder: messages.at(-1)?.stepOrder,
    });
  },
});

export const addMessages = mutation({
  args: addMessagesArgs,
  handler: async (ctx, args): Promise<Saved> =>
    args.idempotencyKey === undefined
      ? save(ctx, args)
      : saveOnce(ctx, args, args.idempotencyKey),
  returns: vSaved,
});

export { addMessagesArgs };

/**
 * The finished reply to the prompt that has the begin's replyKey, if any: its
 * newest row, read from the prompt's order only, when that row ends it.
 */
async function finishedReply(
  ctx: QueryCtx,
  args: ObjectType<typeof addMessagesArgs>,
) {
  const { reuseReply, promptMessageId, threadId } = args;
  if (!reuseReply || !promptMessageId) return null;
  const prompt = await getInScope(ctx, "messages", promptMessageId, {
    threadId,
  });
  if (!prompt) return null;
  const after = (tool: boolean, stepOrder: number) =>
    ctx.db
      .query("messages")
      .withIndex("threadId_status_tool_order_stepOrder", (q) =>
        q
          .eq("threadId", threadId)
          .eq("status", "success")
          .eq("tool", tool)
          .eq("order", prompt.order)
          .gt("stepOrder", stepOrder),
      );
  let reply: Doc<"messages"> | undefined;
  for (const tool of [false, true]) {
    // Only rows after the newest one found can be newer.
    const rows = after(tool, reply?.stepOrder ?? prompt.stepOrder);
    for await (const row of rows.order("desc")) {
      if (
        row.replyKey === reuseReply &&
        row.parentMessageId === promptMessageId
      ) {
        reply = row;
        break;
      }
    }
  }
  if (reply?.message?.role !== "assistant") return null;
  // A generation still running, or cut off, holds a pending row of the reply:
  // one that ended doesn't, whether it answered or waits on the app.
  const open = await pendingAt(ctx, { threadId, order: prompt.order });
  if (
    open.some(
      (row) =>
        row.replyKey === reuseReply && row.parentMessageId === promptMessageId,
    )
  ) {
    return null;
  }
  const waits = stepWaits([reply]);
  if (waits.kind === "answered") return reply;
  // A reply waiting on the app continues once a decision or output answers it.
  // A tool result the app saved with saveMessage has another parent, or none.
  // Another reply's or turn's call may reuse a call's id: its result answers
  // only its own call.
  const waiting = (w: StepWaits) =>
    w.kind === "answered"
      ? 0
      : w.outputs.size + (w.kind === "awaitsApproval" ? w.approvals.size : 0);
  for await (const row of after(true, reply.stepOrder)) {
    const continuesReply = row.parentMessageId === reply._id;
    const answersACall =
      writerOf(row) === "app" &&
      waiting(stepWaits([reply, row])) < waiting(waits);
    if (continuesReply || answersACall) return null;
  }
  return reply;
}

/** What saved a row: a plain generation's reply, a turn, or the app itself. */
function writerOf(row: Doc<"messages">): "reply" | "turn" | "app" {
  if (row.turnId !== undefined) return "turn";
  if (row.replyKey !== undefined) return "reply";
  return "app";
}

export type Saved = {
  messages: MessageDoc[];
  streamId?: Id<"streamingMessages">;
  /** An earlier save with this idempotencyKey saved these messages. */
  repeated?: boolean;
  resume?: unknown;
};

async function save(
  ctx: MutationCtx,
  args: ObjectType<typeof addMessagesArgs>,
): Promise<Saved> {
  const pending = args.pendingMessageId
    ? await getInScope(ctx, "messages", args.pendingMessageId, {
        threadId: args.threadId,
      })
    : null;
  if (args.generate !== undefined) return generations.send(ctx, args);
  if (pending?.turnId) return generations.writeTurnRow(ctx, pending, args);
  const reply = await finishedReply(ctx, args);
  if (reply) {
    const messages = [publicMessage(reply)];
    return {
      messages,
      resume: {
        generationId: args.generationId,
        generation: 0,
        promptMessageId: args.promptMessageId,
        order: reply.order,
        done: true,
        replay: [{ step: 0, messages }],
      },
    };
  }
  return addMessagesHandler(ctx, args, undefined, undefined, pending);
}

/**
 * Saves once per key, thread and user. Two saves with one key at the same time
 * read the same empty range of savedKeys, so Convex runs the second again, and
 * it finds the first's messages. A key holds while any message it saved is
 * left: a message saved again would land after the thread's later messages.
 */
async function saveOnce(
  ctx: MutationCtx,
  args: ObjectType<typeof addMessagesArgs>,
  key: string,
): Promise<Saved> {
  // A key is kept with the messages it saved: with none, a repeat would
  // start another reply.
  if (args.messages.length === 0) {
    throw new Error("An idempotencyKey needs messages to save");
  }
  // A repeat would return the reused reply without the resume it came with.
  if (args.reuseReply !== undefined) {
    throw new Error("An idempotencyKey cannot be sent with reuseReply");
  }
  const { threadId } = args;
  const { userId, earlier, messages } = await savedWithKey(ctx, {
    threadId,
    userId: args.userId,
    key,
    pendingMessageId: args.pendingMessageId,
  });
  if (messages.length > 0) return { messages, repeated: true };
  if (earlier) await ctx.db.delete("savedKeys", earlier._id);
  const saved = await save(ctx, args);
  if (saved.messages.length > 0) {
    await ctx.db.insert(
      "savedKeys",
      omitUndefined({
        threadId,
        userId,
        key,
        messageIds: saved.messages.map((m) => m._id as Id<"messages">),
        scope: "passed",
      }),
    );
  }
  return saved;
}

/**
 * A key's row and its messages still left. A key is scoped by the userId its
 * save passed, not by the thread's, which can change. A save passing a userId
 * also repeats one that passed none, unless that one's messages are another
 * user's. A save passing none also repeats a key 0.7.12-beta.0 kept under the
 * thread's owner, whose messages are the owner's. A key saved since then by
 * passing the owner's userId is marked, so it does not repeat. A key that
 * filled a pending message refuses to fill another.
 */
async function savedWithKey(
  ctx: QueryCtx,
  args: {
    threadId: Id<"threads">;
    userId: string | undefined;
    key: string;
    pendingMessageId: Id<"messages"> | undefined;
  },
) {
  if (args.key === "") throw new Error("An idempotencyKey cannot be empty");
  const userId = args.userId || undefined;
  const inScope = async (scope: string | undefined) => {
    const earlier = await ctx.db
      .query("savedKeys")
      .withIndex("threadId_userId_key", (q) =>
        q.eq("threadId", args.threadId).eq("userId", scope).eq("key", args.key),
      )
      .unique();
    const rows = await Promise.all(
      (earlier?.messageIds ?? []).map((id) => ctx.db.get("messages", id)),
    );
    return { earlier, rows: rows.flatMap((row) => (row ? [row] : [])) };
  };
  let found = await inScope(userId);
  // Another scope's row repeats only if its messages are all the user's.
  const repeats = (
    other: Awaited<ReturnType<typeof inScope>>,
    owns: (row: Doc<"messages">) => boolean,
  ) => other.rows.length > 0 && other.rows.every(owns);
  if (found.rows.length === 0) {
    if (userId !== undefined) {
      const unowned = await inScope(undefined);
      if (repeats(unowned, (row) => !row.userId || row.userId === userId)) {
        found = unowned;
      }
    } else {
      const owner = (await ctx.db.get("threads", args.threadId))?.userId;
      const legacy = owner ? await inScope(owner) : undefined;
      if (
        legacy &&
        !legacy.earlier?.scope &&
        repeats(legacy, (row) => row.userId === owner)
      ) {
        found = legacy;
      }
    }
  }
  const { earlier, rows } = found;
  if (
    rows.length > 0 &&
    args.pendingMessageId !== undefined &&
    !earlier!.messageIds.includes(args.pendingMessageId)
  ) {
    throw new Error("This idempotencyKey filled another pending message");
  }
  return { userId, earlier, messages: rows.map(publicMessage) };
}

/**
 * A durable save's stamps: its turn, its rows' step, and the step of the
 * pending row it adds, if the turn opened one.
 */
export type Stamp = {
  turnId?: Id<"turns">;
  step?: number;
  next?: number;
  // An orphan's fill's: the stream its rows stand in for, and the step of
  // that stream each of its messages is from.
  filledFrom?: Id<"streamingMessages">;
  fillSteps?: (number | undefined)[];
};

function incrementMessagePosition(value: number, field: "order" | "stepOrder") {
  assert(
    Number.isSafeInteger(value) && value < Number.MAX_SAFE_INTEGER,
    `${field} cannot be incremented past Number.MAX_SAFE_INTEGER`,
  );
  return value + 1;
}

export async function addMessagesHandler(
  ctx: MutationCtx,
  args: ObjectType<typeof addMessagesArgs>,
  // For a caller that already read the prompt and its order's last step.
  prompt?: { message: Doc<"messages">; lastStepOrder: number },
  // Set by the durable module, which decided the save's role already.
  stamp?: Stamp,
  // The pending message, which every caller filling one read already.
  pendingMessage: Doc<"messages"> | null = null,
): Promise<Saved> {
  const threadId = args.threadId;
  const thread = await ctx.db.get("threads", threadId);
  // A deleted thread took the prompt with it.
  if (!thread && args.abandonIfPromptMissing && args.promptMessageId) {
    return { messages: [] };
  }
  assert(thread, `Thread ${threadId} not found`);
  const userId = args.userId || thread.userId;
  const {
    embeddings,
    failPendingSteps,
    // Destructured separately to exclude from `...rest` (used in addMessages args, not message fields)
    finishStreamId,
    messages,
    promptMessageId,
    abandonIfPromptMissing,
    order: requestedOrder,
    idempotencyKey: _idempotencyKey,
    pendingMessageId,
    hideFromUserIdSearch,
    onSaveMessages,
    createStream: streamToCreate,
    generationId,
    reuseReply: _reuseReply,
    replaceReply,
    generate: _generate,
    ...rest
  } = args;
  const promptMessage =
    prompt?.message ??
    (promptMessageId &&
      (await getInScope(ctx, "messages", promptMessageId, { threadId })));
  assert(
    requestedOrder === undefined ||
      requestedOrder === "next" ||
      (Number.isSafeInteger(requestedOrder) &&
        requestedOrder >= 0 &&
        requestedOrder < Number.MAX_SAFE_INTEGER),
    "order must be a non-negative safe integer less than Number.MAX_SAFE_INTEGER",
  );
  assert(
    requestedOrder === undefined || !promptMessageId,
    "order and promptMessageId cannot both be provided",
  );
  assert(
    requestedOrder === undefined || !pendingMessageId,
    "order and pendingMessageId cannot both be provided",
  );
  assert(
    !streamToCreate ||
      (messages.at(-1)?.status === "pending" &&
        !(pendingMessageId && messages.length === 1)),
    "createStream needs a new pending message last",
  );
  const saved: SavedMessage[] = [];
  if (failPendingSteps) {
    assert(args.threadId, "threadId is required to fail pending steps");
    // The restart reads the pending rows after it, as it may delete a turn's.
    if (promptMessage && !pendingMessageId && replaceReply) {
      const { key, legacyAgentName } = replaceReply;
      saved.push(
        ...(await replaceAnswer(
          ctx,
          promptMessage,
          undefined,
          onSaveMessages,
          (row) =>
            row.replyKey === key ||
            (row.replyKey === undefined &&
              legacyAgentName !== undefined &&
              row.agentName === legacyAgentName),
        )),
      );
    }
    // Only the prompt's turn: a read of the thread's pending messages would
    // conflict with every other turn's pending save. A missing prompt has no
    // turn to fail.
    const pendingMessages = promptMessageId
      ? promptMessage
        ? await pendingAt(ctx, { threadId, order: promptMessage.order })
        : []
      : await ctx.db
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) =>
            q.eq("threadId", threadId).eq("status", "pending"),
          )
          .order("desc")
          .take(100);
    saved.push(
      ...(await restartPending(ctx, pendingMessages, pendingMessageId)),
    );
  }
  const finishing = finishStreamId
    ? await getInScope(ctx, "streamingMessages", finishStreamId, { threadId })
    : null;
  if (finishStreamId && !finishing) {
    throw new Error(`Stream not found: ${finishStreamId}`);
  }
  let order, stepOrder;
  const orders = orderAllocator(ctx, threadId);
  let fail = false;
  let error: string | undefined;
  const startsAtNextOrder = requestedOrder === "next";
  const explicitOrder =
    typeof requestedOrder === "number" ? requestedOrder : undefined;
  if (startsAtNextOrder) {
    order = await orders.next();
    stepOrder = -1;
  } else if (explicitOrder !== undefined) {
    order = explicitOrder;
    const maxMessage = await getMaxMessage(ctx, threadId, order);
    stepOrder = maxMessage?.stepOrder ?? -1;
  } else if (promptMessageId) {
    if (!promptMessage && abandonIfPromptMissing) {
      await reportSavedMessages(ctx, onSaveMessages, saved);
      return { messages: [] };
    }
    assert(promptMessage, `Parent message ${promptMessageId} not found`);
    if (promptMessage.status === "failed") {
      fail = true;
      error = promptMessage.error ?? error ?? "The prompt message failed";
    }
    order = promptMessage.order;
    // A pending row filled at its prompt is read already: only what follows it is read.
    const after =
      pendingMessage?.order === order ? pendingMessage.stepOrder : undefined;
    // Defend against there being existing messages with this parent.
    stepOrder =
      prompt?.lastStepOrder ??
      (await getMaxMessage(ctx, threadId, order, after))?.stepOrder ??
      after ??
      promptMessage.stepOrder;
  } else if (pendingMessageId) {
    // What fills a pending message stays in its turn.
    assert(pendingMessage, `Pending msg ${pendingMessageId} not found`);
    order = pendingMessage.order;
    stepOrder =
      (await getMaxMessage(ctx, threadId, order, pendingMessage.stepOrder))
        ?.stepOrder ?? pendingMessage.stepOrder;
  } else if (messages[0]?.message.role === "user") {
    // The loop starts a new turn with it.
    order = -1;
    stepOrder = -1;
  } else {
    const maxMessage = await getMaxMessage(ctx, threadId);
    order = maxMessage?.order ?? -1;
    stepOrder = maxMessage?.stepOrder ?? -1;
  }
  // Every row the save inserts answers what the row it fills answers.
  const parentMessageId = promptMessageId ?? pendingMessage?.parentMessageId;
  const toReturn: Doc<"messages">[] = [];
  const ownership: FileOwnership[] = [];
  let streamId: Id<"streamingMessages"> | undefined;
  let standIns: Awaited<ReturnType<typeof standInsAfter>> = {
    replaced: [],
    later: [],
    next: undefined,
  };
  // The last row the save inserts at the order of the row it fills.
  let lastAtReply: number | undefined;
  if (embeddings) {
    assert(
      embeddings.vectors.length === messages.length,
      "embeddings.vectors.length must match messages.length",
    );
  }
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i];
    let embeddingId: VectorTableId | undefined;
    if (
      embeddings &&
      embeddings.vectors[i] &&
      !fail &&
      message.status !== "failed"
    ) {
      embeddingId = await insertVector(
        ctx,
        embeddings.dimension,
        omitUndefined({
          vector: embeddings.vectors[i]!,
          model: embeddings.model,
          table: "messages",
          userId: hideFromUserIdSearch ? undefined : userId,
          threadId,
        }),
      );
    }
    const text = hideFromUserIdSearch
      ? undefined
      : extractText(message.message);
    const messageDoc = omitUndefined({
      ...rest,
      ...message,
      embeddingId,
      parentMessageId,
      userId,
      tool: isTool(message.message),
      text,
      ...leaveOutText(message.message, text),
      status: fail ? "failed" : (message.status ?? "success"),
      error: fail ? error : message.error,
    }) satisfies Omit<
      WithoutSystemFields<Doc<"messages">>,
      "order" | "stepOrder"
    >;
    // If there is a pending message, we replace that one with the first message
    // and subsequent ones will follow the regular order/subOrder advancement.
    if (i === 0 && pendingMessageId) {
      assert(pendingMessage, `Pending msg ${pendingMessageId} not found`);
      if (pendingMessage.status === "success") {
        throw new ConvexError(
          `Message ${pendingMessageId} can't be filled: its status is "success", not "pending"`,
        );
      }
      if (pendingMessage.status === "failed") {
        fail = true;
        error =
          pendingMessage.error ??
          `Trying to update a message that failed: ${pendingMessageId}`;
        messageDoc.status = "failed";
        messageDoc.error = error;
      } else if (messageDoc.status !== "failed") {
        const stop = await stopOf(ctx, pendingMessage);
        if (stop !== null) {
          fail = true;
          error = stop;
          messageDoc.status = "failed";
          messageDoc.error = error;
        }
      }
      ownership.push({
        previous: pendingMessage.fileIds ?? [],
        next: message.fileIds ?? [],
      });
      await writeMessage(
        ctx,
        pendingMessage,
        {
          ...messageDoc,
          order: pendingMessage.order,
          stepOrder: pendingMessage.stepOrder,
          // Only the turn's own generation fills its row as the turn's.
          turnId: stamp?.turnId,
          step: stamp?.step,
          filledFrom: stamp?.filledFrom,
          fillStep: stamp?.fillSteps?.[i],
        },
        "replace",
      );
      await endRowStream(ctx, pendingMessage, messageDoc);
      standIns = await standInsAfter(ctx, pendingMessage);
      const replaced = (await ctx.db.get("messages", pendingMessage._id))!;
      toReturn.push(replaced);
      saved.push({ kind: "update", doc: replaced });
      continue;
    }
    // A pending message opens the next step: a stand-in for that step is
    // what the step streamed, so it stays, as the save's last row.
    if (message.status === "pending" && standIns.next !== undefined) {
      toReturn.push(standIns.next);
      continue;
    }
    const standIn =
      message.status === "pending" ? undefined : standIns.replaced.shift();
    if (standIn !== undefined) {
      ownership.push({
        previous: standIn.fileIds ?? [],
        next: message.fileIds ?? [],
      });
      await writeMessage(
        ctx,
        standIn,
        {
          ...messageDoc,
          order: standIn.order,
          stepOrder: standIn.stepOrder,
          turnId: stamp?.turnId,
          step: stamp?.step,
          filledFrom: stamp?.filledFrom,
          fillStep: stamp?.fillSteps?.[i],
        },
        "replace",
      );
      const replaced = (await ctx.db.get("messages", standIn._id))!;
      toReturn.push(replaced);
      saved.push({ kind: "update", doc: replaced });
      continue;
    }
    if ((startsAtNextOrder || explicitOrder !== undefined) && i === 0) {
      stepOrder = incrementMessagePosition(stepOrder, "stepOrder");
    } else if (message.message.role === "user") {
      order = await orders.next();
      stepOrder = 0;
    } else {
      if (order < 0) {
        order = 0;
      }
      stepOrder = incrementMessagePosition(stepOrder, "stepOrder");
    }
    if (
      streamToCreate &&
      i === messages.length - 1 &&
      messageDoc.status === "pending"
    ) {
      streamId = await createStream(
        ctx,
        omitUndefined({
          ...streamToCreate,
          threadId,
          userId,
          order,
          stepOrder,
          savedSteps: 0,
          onSaveMessages,
          turnId: stamp?.turnId,
        }),
      );
    }
    // A step's save moves its stream's link to the pending message it adds.
    const linked =
      streamId ??
      (i === messages.length - 1 && messageDoc.status === "pending"
        ? pendingMessage?.streamId
        : undefined);
    if (order === pendingMessage?.order) lastAtReply = stepOrder;
    const messageId = await ctx.db.insert(
      "messages",
      omitUndefined({
        ...messageDoc,
        order,
        stepOrder,
        streamId: linked,
        ...(generationId && messageDoc.status === "pending"
          ? { generationId }
          : {}),
        // A step's pending row is the next step; what fills a step is that step.
        turnId: stamp?.turnId,
        step:
          messageDoc.status === "pending"
            ? (stamp?.next ?? stamp?.step)
            : stamp?.step,
        filledFrom: stamp?.filledFrom,
        fillStep: stamp?.fillSteps?.[i],
      }),
    );
    ownership.push({ previous: [], next: message.fileIds ?? [] });
    // TODO: delete the associated stream data for the order/stepOrder
    const inserted = (await ctx.db.get("messages", messageId))!;
    toReturn.push(inserted);
    saved.push({ kind: "insert", doc: inserted });
  }
  // Rows the save adds past its step's stand-ins come before later steps'.
  if (lastAtReply !== undefined) {
    for (const row of standIns.later) {
      lastAtReply = incrementMessagePosition(lastAtReply, "stepOrder");
      await writeMessage(ctx, row, {
        stepOrder: lastAtReply,
        filledFrom: row.filledFrom,
        fillStep: row.fillStep,
      });
      const moved = (await ctx.db.get("messages", row._id))!;
      const returned = toReturn.findIndex((m) => m._id === row._id);
      if (returned !== -1) toReturn[returned] = moved;
      saved.push({ kind: "update", doc: moved });
    }
  }
  await changeRefcounts(ctx, ownership);
  await deleteMessages(ctx, standIns.replaced);
  saved.push(
    ...standIns.replaced.map((doc) => ({ kind: "delete" as const, doc })),
  );
  // A save of the step a stream's row holds, linked or ended by a stop,
  // saves that step of the stream. A stand-in's step was counted by the fill
  // that wrote it.
  const carried =
    messages.length === 0 || pendingMessage?.filledFrom !== undefined
      ? undefined
      : (pendingMessage?.streamId ??
        pendingMessage?.fillFrom ??
        finishing?._id);
  if (carried !== undefined) {
    const stream = await ctx.db.get("streamingMessages", carried);
    if (stream?.savedSteps !== undefined) {
      await ctx.db.patch("streamingMessages", carried, {
        savedSteps: stream.savedSteps + 1,
      });
    }
  }
  await orders.save();
  // Atomically finish the stream if requested, preventing UI flickering
  // from separate mutations for message save and stream finish (issue #181).
  if (finishing) {
    const first = toReturn[0];
    assert(first, `No message saved to finish stream ${finishing._id} with`);
    // A stream carries every step of its generation, so its stepOrder can't
    // tie it to one message.
    assert(
      finishing.order === first.order,
      `Stream ${finishing._id} does not belong to message ${first._id}`,
    );
    const failed = toReturn.find((m) => m.status === "failed");
    if (failed) {
      await settleStream(ctx, finishing, {
        kind: "aborted",
        reason: failed.error ?? "The generation failed",
      });
    } else {
      await settleStream(ctx, finishing, {
        kind: "finished",
        endedAt: Date.now(),
      });
      await releaseStreamFileOwnershipByIds(ctx, [finishing._id]);
    }
    await ctx.db.patch("streamingMessages", finishing._id, {
      saved: { status: failed ? "failed" : "success" },
    });
  }
  await reportSavedMessages(ctx, onSaveMessages, saved);
  return {
    messages: toReturn.map(publicMessage),
    ...(streamId ? { streamId } : {}),
  };
}

/**
 * Why a stop ended the pending reply's stream, or null. A stop ends only the
 * stream, leaving it awaiting the reply's fill, so whatever ends the reply
 * first reads the stop here and ends it stopped.
 */
async function stopOf(ctx: QueryCtx, reply: Doc<"messages">) {
  if (reply.streamId === undefined) return null;
  const stream = await ctx.db.get("streamingMessages", reply.streamId);
  return stream?.state.kind === "awaitingFill" ? stream.state.reason : null;
}

/**
 * The rows an orphan's fill wrote after the reply, in order. They stand in for
 * what its writer streamed, so the writer's save of the reply's step
 * supersedes those of that step (`replaced`), keeps those of later steps
 * (`later`), and the first of the next step's is the row the save opens for
 * it (`next`). A fill before 0.7.12 marked no steps: a save supersedes all
 * its stand-ins.
 */
async function standInsAfter(ctx: QueryCtx, reply: Doc<"messages">) {
  const { filledFrom, fillStep } = reply;
  if (filledFrom === undefined) {
    return { replaced: [], later: [], next: undefined };
  }
  const rows = (await rowsAt(ctx, reply, "failed"))
    .filter(
      (row) => row.filledFrom === filledFrom && row.stepOrder > reply.stepOrder,
    )
    .sort((a, b) => a.stepOrder - b.stepOrder);
  if (fillStep === undefined) {
    return { replaced: rows, later: [], next: undefined };
  }
  const later = rows.filter((row) => (row.fillStep ?? -1) > fillStep);
  return {
    replaced: rows.filter((row) => row.fillStep === fillStep),
    later,
    next: later.find((row) => row.fillStep === fillStep + 1),
  };
}

/** The pending messages at an order: few, as each generation has one. */
export function pendingAt(
  ctx: QueryCtx,
  at: { threadId: Id<"threads">; order: number },
) {
  return rowsAt(ctx, at, "pending");
}

export async function rowsAt(
  ctx: QueryCtx,
  at: { threadId: Id<"threads">; order: number },
  status: Doc<"messages">["status"],
) {
  const rows = await Promise.all(
    [false, true].map((tool) =>
      ctx.db
        .query("messages")
        .withIndex("threadId_status_tool_order_stepOrder", (q) =>
          q
            .eq("threadId", at.threadId)
            .eq("status", status)
            .eq("tool", tool)
            .eq("order", at.order),
        )
        .collect(),
    ),
  );
  return rows.flat();
}

/**
 * Hands out orders above every message in the thread. The thread's counter
 * holds the last order handed out, but explicit orders, copied messages and
 * older versions of this component write orders without it, so each (status,
 * tool) range of the index is also read above the counter. Those ranges are
 * empty on the common path, so a new turn reads none of the rows that turns
 * already under way are saving, and doesn't conflict with their saves.
 */
function orderAllocator(ctx: MutationCtx, threadId: Id<"threads">) {
  let counter: { doc: Doc<"threadOrders"> | null; last: number } | undefined;
  return {
    async next() {
      if (!counter) {
        const doc = await getThreadOrder(ctx, threadId);
        const last = doc?.order ?? -1;
        const above = await Promise.all(
          [true, false].flatMap((tool) =>
            messageStatuses.map((status) =>
              ctx.db
                .query("messages")
                .withIndex("threadId_status_tool_order_stepOrder", (q) =>
                  q
                    .eq("threadId", threadId)
                    .eq("status", status)
                    .eq("tool", tool)
                    .gt("order", last),
                )
                .order("desc")
                .first(),
            ),
          ),
        );
        counter = {
          doc,
          last: Math.max(last, ...above.map((m) => m?.order ?? -1)),
        };
      }
      counter.last = incrementMessagePosition(counter.last, "order");
      return counter.last;
    },
    async save() {
      if (!counter) return;
      if (counter.doc) {
        await ctx.db.patch("threadOrders", counter.doc._id, {
          order: counter.last,
        });
      } else {
        await ctx.db.insert("threadOrders", { threadId, order: counter.last });
      }
    },
  };
}

function getThreadOrder(ctx: QueryCtx, threadId: Id<"threads">) {
  return ctx.db
    .query("threadOrders")
    .withIndex("threadId", (q) => q.eq("threadId", threadId))
    .unique();
}

export async function deleteThreadOrder(
  ctx: MutationCtx,
  threadId: Id<"threads">,
) {
  const counter = await getThreadOrder(ctx, threadId);
  if (counter) {
    await ctx.db.delete("threadOrders", counter._id);
  }
}

// exported for tests
export async function getMaxMessage(
  ctx: QueryCtx,
  threadId: Id<"threads">,
  order?: number,
  afterStepOrder?: number,
) {
  return orderedMessagesStream(
    ctx,
    omitUndefined({
      threadId,
      sortOrder: "desc",
      startOrder: order,
      startOrderBound: "eq",
      afterStepOrder,
    }),
  ).first();
}

export function orderedMessagesStream(
  ctx: QueryCtx,
  args: {
    threadId: Id<"threads">;
    sortOrder: "asc" | "desc";
    startOrder?: number;
    startOrderBound?: "gte" | "eq";
    /** With an `eq` bound, only the messages after this step. */
    afterStepOrder?: number;
  },
) {
  return mergedStream(
    [true, false].flatMap((tool) =>
      messageStatuses.map((status) =>
        stream(ctx.db, schema)
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) => {
            const qq = q
              .eq("threadId", args.threadId)
              .eq("status", status)
              .eq("tool", tool);
            if (args.startOrder !== undefined) {
              if (args.startOrderBound === "gte") {
                return qq.gte("order", args.startOrder);
              }
              const at = qq.eq("order", args.startOrder);
              return args.afterStepOrder === undefined
                ? at
                : at.gt("stepOrder", args.afterStepOrder);
            }
            return qq;
          })
          .order(args.sortOrder),
      ),
    ),
    ["order", "stepOrder"],
  );
}

const vEnding = v.union(
  v.object({ status: v.literal("success") }),
  v.object({ status: v.literal("failed"), error: v.string() }),
);

export const finalizeMessage = mutation({
  args: {
    messageId: v.id("messages"),
    result: vEnding,
    onSaveMessages: vOnSaveMessages,
  },
  returns: v.null(),
  handler: async (ctx, args): Promise<null> => {
    const { messageId, result, onSaveMessages } = args;
    const stored = await ctx.db.get("messages", messageId);
    assert(stored, `Message ${messageId} not found`);
    await finalizePending(ctx, stored, result, onSaveMessages);
    return null;
  },
});

/**
 * Runs the job of the thread's newest turn (or the prompt's) again when it
 * threw or crashed. True when the turn's job runs after it.
 */
export const retryGeneration = mutation({
  args: {
    threadId: v.id("threads"),
    promptMessageId: v.optional(v.id("messages")),
    onSaveMessages: vOnSaveMessages,
  },
  returns: v.boolean(),
  handler: (ctx, args): Promise<boolean> => generations.retry(ctx, args),
});

/**
 * Finalizes a plain generation's pending message at an order, found by the
 * generation's id: for a generation whose save committed but whose reply was
 * lost, so it doesn't know the message's id (#498).
 */
export const finalizeGeneration = mutation({
  args: {
    threadId: v.id("threads"),
    order: v.number(),
    generationId: v.string(),
    result: vEnding,
    onSaveMessages: vOnSaveMessages,
    // A turn's generation's id and failure.
    generation: v.optional(v.number()),
    failure: v.optional(vFailureKind),
  },
  returns: v.null(),
  handler: async (
    ctx,
    { generationId, generation, result, onSaveMessages, failure, ...at },
  ) => {
    const pending = (await pendingAt(ctx, at)).find(
      (m) => m.generationId === generationId,
    );
    const end = async () => {
      if (pending) await finalizePending(ctx, pending, result, onSaveMessages);
    };
    // Only a turn's generation, failing, passes its id and failure.
    if (generation === undefined) await end();
    else {
      assert(
        result.status === "failed",
        "Only a failed result ends a turn's generation here",
      );
      await generations.generationFailed(ctx, {
        handle: generationId,
        generation,
        threadId: at.threadId,
        failure: {
          kind: failure ?? "retryable",
          reason: result.error,
        },
        end,
      });
    }
    return null;
  },
});

/**
 * Ends a pending reply that its writer won't end: a retry's, one whose stream
 * timed out or is deleted, or a stopped one. Its stream is held for the fill
 * and the row failed here, with the stop's reason if a stop ended the stream.
 * The row keeps the stream as its mark: what the stream carried follows in a
 * transaction of its own, _fillEnded, which reports the reply to the hook its
 * stream started with, once. A stop's ending fills it `now` instead, unless
 * the stream is larger than this transaction has left to read.
 * A durable turn's reply is reported to the turn's hook instead: the call
 * that ended the turn, or the one that sent it.
 */
export async function endOrphanedReply(
  ctx: MutationCtx,
  reply: Doc<"messages">,
  reason: string,
  fill: "now" | "later" = "later",
) {
  const error = (await stopOf(ctx, reply)) ?? reason;
  const stream =
    reply.streamId && (await ctx.db.get("streamingMessages", reply.streamId));
  const turn = await turnOfRow(ctx, reply);
  const hook = reply.turnId
    ? ((turn?.status === "ended" ? turn.outcome.onSaveMessages : undefined) ??
      turn?.onSaveMessages)
    : stream?.onSaveMessages;
  if (!reply.streamId) {
    // A turn's generateText reply has no stream to recover.
    await markPendingMessageFailed(ctx, reply, error, hook);
    return;
  }
  if (stream) await holdForFill(ctx, stream, error);
  await failPending(ctx, [reply], error, reply.streamId);
  const ending: Parameters<typeof fillEnded>[1] = omitUndefined({
    messageId: reply._id,
    stream: reply.streamId,
    error,
    onSaveMessages: hook,
    begun: turn?.generations,
  });
  if (fill === "now" && (await fillEnded(ctx, ending, "or later"))) return;
  await ctx.scheduler.runAfter(0, internal.messages._fillEnded, ending);
}

/**
 * Writes what an orphan's stream carried into its ended reply, and reports
 * the reply once, with or without it. Only while the reply carries the
 * ending's mark for this stream: any write since cleared it, and that write
 * reported itself. The stream's deletion waits for this.
 */
export const _fillEnded = internalMutation({
  args: {
    messageId: v.id("messages"),
    stream: v.id("streamingMessages"),
    error: v.string(),
    onSaveMessages: vOnSaveMessages,
    // A turn row's: how many generations had begun when it ended. After a
    // begin since, the row is reported as it is, unfilled.
    begun: v.optional(v.number()),
  },
  returns: v.null(),
  handler: async (ctx, ending) => {
    await fillEnded(ctx, ending, "or unfilled");
    return null;
  },
});

/**
 * Fills an ended reply, reporting it, and schedules its stream's deletion.
 * When the stream can't be read, it ends the reply unfilled, or leaves it to a
 * later fill and returns false.
 */
async function fillEnded(
  ctx: MutationCtx,
  {
    messageId,
    stream,
    error,
    onSaveMessages,
    begun,
  }: {
    messageId: Id<"messages">;
    stream: Id<"streamingMessages">;
    error: string;
    onSaveMessages?: string;
    begun?: number;
  },
  otherwise: "or later" | "or unfilled",
) {
  const reply = await ctx.db.get("messages", messageId);
  const filling = reply?.fillFrom === stream;
  const turn =
    filling && begun !== undefined ? await turnOfRow(ctx, reply) : null;
  if (filling) {
    let recovered = null;
    if (turn === null || turn.generations === begun) {
      try {
        // Rows saved since at its order, like a retry's, would come between
        // it and the rest of its step: then only its own row is filled.
        const followed = await getMaxMessage(
          ctx,
          reply.threadId,
          reply.order,
          reply.stepOrder,
        );
        const transactionLimits = await recoveryLimits(ctx);
        recovered = await ctx.runMutation(
          internal.messages._recoverReply,
          {
            messageId,
            result: { status: "failed", error },
            streams: [stream],
            ...(followed ? { maxMessages: 1 } : {}),
            filledFrom: stream,
          },
          { transactionLimits },
        );
      } catch (e) {
        if (otherwise === "or later") return false;
        console.error("Failed to recover an ended reply's stream", e);
      }
    }
    // Unfilled, the write still clears the mark that holds the stream.
    if (!recovered) await writeMessage(ctx, reply, {});
    await reportSavedMessages(
      ctx,
      onSaveMessages,
      (recovered ?? [reply]).map((doc) => ({
        kind: doc._id === messageId ? "update" : "insert",
        doc,
      })),
    );
  }
  await scheduleStreamCleanup(ctx, stream);
  return true;
}

async function endLinkedStream(
  ctx: MutationCtx,
  streamId: Id<"streamingMessages"> | undefined,
  end: Parameters<typeof settleStream>[2],
) {
  const stream = streamId && (await ctx.db.get("streamingMessages", streamId));
  if (stream) await settleStream(ctx, stream, end);
}

/** Settles a pending message: recovers what its streams carried, or ends it. */
async function finalizePending(
  ctx: MutationCtx,
  stored: Doc<"messages">,
  result: Infer<typeof vEnding>,
  onSaveMessages: string | undefined,
) {
  const messageId = stored._id;
  const message = withText(stored);
  if (message.status !== "pending") {
    console.debug(
      "Trying to finalize a message that's already",
      message.status,
    );
    return;
  }
  // A reply that names its stream or generation recovers only its own.
  const streams = stored.streamId
    ? [stored.streamId]
    : stored.generationId
      ? []
      : undefined;
  // Looked up before sizing recovery, so a reply with no streams ends
  // however little of the transaction is left.
  const streamed = message.message?.content.length
    ? false
    : streams
      ? streams.length > 0
      : (
          await getStreamingMessages(
            ctx,
            message.threadId,
            message.order,
            message.stepOrder,
          )
        ).length > 0;
  let recovered = null;
  if (streamed) {
    try {
      const transactionLimits = await recoveryLimits(ctx);
      recovered = await ctx.runMutation(
        internal.messages._recoverReply,
        omitUndefined({ messageId, result, streams }),
        { transactionLimits },
      );
    } catch (error) {
      console.error("Failed to recover persisted assistant streams", error);
      await markPendingMessageFailed(
        ctx,
        message,
        result.status === "failed" ? result.error : STREAM_RECOVERY_FAILURE,
        onSaveMessages,
      );
      return;
    }
    if (recovered) {
      // Reported here, not by the nested save, so a report that can't be
      // scheduled fails the finalize instead of reading as failed recovery.
      await reportSavedMessages(
        ctx,
        onSaveMessages,
        recovered.map((doc) => ({
          kind: doc._id === messageId ? "update" : "insert",
          doc,
        })),
      );
    }
  }
  if (!recovered) await endReply(ctx, message, result, onSaveMessages);
  if (result.status === "success") {
    await endLinkedStream(ctx, stored.streamId, {
      kind: "finished",
      endedAt: Date.now(),
    });
  }
}

/**
 * A recovery may use half of what each of the transaction's limits has left,
 * so the app mutation that called finalizeMessage keeps the other half
 * however many replies it ends. A limit trips on the read or write that
 * crosses it, so each cap leaves room for one more document.
 */
async function recoveryLimits(ctx: MutationCtx): Promise<TransactionLimits> {
  const metrics = await ctx.meta.getTransactionMetrics();
  const limits: TransactionLimits = {};
  for (const key of RECOVERY_METRICS) {
    const crossing = key.startsWith("bytes") ? MAX_DOCUMENT_BYTES : 1;
    const limit = Math.floor(metrics[key].remaining / 2) - crossing;
    if (limit <= 0) throw new Error(`No ${key} left to recover streams`);
    limits[key] = limit;
  }
  return limits;
}
const MAX_DOCUMENT_BYTES = 1024 * 1024;
const RECOVERY_METRICS = [
  "bytesRead",
  "bytesWritten",
  "databaseQueries",
  "documentsRead",
  "documentsWritten",
] as const;

/**
 * Writes what a pending reply's streams carried into it, and the rows after
 * it, up to `maxMessages`, or throws and writes nothing. Null when its streams
 * carried nothing. An orphan's fill marks the rows with `filledFrom`.
 */
export const _recoverReply = internalMutation({
  args: {
    messageId: v.id("messages"),
    result: vEnding,
    streams: v.optional(v.array(v.id("streamingMessages"))),
    maxMessages: v.optional(v.number()),
    filledFrom: v.optional(v.id("streamingMessages")),
  },
  returns: v.union(v.null(), v.array(vMessageDoc)),
  handler: async (
    ctx,
    { messageId, result, streams, maxMessages, filledFrom },
  ) => {
    const message = await ctx.db.get("messages", messageId);
    assert(message, `Message ${messageId} not found`);
    const { messages, sources, materializationFailures, streamsToRelease } =
      await getStreamingMessagesWithMetadata(ctx, message, result, streams);
    if (materializationFailures.length > 0) {
      throw new Error(
        `Failed to materialize persisted assistant streams: ${JSON.stringify(materializationFailures)}`,
      );
    }
    if (messages.length === 0) return null;
    const written = sources.slice(0, maxMessages);
    const saved = await addMessagesHandler(
      ctx,
      omitUndefined({
        messages: messages.slice(0, maxMessages),
        threadId: message.threadId,
        agentName: message.agentName,
        failPendingSteps: false,
        pendingMessageId: messageId,
        userId: message.userId,
      }),
      undefined,
      // What the reply's own stream carried: a turn's row stays the turn's
      // step, so a retry runs the step again instead of skipping it.
      omitUndefined({
        turnId: message.turnId,
        step: message.step,
        filledFrom,
        fillSteps:
          filledFrom === undefined ? undefined : written.map((s) => s.step),
      }),
      message,
    );
    // A step with a row written is saved: what the rest of it carried goes
    // to its stand-ins' writer, whose save of the step replaces them. A step
    // past maxMessages has no row, and a later recovery still writes it.
    const lastStep = new Map<Id<"streamingMessages">, number>();
    for (const { streamId, step } of written) {
      if (step !== undefined) lastStep.set(streamId, step);
    }
    for (const [streamId, step] of lastStep) {
      const stream = (await ctx.db.get("streamingMessages", streamId))!;
      await ctx.db.patch("streamingMessages", streamId, {
        savedSteps: Math.max(stream.savedSteps ?? 0, step + 1),
      });
    }
    await releaseStreamFileOwnershipByIds(ctx, streamsToRelease);
    return saved.messages;
  },
});

/** Ends a pending reply as it is. A failed one keeps its own error. */
async function endReply(
  ctx: MutationCtx,
  message: Doc<"messages">,
  result: Infer<typeof vEnding>,
  onSaveMessages: string | undefined,
) {
  if (result.status === "failed") {
    await markPendingMessageFailed(ctx, message, result.error, onSaveMessages);
  } else {
    await writeMessage(ctx, message, { status: "success" });
    await reportSavedMessages(ctx, onSaveMessages, [
      { kind: "update", doc: { ...message, status: "success" } },
    ]);
  }
}

/**
 * Edits a row. Only a row that left pending takes a new status: a pending
 * row is its writer's until it or finalizeMessage ends it, and nothing but a
 * save's insert and a turn's begin makes a row pending.
 */
export const updateMessage = mutation({
  args: {
    messageId: v.id("messages"),
    patch: v.object({
      status: v.optional(v.union(v.literal("success"), v.literal("failed"))),
      ...partial(
        pick(schema.tables.messages.validator.fields, [
          "message",
          "fileIds",
          "error",
          "model",
          "provider",
          "providerOptions",
          "finishReason",
          "reasoning",
          "reasoningDetails",
        ]),
      ),
    }),
    onSaveMessages: vOnSaveMessages,
  },
  returns: vMessageDoc,
  handler: async (ctx, args) => {
    const message = await ctx.db.get("messages", args.messageId);
    assert(message, `Message ${args.messageId} not found`);
    if (args.patch.status !== undefined && message.status === "pending") {
      throw new ConvexError(
        `Message ${args.messageId} is pending: its generation ends it, or finalizeMessage does`,
      );
    }

    if (args.patch.fileIds) {
      await changeRefcounts(ctx, [
        { previous: message.fileIds ?? [], next: args.patch.fileIds },
      ]);
    }

    const patch: MessagePatch = { ...args.patch };

    if (args.patch.message !== undefined) {
      patch.tool = isTool(args.patch.message);
      patch.text = extractText(args.patch.message);
      Object.assign(patch, leaveOutText(args.patch.message, patch.text));
    }

    await writeMessage(ctx, message, patch);
    const updated = (await ctx.db.get("messages", args.messageId))!;
    await reportSavedMessages(ctx, args.onSaveMessages, [
      { kind: "update", doc: updated },
    ]);
    return publicMessage(updated);
  },
});

export const respondToToolCallApprovals = mutation({
  args: {
    threadId: v.id("threads"),
    agentName: v.optional(v.string()),
    decisions: v.array(
      v.object({
        approvalId: v.string(),
        approved: v.boolean(),
        reason: v.optional(v.string()),
      }),
    ),
    outputs: v.optional(
      v.array(
        v.object({
          toolCallId: v.string(),
          toolName: v.string(),
          output: v.union(
            v.object({ type: v.literal("text"), value: v.string() }),
            v.object({
              type: v.literal("json"),
              value: v.any(),
              providerOptions: v.optional(vProviderOptions),
            }),
            v.object({ type: v.literal("error-text"), value: v.string() }),
          ),
        }),
      ),
    ),
    onSaveMessages: vOnSaveMessages,
    generate: v.optional(v.string()),
  },
  returns: v.object({ messageId: v.id("messages") }),
  handler: async (ctx, args): Promise<{ messageId: Id<"messages"> }> => {
    const read: Doc<"messages">[] = [];
    const plan = await planToolCallResponses(
      recentMessages(ctx, args.threadId, read),
      { decisions: args.decisions, outputs: args.outputs ?? [] },
      args.threadId,
    );
    const request = read.find((doc) => doc._id === plan.requestMessageId)!;
    if (request.turnId || args.generate !== undefined) {
      return await generations.respond(
        ctx,
        omitUndefined({
          threadId: args.threadId,
          agentName: args.agentName,
          request,
          message: plan.message,
          onSaveMessages: args.onSaveMessages,
          generate: args.generate,
        }),
      );
    }
    // Read newest first through the request, so the first message read at
    // the request's order is that order's last step.
    const last = read.find((doc) => doc.order === request.order)!;
    const saved = await addMessagesHandler(
      ctx,
      omitUndefined({
        threadId: args.threadId,
        agentName: args.agentName,
        promptMessageId: request._id,
        failPendingSteps: false,
        messages: [{ message: plan.message }],
        onSaveMessages: args.onSaveMessages,
      }),
      { message: request, lastStepOrder: last.stepOrder },
    );
    return { messageId: saved.messages[0]._id as Id<"messages"> };
  },
});

export async function approvalClaim(
  ctx: QueryCtx,
  threadId: Id<"threads">,
  approvalId: string,
) {
  return await ctx.db
    .query("approvalClaims")
    .withIndex("threadId_approvalId", (q) =>
      q.eq("threadId", threadId).eq("approvalId", approvalId),
    )
    .unique();
}

/**
 * A mutation tool's call claimed under its request's step passes to a retry
 * that runs it as a mutation tool too: its run is recorded under that key.
 * Any other claim stays its claimant's. No tool means a mutation tool, as in
 * 0.7.12-beta.0: on a claim it wrote, and on an answer its client sends.
 */
function passesToRetry(
  claim: Doc<"approvalClaims">,
  tool: "execute" | "mutation" | undefined,
) {
  return (
    (claim.tool ?? "mutation") === "mutation" &&
    (tool ?? "mutation") === "mutation" &&
    claim.key !== undefined
  );
}

/** The row holding an approval's decision, as a tool message. */
async function decisionRow(
  ctx: QueryCtx,
  threadId: Id<"threads">,
  messageId: Id<"messages">,
  approvalId: string,
) {
  const doc = await getInScope(ctx, "messages", messageId, { threadId });
  const message = doc && withText(doc).message;
  if (
    message?.role !== "tool" ||
    !message.content.some(
      (part) =>
        part.type === "tool-approval-response" &&
        part.approvalId === approvalId,
    )
  ) {
    return null;
  }
  return { doc: doc!, content: message.content };
}

/**
 * The request a tool message answers: the row it was saved for. One saved
 * without a prompt, by hand or as a fork's copy, names none.
 */
export const getRequestMessageId = query({
  args: { threadId: v.id("threads"), messageId: v.id("messages") },
  returns: v.union(v.id("messages"), v.null()),
  handler: async (ctx, args) => {
    const doc = await getInScope(ctx, "messages", args.messageId, {
      threadId: args.threadId,
    });
    return doc?.message?.role === "tool" ? (doc.parentMessageId ?? null) : null;
  },
});

const vClaimArgs = {
  threadId: v.id("threads"),
  approvalId: v.string(),
  toolCallId: v.string(),
  messageId: v.id("messages"),
  generationId: v.string(),
  // A turn's generation's handle and generation, fenced as its mutations
  // are.
  turn: v.optional(v.string()),
  generation: v.optional(v.number()),
};
const vClaimTool = v.union(v.literal("execute"), v.literal("mutation"));
const vClaim = v.union(
  // keyed: its run is recorded under its claim's key, the request's step.
  v.object({ kind: v.literal("run"), keyed: v.boolean() }),
  v.object({ kind: v.literal("result"), part: vToolResultPart }),
  v.object({ kind: v.literal("refused") }),
);

/**
 * Claims an approved call before its tool runs. A result its decision row
 * already holds is reused, and a call another generation claimed is not run
 * again, even if that generation never saved a result. A mutation tool's call
 * claimed under its request's step passes to this generation instead: its run
 * is recorded under that key, so a run the earlier claimant committed is read,
 * not repeated. A turn's generation claims only while it is its turn's, as it
 * runs its mutations.
 */
export const claimApproval = mutation({
  args: {
    ...vClaimArgs,
    tool: vClaimTool,
  },
  returns: vClaim,
  handler: async (ctx, { tool, ...args }) => {
    const runner = await generations.runnerOf(ctx, args);
    const decision = await decisionRow(
      ctx,
      args.threadId,
      args.messageId,
      args.approvalId,
    );
    assert(decision, `No decision for approval ${args.approvalId}`);
    const claim = await approvalClaim(ctx, args.threadId, args.approvalId);
    const key = claim
      ? claim.key
      : await generations.requestStepOf(ctx, decision.doc);
    await generations.fenceAt(ctx, runner, key);
    const result = decision.content.find(
      (part) =>
        part.type === "tool-result" && part.toolCallId === args.toolCallId,
    );
    if (result?.type === "tool-result") {
      return { kind: "result" as const, part: result };
    }
    // Claimed, with no result: a mutation tool's call recorded under its
    // claim's key passes to this generation. Its earlier claimer's run is
    // refused from now on, and a run it committed is read from its record.
    if (claim) {
      if (!passesToRetry(claim, tool)) return { kind: "refused" as const };
      await ctx.db.patch("approvalClaims", claim._id, {
        generationId: args.generationId,
      });
      return { kind: "run" as const, keyed: true };
    }
    await ctx.db.insert(
      "approvalClaims",
      omitUndefined({
        threadId: args.threadId,
        approvalId: args.approvalId,
        messageId: args.messageId,
        generationId: args.generationId,
        key,
        tool,
      }),
    );
    if (tool === "execute" && runner?.openStep !== undefined) {
      await generations.hold(ctx, runner, runner.openStep);
    }
    return { kind: "run" as const, keyed: key !== undefined };
  },
});

/**
 * Puts the results a generation got before its first step in the rows holding
 * their decisions. A row keeps the first result for a call, but the result of
 * the generation that claimed the call replaces a stand-in another wrote. A
 * call whose claim passes to a retry takes only its claimant's result, so an
 * earlier claimant's refused run never stands in for the recorded one.
 */
export const answerApprovals = mutation({
  args: {
    threadId: v.id("threads"),
    generationId: v.string(),
    // A turn's generation's handle and generation, fenced as its mutations
    // are.
    turn: v.optional(v.string()),
    generation: v.optional(v.number()),
    results: v.array(
      v.object({
        approvalId: v.string(),
        messageId: v.id("messages"),
        part: vToolResultPart,
        fileIds: v.optional(v.array(v.id("files"))),
        // The kind of tool the generation claimed the call as.
        tool: v.optional(vClaimTool),
      }),
    ),
    onSaveMessages: vOnSaveMessages,
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    const runner = await generations.runnerOf(ctx, args);
    const rows = new Map<
      Id<"messages">,
      {
        doc: Doc<"messages">;
        content: Infer<typeof vToolContent>;
        fileIds: Id<"files">[];
        changed: boolean;
      }
    >();
    for (const { approvalId, messageId, part, fileIds, tool } of args.results) {
      const decision = await decisionRow(
        ctx,
        args.threadId,
        messageId,
        approvalId,
      );
      if (!decision) continue;
      const claim = await approvalClaim(ctx, args.threadId, approvalId);
      await generations.fenceAt(
        ctx,
        runner,
        claim ? claim.key : await generations.requestStepOf(ctx, decision.doc),
      );
      let row = rows.get(messageId);
      if (!row) {
        row = {
          doc: decision.doc,
          content: decision.content,
          fileIds: decision.doc.fileIds ?? [],
          changed: false,
        };
        rows.set(messageId, row);
      }
      const at = row.content.findIndex(
        (p) => p.type === "tool-result" && p.toolCallId === part.toolCallId,
      );
      const byClaimant = claim?.generationId === args.generationId;
      const passes = claim && passesToRetry(claim, tool);
      if ((at !== -1 || passes) && !byClaimant) continue;
      row.content =
        at === -1
          ? [...row.content, part]
          : row.content.map((p, i) => (i === at ? part : p));
      row.fileIds = [...new Set([...row.fileIds, ...(fileIds ?? [])])];
      row.changed = true;
    }
    const updated: SavedMessage[] = [];
    const ownership: FileOwnership[] = [];
    for (const { doc, content, fileIds, changed } of rows.values()) {
      if (!changed) continue;
      const message = { role: "tool" as const, content };
      const text = extractText(message);
      ownership.push({ previous: doc.fileIds ?? [], next: fileIds });
      const patch = {
        text,
        fileIds: fileIds.length ? fileIds : undefined,
        ...leaveOutText(message, text),
      };
      await writeMessage(ctx, doc, patch);
      updated.push({ kind: "update", doc: { ...doc, ...patch } });
    }
    await changeRefcounts(ctx, ownership);
    await reportSavedMessages(ctx, args.onSaveMessages, updated);
    return null;
  },
});

async function* recentMessages(
  ctx: QueryCtx,
  threadId: Id<"threads">,
  read: Doc<"messages">[],
) {
  for await (const doc of orderedMessagesStream(ctx, {
    threadId,
    sortOrder: "desc",
  })) {
    const message = withText(doc);
    read.push(message);
    yield message;
    if (read.length === APPROVAL_LOOKUP_MESSAGES) return;
  }
}

const cloneMessageArgs = {
  sourceThreadId: v.id("threads"),
  targetThreadId: v.id("threads"),
  // defaults to false, so searching for a message by userId will not find
  // these copies
  copyUserIdForVectorSearch: v.optional(v.boolean()),
  // defaults to false, so tool calls & responses will be copied
  excludeToolMessages: v.optional(v.boolean()),
  // defaults to copying all messages, but you could just copy success messages.
  statuses: v.optional(v.array(vMessageStatus)),
  // stop at this message id
  upToAndIncludingMessageId: v.optional(v.id("messages")),
  // defaults to 0. the messages will be inserted starting at this order.
  insertAtOrder: v.optional(v.number()),
};
const COPIED_IN_PROGRESS =
  "The reply was still in progress when its thread was copied";

export const cloneMessageBatch = internalMutation({
  args: {
    ...cloneMessageArgs,
    paginationOpts: paginationOptsValidator,
  },
  handler: async (
    ctx,
    args,
  ): Promise<{
    numRead: number;
    numCopied: number;
    continueCursor: string;
    isDone: boolean;
  }> => {
    const target = await ctx.db.get("threads", args.targetThreadId);
    assert(target, `Thread ${args.targetThreadId} not found`);
    const orderOffset = args.insertAtOrder ?? 0;
    const result = await listMessagesByThreadIdHandler(
      ctx,
      omitUndefined({
        threadId: args.sourceThreadId,
        excludeToolMessages: args.excludeToolMessages,
        order: "desc",
        paginationOpts: args.paginationOpts,
        statuses: args.statuses,
        upToAndIncludingMessageId: args.upToAndIncludingMessageId,
      }),
    );

    // A source row goes to (its order + insertAtOrder, its stepOrder), and
    // is copied only if no target row is there, so a clone run again copies
    // nothing twice.
    const orders = result.page.map((m) => orderOffset + m.order);
    const taken = new Set(
      result.page.length === 0
        ? []
        : (
            await mergedStream(
              [true, false].flatMap((tool) =>
                messageStatuses.map((status) =>
                  stream(ctx.db, schema)
                    .query("messages")
                    .withIndex("threadId_status_tool_order_stepOrder", (q) =>
                      q
                        .eq("threadId", args.targetThreadId)
                        .eq("status", status)
                        .eq("tool", tool)
                        .gte("order", Math.min(...orders))
                        .lte("order", Math.max(...orders)),
                    ),
                ),
              ),
              ["order", "stepOrder"],
            ).collect()
          ).map((e) => `${e.order}:${e.stepOrder}`),
    );

    const copying = result.page.filter(
      (m) => !taken.has(`${orderOffset + m.order}:${m.stepOrder}`),
    );
    await Promise.all(
      copying.map(async (m) => {
        let embeddingId: VectorTableId | undefined = undefined;
        // A reply still in progress is copied failed, and a failed row keeps
        // no vector.
        if (m.embeddingId && m.status !== "pending") {
          const { tableName } = getVectorIdInfo(ctx, m.embeddingId);
          const vector = await ctx.db.get(tableName, m.embeddingId);
          assert(vector, `Vector ${m.embeddingId} not found`);
          const dimension = vector.vector.length;
          validateVectorDimension(dimension);
          embeddingId = await insertVector(
            ctx,
            dimension,
            omitUndefined({
              ...pick(vector, ["model", "table", "vector"]),
              userId: args.copyUserIdForVectorSearch
                ? vector.userId
                : undefined,
              threadId: args.targetThreadId,
            }),
          );
        }
        // parentMessageId would point into the source thread, and
        // remapping needs the parent copied first, which descending batches
        // do not guarantee, so the copy carries none, nor a prompt's
        // answer: a turn at a copied prompt replaces nothing.
        const copyId = await ctx.db.insert(
          "messages",
          omitUndefined({
            ...omit(m, [
              "_id",
              "_creationTime",
              "threadId",
              "order",
              "embeddingId",
              "parentMessageId",
              "streamId",
              "generationId",
              "fillFrom",
              "filledFrom",
              "fillStep",
              "turnId",
              "step",
              "turnPrompt",
              "answer",
              "replyKey",
            ]),
            // Nothing will finish the copy of a reply still in progress.
            ...(m.status === "pending"
              ? { status: "failed" as const, error: COPIED_IN_PROGRESS }
              : {}),
            embeddingId,
            threadId: args.targetThreadId,
            order: orderOffset + m.order,
          }),
        );
        await copyApprovalClaims(ctx, m, copyId, args.targetThreadId);
      }),
    );
    await changeRefcounts(
      ctx,
      copying.map((m) => ({ previous: [], next: m.fileIds ?? [] })),
    );
    return {
      numRead: result.page.length,
      numCopied: copying.length,
      continueCursor: result.continueCursor,
      isDone: result.isDone,
    };
  },
});

/**
 * A copied decision row's claims, so a continuation in the copy does not run
 * a call the source's generation claimed.
 */
async function copyApprovalClaims(
  ctx: MutationCtx,
  source: Doc<"messages">,
  copyId: Id<"messages">,
  targetThreadId: Id<"threads">,
) {
  if (source.message?.role !== "tool") return;
  for (const part of source.message.content) {
    if (part.type !== "tool-approval-response") continue;
    const claim = await approvalClaim(ctx, source.threadId, part.approvalId);
    if (claim?.messageId !== source._id) continue;
    if (await approvalClaim(ctx, targetThreadId, part.approvalId)) continue;
    await ctx.db.insert(
      "approvalClaims",
      omitUndefined({
        ...pick(claim, ["approvalId", "generationId", "tool"]),
        threadId: targetThreadId,
        messageId: copyId,
      }),
    );
  }
}

export const cloneThread = action({
  args: {
    ...cloneMessageArgs,
    batchSize: v.optional(v.number()),
    // how many of the source's newest messages to copy
    limit: v.optional(v.number()),
  },
  // How many messages this call inserted: a source message whose place in
  // the target is taken is not copied, nor counted.
  returns: v.number(),
  handler: async (ctx, args) => {
    const { batchSize, limit, ...batchArgs } = args;
    let cursor: string | null = null;
    let readSoFar = 0;
    let copiedSoFar = 0;
    while (readSoFar < (limit ?? Infinity)) {
      const numToCopy = Math.min(
        batchSize ?? DEFAULT_RECENT_MESSAGES,
        (limit ?? Infinity) - readSoFar,
      );
      const result: {
        numRead: number;
        numCopied: number;
        continueCursor: string;
        isDone: boolean;
      } = await ctx.runMutation(internal.messages.cloneMessageBatch, {
        ...batchArgs,
        paginationOpts: {
          cursor,
          numItems: numToCopy,
        },
      });
      readSoFar += result.numRead;
      copiedSoFar += result.numCopied;
      cursor = result.continueCursor;
      if (result.isDone) {
        break;
      }
    }
    return copiedSoFar;
  },
});

// A listed message carries its text twice (its content and `text`) and its
// reasoning three times (its content, `reasoning` and `reasoningDetails`), so a
// page returns up to three times what it reads. This plus the message that
// crosses it (up to the 1 MiB document limit), tripled, stays under the 16 MiB
// return limit, which binds before the 16 MiB read limit.
const MAX_PAGE_BYTES = 4 * 1024 * 1024;

export const listMessagesByThreadIdArgs = {
  threadId: v.id("threads"),
  excludeToolMessages: v.optional(v.boolean()),
  /** What order to sort the messages in. To get the latest, use "desc". */
  order: v.union(v.literal("asc"), v.literal("desc")),
  paginationOpts: v.optional(paginationOptsValidator),
  statuses: v.optional(v.array(vMessageStatus)),
  upToAndIncludingMessageId: v.optional(v.id("messages")),
};
export const listMessagesByThreadId = query({
  args: listMessagesByThreadIdArgs,
  handler: async (ctx, args) => {
    const messages = await listMessagesByThreadIdHandler(ctx, args, {
      keepContinuedOrderTools: true,
    });
    return { ...messages, page: messages.page.map(publicMessage) };
  },
  returns: vPaginationResult(vMessageDoc),
});

async function listMessagesByThreadIdHandler(
  ctx: QueryCtx,
  args: ObjectType<typeof listMessagesByThreadIdArgs>,
  { keepContinuedOrderTools = false } = {},
) {
  const statuses = args.statuses ?? vMessageStatus.members.map((m) => m.value);
  const last =
    args.upToAndIncludingMessageId &&
    (await getInScope(ctx, "messages", args.upToAndIncludingMessageId, {
      threadId: args.threadId,
    }));
  const toolOptions = args.excludeToolMessages ? [false] : [true, false];
  const order = args.order ?? "desc";
  const streams = toolOptions.flatMap((tool) =>
    statuses.map((status) =>
      stream(ctx.db, schema)
        .query("messages")
        .withIndex("threadId_status_tool_order_stepOrder", (q) => {
          const qq = q
            .eq("threadId", args.threadId)
            .eq("status", status)
            .eq("tool", tool);
          if (last) {
            return qq.lte("order", last.order);
          }
          return qq;
        })
        .order(order),
    ),
  );
  // Excluding tool messages trims earlier orders. The order being continued
  // keeps them, or an approval loses its call and decision (#409). Cloning
  // reuses this handler and wants strict exclusion.
  if (args.excludeToolMessages && last && keepContinuedOrderTools) {
    streams.push(
      ...statuses.map((status) =>
        stream(ctx.db, schema)
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) =>
            q
              .eq("threadId", args.threadId)
              .eq("status", status)
              .eq("tool", true)
              .eq("order", last.order),
          )
          .order(order),
      ),
    );
  }
  const paginationOpts = args.paginationOpts ?? {
    numItems: DEFAULT_RECENT_MESSAGES,
    cursor: null,
  };
  const messages = await mergedStream(streams, ["order", "stepOrder"]).paginate(
    {
      ...paginationOpts,
      maximumBytesRead: Math.min(
        paginationOpts.maximumBytesRead ?? Infinity,
        MAX_PAGE_BYTES,
      ),
    },
  );
  // A paginated hook replaces a SplitRequired page with (cursor, splitCursor]
  // and (splitCursor, continueCursor], so a page bound by endCursor keeps it
  // as its end, or the messages it didn't reach would never show.
  if (messages.pageStatus === "SplitRequired" && paginationOpts.endCursor) {
    messages.continueCursor = paginationOpts.endCursor;
  }
  return messages;
}

/**
 * Scopes a read to the thread a call names or the user it searches. A call
 * naming neither, like an older client's, reads any message.
 */
function getMessage(
  ctx: QueryCtx,
  messageId: Id<"messages">,
  threadId: Id<"threads"> | undefined,
  userId?: string,
) {
  const scope =
    threadId !== undefined
      ? { threadId, ...(userId !== undefined && { userId }) }
      : userId !== undefined
        ? { userId }
        : undefined;
  return scope
    ? getInScope(ctx, "messages", messageId, scope)
    : ctx.db.get("messages", messageId);
}

export const getMessagesByIds = query({
  args: {
    messageIds: v.array(v.id("messages")),
    threadId: v.optional(v.id("threads")),
    userId: v.optional(v.string()),
  },
  handler: async (ctx, args) => {
    return (
      await Promise.all(
        args.messageIds.map((id) =>
          getMessage(ctx, id, args.threadId, args.userId),
        ),
      )
    ).map((m) => (m ? publicMessage(m) : null));
  },
  returns: v.array(v.union(v.null(), vMessageDoc)),
});

/** What a save with this idempotencyKey saved, or null if it would save. */
export const getSavedMessages = query({
  args: {
    threadId: v.id("threads"),
    userId: v.optional(v.string()),
    idempotencyKey: v.string(),
    // The pending message the save fills: a key that filled another throws.
    pendingMessageId: v.optional(v.id("messages")),
  },
  handler: async (ctx, args) => {
    const { messages } = await savedWithKey(ctx, {
      threadId: args.threadId,
      userId: args.userId,
      key: args.idempotencyKey,
      pendingMessageId: args.pendingMessageId,
    });
    return messages.length > 0 ? messages : null;
  },
  returns: v.union(v.null(), v.array(vMessageDoc)),
});

/**
 * Whether a message can come back from search: the same rows the recent
 * window reads. Surrounding ranges read them through the
 * threadId_status_tool_order_stepOrder index instead.
 */
function searchable(message: Doc<"messages">) {
  return message.status === "success" && !message.tool;
}

/**
 * Whether a hit comes before the message being searched for. Orders of
 * different threads are independent, so another thread's hits all count.
 */
function precedes(
  message: Doc<"messages">,
  target: Doc<"messages"> | null | undefined,
) {
  if (!target || message.threadId !== target.threadId) return true;
  return (
    message.order < target.order ||
    (message.order === target.order && message.stepOrder < target.stepOrder)
  );
}

export const searchMessages = action({
  args: {
    threadId: v.optional(v.id("threads")),
    searchAllMessagesForUserId: v.optional(v.string()),
    targetMessageId: v.optional(v.id("messages")),
    embedding: v.optional(v.array(v.number())),
    embeddingModel: v.optional(v.string()),
    text: v.optional(v.string()),
    textSearch: v.optional(v.boolean()),
    vectorSearch: v.optional(v.boolean()),
    limit: v.number(),
    vectorScoreThreshold: v.optional(v.number()),
    messageRange: v.optional(
      v.object({ before: v.number(), after: v.number() }),
    ),
  },
  returns: v.array(vMessageDoc),
  handler: async (ctx, args): Promise<MessageDoc[]> => {
    assert(
      args.searchAllMessagesForUserId || args.threadId,
      "Specify userId or threadId",
    );
    const limit = args.limit;
    let textSearchMessages: MessageDoc[] | undefined;
    if (args.textSearch) {
      textSearchMessages = await ctx.runQuery(
        api.messages.textSearch,
        omitUndefined({
          searchAllMessagesForUserId: args.searchAllMessagesForUserId,
          threadId: args.threadId,
          targetMessageId: args.targetMessageId,
          text: args.text,
          limit,
        }),
      );
    }
    if (args.vectorSearch) {
      let embedding = args.embedding;
      let model = args.embeddingModel;
      if (!embedding) {
        if (args.targetMessageId) {
          const target = await ctx.runQuery(
            api.messages.getMessageSearchFields,
            omitUndefined({
              messageId: args.targetMessageId,
              threadId: args.threadId,
              searchAllMessagesForUserId: args.searchAllMessagesForUserId,
            }),
          );
          assert(target, "Target message embedding not found.");
          embedding = target.embedding;
          model = target.embeddingModel;
        }
      }
      assert(embedding && model, "Embedding missing");
      const dimension = embedding.length;
      validateVectorDimension(dimension);
      const vectors = (
        await searchVectors(
          ctx,
          embedding,
          omitUndefined({
            dimension,
            model,
            table: "messages",
            searchAllMessagesForUserId: args.searchAllMessagesForUserId,
            threadId: args.threadId,
            limit,
          }),
        )
      ).filter((v) => v._score > (args.vectorScoreThreshold ?? 0));
      // Reciprocal rank fusion
      const k = 10;
      const textEmbeddingIds = textSearchMessages?.map((m) => m.embeddingId);
      const vectorScores = vectors
        .map((v, i) => ({
          id: v._id,
          score:
            1 / (i + k) +
            1 / ((textEmbeddingIds?.indexOf(v._id) ?? Infinity) + k),
        }))
        .sort((a, b) => b.score - a.score);
      const embeddingIds = vectorScores.slice(0, limit).map((v) => v.id);
      const messages: MessageDoc[] = await ctx.runQuery(
        internal.messages._fetchSearchMessages,
        omitUndefined({
          searchAllMessagesForUserId: args.searchAllMessagesForUserId,
          threadId: args.threadId,
          embeddingIds,
          textSearchMessages: textSearchMessages?.filter(
            (m) => !embeddingIds.includes(m.embeddingId! as VectorTableId),
          ),
          messageRange: args.messageRange ?? DEFAULT_MESSAGE_RANGE,
          beforeMessageId: args.targetMessageId,
          limit,
        }),
      );
      return messages;
    }
    return sortedByThread(textSearchMessages ?? []);
  },
});

export const _fetchSearchMessages = internalQuery({
  args: {
    threadId: v.optional(v.id("threads")),
    embeddingIds: v.array(vVectorId),
    searchAllMessagesForUserId: v.optional(v.string()),
    textSearchMessages: v.optional(v.array(vMessageDoc)),
    messageRange: v.object({ before: v.number(), after: v.number() }),
    beforeMessageId: v.optional(v.id("messages")),
    limit: v.number(),
  },
  returns: v.array(vMessageDoc),
  handler: async (ctx, args): Promise<MessageDoc[]> => {
    const beforeMessage =
      args.beforeMessageId &&
      (await getMessage(
        ctx,
        args.beforeMessageId,
        args.threadId,
        args.searchAllMessagesForUserId,
      ));
    const { searchAllMessagesForUserId, threadId } = args;
    assert(
      searchAllMessagesForUserId || threadId,
      "Specify searchAllMessagesForUserId or threadId to search",
    );
    let messages: MessageDoc[] = (
      await Promise.all(
        args.embeddingIds.map((embeddingId) =>
          ctx.db
            .query("messages")
            .withIndex("embeddingId_threadId", (q) =>
              searchAllMessagesForUserId
                ? q.eq("embeddingId", embeddingId)
                : q.eq("embeddingId", embeddingId).eq("threadId", threadId!),
            )
            // eslint-disable-next-line @convex-dev/no-filter-in-query -- We do not expect many messages with the same embeddingId for different users / threads
            .filter((q) =>
              searchAllMessagesForUserId
                ? q.eq(q.field("userId"), searchAllMessagesForUserId)
                : q.eq(q.field("threadId"), threadId),
            )
            .first(),
        ),
      )
    )
      .filter(
        (m): m is Doc<"messages"> =>
          !!m && searchable(m) && precedes(m, beforeMessage),
      )
      .map(publicMessage);
    // Hits are ranked best first: vector hits, then the remaining text hits.
    messages.push(...(args.textSearchMessages ?? []));
    messages = messages.slice(0, args.limit);
    if (!threadId) {
      return sortedByThread(messages);
    }
    const included: Record<string, Set<number>> = {};
    for (const m of messages) {
      const searchId = m.threadId ?? m.userId!;
      if (!included[searchId]) {
        included[searchId] = new Set();
      }
      included[searchId].add(m.order!);
    }
    const ranges: Record<string, Doc<"messages">[]> = {};
    const { before, after } = args.messageRange;
    for (const m of messages) {
      const searchId = m.threadId ?? m.userId!;
      const order = m.order!;
      let earliest = order - before;
      let latest = order + after;
      for (; earliest <= latest; earliest++) {
        if (!included[searchId].has(earliest)) {
          break;
        }
      }
      for (; latest >= earliest; latest--) {
        if (!included[searchId].has(latest)) {
          break;
        }
      }
      for (let i = earliest; i <= latest; i++) {
        included[searchId].add(i);
      }
      if (earliest !== latest) {
        const surrounding = await ctx.db
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) =>
            q
              .eq("threadId", m.threadId as Id<"threads">)
              .eq("status", "success")
              .eq("tool", false)
              .gte("order", earliest)
              .lte("order", latest),
          )
          .collect();
        if (!ranges[searchId]) {
          ranges[searchId] = [];
        }
        ranges[searchId].push(...surrounding);
      }
    }
    for (const r of Object.values(ranges).flat()) {
      if (!messages.some((m) => m._id === r._id)) {
        messages.push(publicMessage(r));
      }
    }
    return sortedByThread(messages);
  },
});

// returns searchable messages in order of text search relevance.
export const textSearch = query({
  args: {
    threadId: v.optional(v.id("threads")),
    searchAllMessagesForUserId: v.optional(v.string()),
    text: v.optional(v.string()),
    targetMessageId: v.optional(v.id("messages")),
    limit: v.number(),
  },
  handler: async (ctx, args) => {
    assert(
      args.searchAllMessagesForUserId || args.threadId,
      "Specify userId or threadId",
    );
    const targetMessage =
      args.targetMessageId &&
      (await getMessage(
        ctx,
        args.targetMessageId,
        args.threadId,
        args.searchAllMessagesForUserId,
      ));
    const text = args.text || targetMessage?.text;
    if (!text) {
      console.warn("No text to search", targetMessage, args.text);
      return [];
    }
    const hits = await ctx.db
      .query("messages")
      .withSearchIndex("text_search", (q) => {
        const scoped = args.searchAllMessagesForUserId
          ? q.search("text", text).eq("userId", args.searchAllMessagesForUserId)
          : q.search("text", text).eq("threadId", args.threadId!);
        return scoped.eq("status", "success").eq("tool", false);
      })
      // eslint-disable-next-line @convex-dev/no-filter-in-query -- a search index filters by equality only, and this is the same rule as `precedes`
      .filter((q) =>
        targetMessage
          ? q.or(
              q.neq(q.field("threadId"), targetMessage.threadId),
              q.lt(q.field("order"), targetMessage.order),
              q.and(
                q.eq(q.field("order"), targetMessage.order),
                q.lt(q.field("stepOrder"), targetMessage.stepOrder),
              ),
            )
          : true,
      )
      .take(args.limit);
    return hits.map(publicMessage);
  },
  returns: v.array(vMessageDoc),
});

export const getMessageSearchFields = query({
  args: {
    messageId: v.id("messages"),
    threadId: v.optional(v.id("threads")),
    searchAllMessagesForUserId: v.optional(v.string()),
  },
  returns: v.object({
    text: v.optional(v.string()),
    embedding: v.optional(v.array(v.number())),
    embeddingModel: v.optional(v.string()),
  }),
  handler: async (
    ctx,
    args,
  ): Promise<{
    text?: string;
    embedding?: number[];
    embeddingModel?: string;
  }> => {
    const message = await getMessage(
      ctx,
      args.messageId,
      args.threadId,
      args.searchAllMessagesForUserId,
    );
    const text = message?.text;
    let embedding = undefined;
    let embeddingModel = undefined;
    if (message?.embeddingId) {
      const { tableName } = getVectorIdInfo(ctx, message.embeddingId);
      const target = await ctx.db.get(tableName, message.embeddingId);
      embedding = target?.vector;
      embeddingModel = target?.model;
    }
    return omitUndefined({
      text,
      embedding,
      embeddingModel,
    });
  },
});
