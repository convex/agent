import { defineSchema, defineTable } from "convex/server";
import { v } from "convex/values";
import {
  vThreadStatus,
  vMessage,
  vMessageStatus,
  vUsage,
  vSource,
  vLanguageModelCallWarning,
  vFinishReason,
  vProviderOptions,
  vProviderMetadata,
  vReasoningDetails,
  vStreamSaved,
} from "../validators.js";
import { typedV } from "convex-helpers/validators";
import { vStoredEncoding } from "../streaming/storedToolValue.js";
import vectorTables, { vVectorId } from "./vector/tables.js";

// The caller's question IDs and option keys are JSON text wherever they'd be
// object keys, as Convex limits keys and how many an object has.
const vStoredProbabilities = v.optional(v.string());
export const vStoredDecisionAnswer = v.union(
  v.object({
    type: v.literal("choice"),
    choice: v.string(),
    probabilities: vStoredProbabilities,
  }),
  v.object({
    type: v.literal("score"),
    score: v.number(),
    probabilities: vStoredProbabilities,
  }),
  v.object({
    type: v.literal("box"),
    box: v.object({
      top: v.number(),
      bottom: v.number(),
      left: v.number(),
      right: v.number(),
    }),
  }),
  v.object({ type: v.literal("boolean"), probability: v.number() }),
);

// A turn generation's failure: a transient one runs the job again by itself, a
// retryable one only by retryGeneration, and a final one ends the turn.
export const vFailureKind = v.union(
  v.literal("transient"),
  v.literal("retryable"),
  v.literal("final"),
);

// The attempt's job. A new attempt replaces it whole.
const vTurnJob = v.object({
  id: v.optional(v.id("_scheduled_functions")),
  // Generation ids count from 1; the one allowed to write is generation,
  // and none is while a failure cleared it.
  generation: v.optional(v.number()),
  // The attempt's worst failure, ranked transient < retryable < final. It
  // stays for the attempt: a later failure replaces it only if as bad.
  failure: v.optional(v.object({ kind: vFailureKind, reason: v.string() })),
  // A crash waits for retryGeneration: the job set retryFailures: false,
  // or this step started an `execute` tool, which a rerun runs again.
  held: v.optional(v.union(v.literal("job"), v.number())),
});

// The job a decision with generate named: the step's last decision continues
// the turn with it.
const vContinuation = v.object({
  action: v.string(),
  onSaveMessages: v.optional(v.string()),
});

const vTurnOutcome = v.object({
  kind: v.union(
    v.literal("answered"),
    v.literal("failed"),
    v.literal("replaced"),
    v.literal("exhausted"),
    v.literal("stopped"),
    v.literal("deleted"),
  ),
  reason: v.string(),
  // The ending call's hook, for a reply its writer ends later (a stop).
  onSaveMessages: v.optional(v.string()),
});

// The fields a turn has in every status.
const turnFields = {
  threadId: v.id("threads"),
  order: v.number(),
  promptMessageId: v.id("messages"),
  // What an approval continuation answers: its job's prompt.
  anchorMessageId: v.optional(v.id("messages")),
  action: v.string(),
  // The user its job runs as: the sending call's, else the thread's.
  userId: v.optional(v.string()),
  retries: v.number(),
  onSaveMessages: v.optional(v.string()),
  // The handle `${turnId}#${attempt}` names the current attempt; its job is
  // the app's generateAction, which records its own return.
  attempt: v.number(),
  generations: v.number(),
  // Step numbers only go up. A step is open from its allocation until a
  // save of it succeeds.
  nextStep: v.number(),
  openStep: v.optional(v.number()),
  // The first step of the current segment (after an approval, the next).
  firstStep: v.number(),
  // The current attempt's job. An ended turn keeps it: a save from the
  // generation that was writing when the turn ended still ends its reply.
  job: vTurnJob,
};

export const vTurn = v.union(
  // Its job is queued or running, or failed and may run again.
  v.object({ ...turnFields, status: v.literal("live") }),
  // Its step asked for approvals in the message requestMessageId.
  v.object({
    ...turnFields,
    status: v.literal("waiting"),
    requestMessageId: v.id("messages"),
    continuation: v.optional(vContinuation),
  }),
  // A turn is answered when its job returns: it ends. markEnded removes the
  // request and the continuation. They are optional here only for rows
  // 0.7.12-beta.0 ended, which kept them.
  v.object({
    ...turnFields,
    status: v.literal("ended"),
    outcome: vTurnOutcome,
    requestMessageId: v.optional(v.id("messages")),
    continuation: v.optional(vContinuation),
  }),
);

export const schema = defineSchema({
  threads: defineTable({
    userId: v.optional(v.string()), // Unset for anonymous
    title: v.optional(v.string()),
    summary: v.optional(v.string()),
    status: vThreadStatus,
    // DEPRECATED
    defaultSystemPrompt: v.optional(v.string()),
    parentThreadIds: v.optional(v.array(v.id("threads"))),
    order: /*DEPRECATED*/ v.optional(v.number()),
  })
    .index("userId", ["userId"])
    .searchIndex("title", { searchField: "title", filterFields: ["userId"] }),
  messages: defineTable({
    userId: v.optional(v.string()), // useful for searching across threads
    threadId: v.id("threads"),
    order: v.number(),
    stepOrder: v.number(),
    embeddingId: v.optional(vVectorId),
    fileIds: v.optional(v.array(v.id("files"))),
    error: v.optional(v.string()),
    status: vMessageStatus,

    // Context on how it was generated
    agentName: v.optional(v.string()),
    model: v.optional(v.string()),
    provider: v.optional(v.string()),
    providerOptions: v.optional(vProviderOptions), // Sent to model

    // The result
    message: v.optional(vMessage),
    // Convenience fields extracted from the message
    tool: v.boolean(), // either tool call (assistant) or tool result (tool)
    text: v.optional(v.string()),

    // Result metadata
    usage: v.optional(vUsage),
    providerMetadata: v.optional(vProviderMetadata), // Received from model
    sources: v.optional(v.array(vSource)),
    warnings: v.optional(v.array(vLanguageModelCallWarning)),
    finishReason: v.optional(vFinishReason),
    // Likely deprecated soon
    reasoning: v.optional(v.string()),
    reasoningDetails: v.optional(vReasoningDetails),
    // DEPRECATED
    id: v.optional(v.string()), // external id, e.g. from Vercel AI SDK
    parentMessageId: v.optional(v.id("messages")),
    stepId: v.optional(v.string()),
    files: v.optional(v.array(v.any())),

    // Set when the message's text parts are stored empty, as `text` holds
    // their text: the length of each text part's text, or of a string content.
    textLengths: v.optional(v.array(v.number())),

    // The stream this row's text comes from while it is pending.
    streamId: v.optional(v.id("streamingMessages")),
    // While pending: the plain generation writing it, so it finds its own row
    // after a save whose reply it lost.
    generationId: v.optional(v.string()),
    // Set by an orphan's ending until its fill writes what this stream
    // carried: any other write clears it, and the fill then writes nothing.
    fillFrom: v.optional(v.id("streamingMessages")),
    // Written by that fill from this stream: a stand-in that its writer's own
    // save of the step replaces, if it comes.
    filledFrom: v.optional(v.id("streamingMessages")),
    // The step of that stream it stands in for: a save of that step replaces
    // it, and a save of the step before keeps it. Unset by fills before
    // 0.7.12, whose stand-ins any save after the reply's replaces.
    fillStep: v.optional(v.number()),
    // Names a plain generation's reply among those to its promptMessageId. A
    // call with the same key gets this reply, not a new one.
    replyKey: v.optional(v.string()),
    // A durable turn's row: its turn, and its step in that turn.
    turnId: v.optional(v.id("turns")),
    step: v.optional(v.number()),
    // A turn's prompt or anchor: a delete of it reads its turns.
    turnPrompt: v.optional(v.literal(true)),
    // The prompt's answer: the turn that began at it last. A new one replaces
    // it, and the rows that turn wrote leave.
    answer: v.optional(v.id("turns")),
  })
    // Allows finding successful visible messages in order
    // Also surface pending messages separately to e.g. stream
    .index("threadId_status_tool_order_stepOrder", [
      "threadId",
      "status",
      // TODO: we might not need this to be in the index..
      "tool",
      "order",
      "stepOrder",
    ])
    // Allows text search on message content
    .searchIndex("text_search", {
      searchField: "text",
      filterFields: ["userId", "threadId", "status", "tool"],
    })
    // Allows finding messages by vector embedding id
    .index("embeddingId_threadId", ["embeddingId", "threadId"]),

  // Saves made with an idempotencyKey. Its own table, so a message saved without
  // one writes nothing more, and upgrading builds no index over messages.
  // Scoped by user too: another user's save in a shared thread is its own.
  savedKeys: defineTable({
    threadId: v.id("threads"),
    userId: v.optional(v.string()),
    key: v.string(),
    messageIds: v.array(v.id("messages")),
    // Set on keys scoped by the userId their save passed. 0.7.12-beta.0 kept
    // a key saved with none under the thread's owner, and set no scope.
    scope: v.optional(v.literal("passed")),
  }).index("threadId_userId_key", ["threadId", "userId", "key"]),

  // The last order handed out in a thread. Kept off the thread document so
  // that a new turn doesn't re-run every query reading the thread.
  threadOrders: defineTable({
    threadId: v.id("threads"),
    order: v.number(),
  }).index("threadId", ["threadId"]),

  // Status: if it's done, it's deleted, then deltas are vacuumed
  streamingMessages: defineTable({
    // extra metadata?
    userId: v.optional(v.string()),
    agentName: v.optional(v.string()),
    model: v.optional(v.string()),
    provider: v.optional(v.string()),
    providerOptions: v.optional(vProviderOptions), // Sent to model
    // The data format for the deltas. By default, we use UIMessageChunks.
    // This format dictates how the messages are materialized for capturing
    // partial messages during failure, as well as on the client side.
    format: v.optional(
      v.union(v.literal("UIMessageChunk"), v.literal("TextStreamPart")),
    ),
    // Set by a client whose step saves put each tool result in a row of its
    // own. Recovery writes a step's rows as its writer saves them, so a
    // stream without it, from an earlier client, recovers one tool row per
    // step.
    toolResultRows: v.optional(v.literal("perResult")),

    threadId: v.id("threads"),
    order: v.number(),
    // The hook of the call whose save started the stream, which hears its
    // reply when something other than its writer ends it.
    onSaveMessages: v.optional(v.string()),
    /** The turn whose reply streams here: a stop of the stream stops it. */
    turnId: v.optional(v.id("turns")),
    /** Internal ownership sidecar for files materialized in stream deltas. */
    fileRefs: v.optional(
      v.array(
        v.object({
          url: v.string(),
          fileId: v.id("files"),
        }),
      ),
    ),
    /**
     * The step order of the first message in the stream.
     * If the stream ends up with both a tool call and a tool result,
     * the stepOrder of the result will be +1 of the tool call.
     */
    stepOrder: v.number(),
    /**
     * How many of its steps, from the first, exist as rows, so recovery
     * writes only the steps after them. A step is counted once, by the first
     * write of a row for it: its writer's save into the row of its open step,
     * or a recovery that writes a row for it. A save replacing a recovery's
     * stand-in for a step adds nothing, as the recovery counted that step.
     * Other writers' rows share the stream's order, so their positions can't
     * tell which steps are saved. Unset on a stream no save links, started by
     * streams.create, or before 0.7.12: recovery skips one message per
     * stepOrder from the stream's to the reply's.
     */
    savedSteps: v.optional(v.number()),
    /**
     * Set by the save that finishes the stream, whether that save ended it or
     * something before it did, like a stop or a timeout: the messages the save
     * wrote and those its generation's earlier steps wrote hold what the stream
     * carried, and the reply it wrote has this status.
     */
    saved: v.optional(vStreamSaved),
    state: v.union(
      v.object({
        kind: v.literal("streaming"),
        lastHeartbeat: v.number(),
        timeoutFnId: v.optional(v.id("_scheduled_functions")),
      }),
      v.object({
        kind: v.literal("finished"),
        endedAt: v.number(),
        cleanupFnId: v.optional(v.id("_scheduled_functions")),
      }),
      // Ended by a stop or by its reply's ending, and kept with no deletion
      // scheduled until the reply's fill reads it and makes it "aborted",
      // scheduling one. It reads as "aborted", and streams.list shows it with
      // the live ones too.
      v.object({
        kind: v.literal("awaitingFill"),
        reason: v.string(),
      }),
      v.object({
        kind: v.literal("aborted"),
        reason: v.string(),
        cleanupFnId: v.optional(v.id("_scheduled_functions")),
      }),
    ),
  })
    // There should only be one per "order" index
    // If another exists, it's deleted and replaced
    .index("threadId_state_order_stepOrder", [
      "threadId",
      "state.kind",
      "order",
      "stepOrder",
    ]),

  streamDeltas: defineTable({
    streamId: v.id("streamingMessages"),
    // the indexes work like: 0 <first> 1 <second> 2 <third> 3 ...
    start: v.number(), // inclusive
    end: v.number(), // exclusive
    parts: v.array(v.any()),
  }).index("streamId_start_end", ["streamId", "start", "end"]),

  // A turn is live while its job runs or is queued, waiting while its step's
  // approval requests are undecided, and ended otherwise. A waiting turn has
  // its request and an ended turn has its outcome: see vTurn.
  turns: defineTable(vTurn)
    // The thread's newest turn, by creation, whatever its status.
    // eslint-disable-next-line @convex-dev/no-duplicate-indexes
    .index("threadId", ["threadId"])
    .index("threadId_status_order", ["threadId", "status", "order"])
    .index("promptMessageId_status", ["promptMessageId", "status"])
    .index("anchorMessageId_status", ["anchorMessageId", "status"]),

  // A turn's records last as long as the turn: no ending reads them, and its
  // thread's deletion takes them a page at a time.
  records: defineTable({
    key: v.string(),
    turnId: v.id("turns"),
    step: v.number(),
    output: v.any(),
    // Set when the output is kept in file storage, and `output` is null.
    storedOutput: v.optional(
      v.object({ storageId: v.id("_storage"), encoding: vStoredEncoding }),
    ),
    // The step's model content as far as the client had read it.
    content: v.optional(v.any()),
    // Its parts: a step's content only grows, so the step's record with the
    // most holds all its calls read.
    contentParts: v.number(),
    // The files its content keeps in file storage, which it owns.
    fileIds: v.optional(v.array(v.id("files"))),
  })
    .index("key", ["key"])
    .index("turnId_step_contentParts", ["turnId", "step", "contentParts"]),

  files: defineTable({
    storageId: v.string(),
    mediaType: v.optional(v.string()),
    /** @deprecated Use `mediaType` instead. */
    mimeType: v.optional(v.string()),
    filename: v.optional(v.string()),
    hash: v.string(),
    refcount: v.number(),
    lastTouchedAt: v.number(),
  })
    .index("hash", ["hash"])
    .index("refcount_lastTouchedAt", ["refcount", "lastTouchedAt"]),

  // One experimental_decide call, and what its model saw.
  decisions: defineTable({
    threadId: v.id("threads"),
    agentName: v.optional(v.string()),
    promptMessageId: v.optional(v.id("messages")),
    order: v.optional(v.number()),
    contextMessageIds: v.array(v.id("messages")),
    // JSON text, like questions and settings. File bytes are replaced by their
    // SHA-256.
    state: v.optional(v.string()),
    // Of the context, then the caller's state, as the model saw them.
    stateHash: v.string(),
    // Of the state hash, requested model, provider and settings: what the cache
    // matches.
    cacheKey: v.string(),
    questions: v.string(),
    requestedModel: v.string(),
    model: v.string(),
    provider: v.string(),
    settings: v.optional(v.string()),
    usage: v.optional(vUsage),
    providerMetadata: v.optional(vProviderMetadata),
  })
    .index("threadId", ["threadId"])
    .index("cacheKey_threadId", ["cacheKey", "threadId"]),

  // A question's identity is its ID. definitionHash is its version, and
  // shapeHash what types its answer: the type, a choice's option keys and a
  // score's number of levels.
  decisionAnswers: defineTable({
    decisionId: v.id("decisions"),
    threadId: v.id("threads"),
    questionId: v.string(),
    definitionHash: v.string(),
    shapeHash: v.string(),
    answer: vStoredDecisionAnswer,
    correction: v.optional(
      v.object({ answer: vStoredDecisionAnswer, by: v.optional(v.string()) }),
    ),
  })
    .index("decisionId_questionId", ["decisionId", "questionId"])
    .index("threadId_questionId_shapeHash", [
      "threadId",
      "questionId",
      "shapeHash",
    ]),
  ...vectorTables,
  // An approved call a generation started, written before its tool runs, so
  // it runs at most once per approval. Its result goes in the row holding the
  // approval's decision (messageId). Kept until its thread is deleted.
  approvalClaims: defineTable({
    threadId: v.id("threads"),
    approvalId: v.string(),
    messageId: v.id("messages"),
    // The generation that claimed it: only its result replaces another.
    generationId: v.string(),
    // A turn's request's: the step that asked for it, which records its run.
    key: v.optional(v.object({ turnId: v.id("turns"), step: v.number() })),
    // Unset on claims 0.7.12-beta.0 wrote, which pass as mutation claims.
    tool: v.optional(v.union(v.literal("execute"), v.literal("mutation"))),
  }).index("threadId_approvalId", ["threadId", "approvalId"]),
  // To authenticate playground usage
  // Delete a key to invalidate it
  // Provide a name to easily identify it / invalidate by name
  apiKeys: defineTable({ name: v.optional(v.string()) }).index("name", [
    "name",
  ]),
});

// Named so the emitted .d.ts doesn't inline the build's `v`, which can hold
// validators missing from the oldest convex in peerDependencies.
export const vv: ReturnType<typeof typedV<typeof schema>> = typedV(schema);
export { vv as v };

export default schema;
