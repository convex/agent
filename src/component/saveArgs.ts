import { pick } from "convex-helpers";
import {
  vMessageDoc,
  vMessageEmbeddingsWithDimension,
  vMessageWithMetadataInternal,
} from "../validators.js";
import { schema, v } from "./schema.js";

// The args of a save, in their own file: messages.ts and generations.ts import
// each other, and both build mutations from these args as they load.

export const vOnSaveMessages = v.optional(v.string());

export const addMessagesArgs = {
  userId: v.optional(v.string()),
  threadId: v.id("threads"),
  promptMessageId: v.optional(v.id("messages")),
  /**
   * For saves that belong to a run anchored on promptMessageId: if that
   * message is gone the run is obsolete, so abandon the save instead of
   * throwing. A caller passing an id that never existed still gets an error.
   */
  abandonIfPromptMissing: v.optional(v.boolean()),
  order: v.optional(v.union(v.number(), v.literal("next"))),
  // A save made again in the thread by the same user with the same key adds
  // nothing.
  idempotencyKey: v.optional(v.string()),
  agentName: v.optional(v.string()),
  messages: v.array(vMessageWithMetadataInternal),
  embeddings: v.optional(vMessageEmbeddingsWithDimension),
  failPendingSteps: v.optional(v.boolean()),
  // A pending message to update. If the pending message failed, abort. If it
  // already succeeded, throw.
  pendingMessageId: v.optional(v.id("messages")),
  // The generation saving: stamped on the pending message the save adds.
  generationId: v.optional(v.string()),
  // A plain generation's step: its call's replyKey, kept on the rows it saves.
  replyKey: v.optional(v.string()),
  // A plain generation's begin: if the prompt has a finished reply with this
  // replyKey, the save returns that reply and adds nothing.
  reuseReply: v.optional(v.string()),
  // The begin of a call with regenerate: true, which deletes the prompt's
  // finished reply with this key. With legacyAgentName, also one that agent
  // saved before rows had a replyKey.
  replaceReply: v.optional(
    v.object({ key: v.string(), legacyAgentName: v.optional(v.string()) }),
  ),
  // Starts a turn at the saved prompt: the action to schedule.
  generate: v.optional(v.string()),
  // if set to true, these messages will not show up in text or vector search
  // results for the userId
  hideFromUserIdSearch: v.optional(v.boolean()),
  // If provided, finish this stream atomically with the message save.
  // This prevents UI flickering from separate mutations (issue #181).
  // Failed messages abort it instead.
  finishStreamId: v.optional(v.id("streamingMessages")),
  onSaveMessages: vOnSaveMessages,
  // Starts a stream with the last message, which must be pending.
  createStream: v.optional(
    v.object(
      pick(schema.tables.streamingMessages.validator.fields, [
        "agentName",
        "format",
        "model",
        "provider",
        "providerOptions",
        "toolResultRows",
      ]),
    ),
  ),
};

/** What a save returns. */
export const vSaved = v.object({
  messages: v.array(vMessageDoc),
  streamId: v.optional(v.id("streamingMessages")),
  repeated: v.optional(v.boolean()),
  // Internal and unstable: what a durable job's generation was handed.
  resume: v.optional(v.any()),
});
