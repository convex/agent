import { type ModelMessage } from "ai";
import type { MessageDoc } from "../../validators.js";
import { embedMessages, getPromptArray } from "./search.js";
import type {
  ActionCtx,
  AgentComponent,
  Config,
  MutationCtx,
} from "./types.js";
import { saveAgentMessages } from "./messages.js";
import type { Message } from "../../validators.js";
import { assert } from "convex-helpers";
import type { VectorDimension } from "../../component/vector/tables.js";
import type { Resume } from "./durable.js";
import { loadStoredToolOutputs } from "../mapping.js";

export async function saveInputMessages(
  ctx: MutationCtx | ActionCtx,
  component: AgentComponent,
  {
    threadId,
    userId,
    prompt,
    messages,
    ...args
  }: {
    prompt: string | (ModelMessage | Message)[] | undefined;
    messages: (ModelMessage | Message)[] | undefined;
    promptMessageId: string | undefined;
    userId: string | undefined;
    threadId: string;
    agentName?: string;
    onSaveMessagesHandle?: string;
    storageOptions?: {
      saveMessages?: "all" | "promptAndOutput";
    };
    /** Starts the generation's stream with its pending message. */
    createStream?: Parameters<typeof saveAgentMessages>[2]["createStream"];
    generationId?: string;
    /** The call's replyKey, kept on the reply's pending row. */
    replyKey?: string;
    /** The call's replyKey, if it takes a finished reply over a new one. */
    reuseReply?: string;
    /** The reply a call with `regenerate: true` deletes. */
    replaceReply?: { key: string; legacyAgentName?: string };
    turn?: string;
  } & Pick<
    Config,
    "usageHandler" | "textEmbeddingModel" | "embeddingModel" | "callSettings"
  >,
): Promise<{
  promptMessageId: string | undefined;
  pendingMessage: MessageDoc | undefined;
  savedMessages: MessageDoc[];
  streamId: string | undefined;
  resume?: Resume;
}> {
  const shouldSave = args.storageOptions?.saveMessages ?? "promptAndOutput";
  // If only a promptMessageId is provided, this will be empty.
  const promptArray = getPromptArray(prompt);

  const toSave: (ModelMessage | Message)[] = [];
  if (args.promptMessageId) {
    // We don't save any inputs if a promptMessageId is provided.
    // It's unclear where they'd want to save the new messages.
  } else if (shouldSave === "all") {
    if (messages) toSave.push(...messages);
    toSave.push(...promptArray);
  } else {
    if (promptArray.length) {
      // We treat the whole promptArray as the prompt message to save.
      toSave.push(...promptArray);
    } else if (messages) {
      // Otherwise, treat the last message as the prompt message to save.
      toSave.push(...messages.slice(-1));
    }
  }
  let embeddings:
    | {
        vectors: (number[] | null)[];
        dimension: VectorDimension;
        model: string;
      }
    | undefined;
  if ((args.embeddingModel ?? args.textEmbeddingModel) && toSave.length) {
    assert(
      "runAction" in ctx && "storage" in ctx,
      "You must be in an action context to generate embeddings",
    );
    embeddings = await embedMessages(
      ctx,
      { ...args, userId: userId ?? undefined, threadId },
      toSave,
    );
    if (embeddings) {
      // for the pending message
      embeddings.vectors.push(null);
    }
  }
  if (args.turn !== undefined && toSave.length > 0) {
    throw new Error("A turn's generation saves no new messages");
  }
  // A turn's generation begins with its handle, and gets the turn's prompt
  // and saved steps back. A plain generation saves its input messages.
  const saved =
    args.turn !== undefined
      ? await ctx.runMutation(component.generations.begin, {
          turn: args.turn,
          threadId,
          userId,
          promptMessageId: args.promptMessageId,
          failPendingSteps: true,
          onSaveMessages: args.onSaveMessagesHandle,
          createStream: args.createStream,
        })
      : await saveAgentMessages(ctx, component, {
          threadId,
          userId,
          messages: [...toSave, { role: "assistant", content: [] }],
          metadata: [
            ...Array.from({ length: toSave.length }, () => ({})),
            { status: "pending" },
          ],
          failPendingSteps: !!args.promptMessageId,
          promptMessageId: args.promptMessageId,
          embeddings,
          onSaveMessages: args.onSaveMessagesHandle,
          createStream: args.createStream,
          generationId: args.generationId,
          replyKey: args.replyKey,
          reuseReply: args.reuseReply,
          replaceReply: args.replaceReply,
        });
  const resume = saved.resume as Resume | undefined;
  // The saved steps a retry reads, and the finished reply a repeated call
  // returns, come back here as rows. A tool result kept in file storage gets
  // its value back before `startGeneration` in start.ts uses them.
  if (resume && "runAction" in ctx) {
    resume.replay = await Promise.all(
      resume.replay.map(async ({ step, messages }) => ({
        step,
        messages: await loadStoredToolOutputs(messages),
      })),
    );
  }
  // A plain generation with a finished reply saves nothing: that reply came
  // back in saved.messages, and replays.
  if (resume?.done) {
    return {
      streamId: undefined,
      promptMessageId: resume.promptMessageId,
      pendingMessage: undefined,
      savedMessages: saved.messages,
      resume,
    };
  }
  return {
    streamId: saved.streamId,
    promptMessageId: toSave.length
      ? saved.messages.at(-2)!._id
      : (resume?.promptMessageId ?? args.promptMessageId),
    pendingMessage: saved.messages.at(-1),
    savedMessages: saved.messages.slice(0, -1),
    resume,
  };
}
