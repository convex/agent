import {
  embedMany as embedMany_,
  type EmbeddingModel,
  type ModelMessage,
} from "ai";
import { assert } from "convex-helpers";
import type { MessageDoc } from "../../validators.js";
import {
  validateVectorDimension,
  type VectorDimension,
} from "../../component/vector/tables.js";
import {
  DEFAULT_MESSAGE_RANGE,
  DEFAULT_RECENT_MESSAGES,
  extractText,
  getModelName,
  getProviderName,
  isTool,
  sorted,
  sortedByThread,
} from "../../shared.js";
import type { Message } from "../../validators.js";
import type {
  AgentComponent,
  Config,
  ContextOptions,
  Options,
  QueryCtx,
  MutationCtx,
  ActionCtx,
} from "./types.js";
import { inlineMessagesFiles } from "./files.js";
import {
  savedToolDetails,
  type ToolDetails,
} from "../../streaming/toolDetails.js";
import {
  autoDenyUnresolvedApprovals,
  docsToModelMessages,
  loadStoredToolOutputs,
  toModelMessage,
} from "../mapping.js";
import {
  assertToolCallsAnswered,
  prepareApprovalContext,
} from "./prepareApprovalContext.js";

const DEFAULT_VECTOR_SCORE_THRESHOLD = 0.0;
// Bound each page that completes an order split by the recent window.
const MAX_ORDER_COMPLETION_MESSAGES = 1_000;
// 10k characters should be more than enough for most cases, and stays under
// the 8k token limit for some models.
const MAX_EMBEDDING_TEXT_LENGTH = 10_000;

/**
 * Omit the oldest order when a descending pagination window split it.
 * Expects the messages to be sorted in ascending order.
 */
export function trimIncompleteOldestOrder(docs: MessageDoc[]) {
  const oldest = docs[0];
  if (!oldest || oldest.stepOrder === 0) {
    return docs;
  }
  return docs.filter((doc) => doc.order !== oldest.order);
}

export type GetEmbedding = (text: string) => Promise<
  | {
      embedding: number[];
      /** @deprecated Use embeddingModel instead. */
      textEmbeddingModel: string | EmbeddingModel;
      embeddingModel?: string | EmbeddingModel;
    }
  | {
      embedding: number[];
      /** @deprecated Use embeddingModel instead. */
      textEmbeddingModel?: string | EmbeddingModel;
      embeddingModel: string | EmbeddingModel;
    }
>;

/**
 * Fetch the context messages for a thread.
 * @param ctx Either a query, mutation, or action ctx.
 *   If it is not an action context, you can't do text or
 *   vector search.
 * @param args The associated thread, user, message
 * @returns
 */
export async function fetchContextMessages(
  ctx: QueryCtx | MutationCtx | ActionCtx,
  component: AgentComponent,
  args: {
    userId: string | undefined;
    threadId: string | undefined;
    /**
     * If targetMessageId is not provided, this text will be used
     * for text and vector search
     */
    searchText?: string;
    /**
     * If provided, it will use this message for text/vector search (if enabled)
     * and will only fetch messages up to (and including) this message's "order"
     */
    targetMessageId?: string;
    /**
     * @deprecated use searchText and targetMessageId instead
     */
    messages?: (ModelMessage | Message)[];
    /**
     * @deprecated use targetMessageId instead
     */
    upToAndIncludingMessageId?: string;
    contextOptions: ContextOptions;
    getEmbedding?: GetEmbedding;
  },
): Promise<MessageDoc[]> {
  const { recentMessages, searchMessages } = await fetchRecentAndSearchMessages(
    ctx,
    component,
    args,
  );
  return [...searchMessages, ...recentMessages];
}

export async function fetchRecentAndSearchMessages(
  ctx: QueryCtx | MutationCtx | ActionCtx,
  component: AgentComponent,
  args: {
    userId: string | undefined;
    threadId: string | undefined;
    /**
     * If targetMessageId is not provided, this text will be used
     * for text and vector search
     */
    searchText?: string;
    /**
     * If provided, it will use this message for text/vector search (if enabled)
     * and will only fetch messages up to (and including) this message's "order"
     */
    targetMessageId?: string;
    /**
     * @deprecated use searchText and targetMessageId instead
     */
    messages?: (ModelMessage | Message)[];
    /**
     * @deprecated use targetMessageId instead
     */
    upToAndIncludingMessageId?: string;
    contextOptions: ContextOptions;
    getEmbedding?: GetEmbedding;
  },
): Promise<{ recentMessages: MessageDoc[]; searchMessages: MessageDoc[] }> {
  assert(args.userId || args.threadId, "Specify userId or threadId");
  const opts = args.contextOptions;
  // Fetch the latest messages from the thread
  let included: Set<string> | undefined;
  let recentMessages: MessageDoc[] = [];
  let searchMessages: MessageDoc[] = [];
  const threadId = args.threadId;
  const targetMessageId =
    args.targetMessageId ?? args.upToAndIncludingMessageId;
  const numItems = opts.recentMessages ?? DEFAULT_RECENT_MESSAGES;
  // The target's order is the turn being continued, not history, so it is
  // read even when no recent messages are.
  if (threadId && (numItems > 0 || targetMessageId)) {
    const fetchRecentPage = (numItems: number, cursor: string | null) =>
      ctx.runQuery(component.messages.listMessagesByThreadId, {
        threadId,
        excludeToolMessages: opts.excludeToolMessages,
        paginationOpts: { numItems, cursor },
        upToAndIncludingMessageId: targetMessageId,
        order: "desc",
        statuses: ["success"],
      });
    const windowSize = Math.max(numItems, 1);
    let recent = await fetchRecentPage(windowSize, null);
    const page = [...recent.page];
    // The component cuts a page that reads too much short and asks for a split.
    while (recent.pageStatus === "SplitRequired" && page.length < windowSize) {
      recent = await fetchRecentPage(
        windowSize - page.length,
        recent.continueCursor,
      );
      page.push(...recent.page);
    }
    const oldest = page.at(-1);
    if (
      oldest &&
      oldest.stepOrder > 0 &&
      !recent.isDone &&
      recent.continueCursor
    ) {
      // The order being continued holds the prompt, so it is read whole. An
      // older order gets one page, and is trimmed below if still split.
      const continued =
        !!targetMessageId &&
        page[0].order === oldest.order &&
        (
          page.find((m) => m._id === targetMessageId) ??
          (
            await ctx.runQuery(component.messages.getMessagesByIds, {
              messageIds: [targetMessageId],
              threadId,
            })
          )[0]
        )?.order === oldest.order;
      let next = recent;
      do {
        next = await fetchRecentPage(
          Math.min(page.at(-1)!.stepOrder, MAX_ORDER_COMPLETION_MESSAGES),
          next.continueCursor,
        );
        page.push(...next.page.filter((m) => m.order === oldest.order));
      } while (
        continued &&
        !next.isDone &&
        next.page.at(-1)?.order === oldest.order &&
        page.at(-1)!.stepOrder > 0
      );
    }
    let retained = trimIncompleteOldestOrder(sorted(page));
    if (numItems === 0 && !retained.some((m) => m._id === targetMessageId)) {
      retained = [];
    }
    included = new Set(retained.map((m) => m._id));
    recentMessages = filterOutOrphanedToolMessages(retained);
  } else if (targetMessageId && args.userId) {
    // Without a thread the target is read alone, in the user's scope.
    const [target] = await ctx.runQuery(component.messages.getMessagesByIds, {
      messageIds: [targetMessageId],
      userId: args.userId,
    });
    if (target?.status === "success") {
      included = new Set([target._id]);
      recentMessages = [target];
    }
  }
  if (
    (opts.searchOptions?.textSearch || opts.searchOptions?.vectorSearch) &&
    opts.searchOptions?.limit
  ) {
    if (!("runAction" in ctx)) {
      throw new Error("searchUserMessages only works in an action");
    }
    const searchAllMessagesForUserId = opts?.searchOtherThreads
      ? (args.userId ??
        (args.threadId &&
          (
            await ctx.runQuery(component.threads.getThread, {
              threadId: args.threadId,
            })
          )?.userId))
      : undefined;
    let text = args.searchText;
    let embedding: number[] | undefined;
    let embeddingModel: string | undefined;
    // The component reads the target's stored embedding when given none.
    let targetHasEmbedding = false;
    if (!text && targetMessageId) {
      const targetMessage = recentMessages.find(
        (m) => m._id === targetMessageId,
      );
      if (targetMessage) {
        // A tool message continuing its order, like an approval decision,
        // has no text of its own (#474).
        text =
          targetMessage.text ||
          recentMessages.find(
            (m) =>
              m.order === targetMessage.order && m.message?.role === "user",
          )?.text;
        targetHasEmbedding = targetMessage.embeddingId !== undefined;
      } else {
        const targetSearchFields = await ctx.runQuery(
          component.messages.getMessageSearchFields,
          {
            messageId: targetMessageId,
            threadId,
            // Without a thread, the target is the user's, so a foreign id
            // reads as missing even when the search itself can't run.
            searchAllMessagesForUserId: threadId
              ? searchAllMessagesForUserId
              : args.userId,
          },
        );
        text = targetSearchFields.text;
        embedding = targetSearchFields.embedding;
        embeddingModel = targetSearchFields.embeddingModel;
      }
    } else if (!text && args.messages?.length) {
      text = extractText(args.messages.at(-1)!);
    }
    const hasText = text !== undefined && text.length > 0;
    if (
      opts.searchOptions?.vectorSearch &&
      embedding === undefined &&
      hasText &&
      args.getEmbedding
    ) {
      const embeddingFields = await args.getEmbedding(text!);
      embedding = embeddingFields.embedding;
      const effectiveModel =
        embeddingFields.embeddingModel ?? embeddingFields.textEmbeddingModel;
      embeddingModel = effectiveModel
        ? getModelName(effectiveModel)
        : undefined;
      // TODO: if the text matches the target message, save the embedding
      // for the target message and return the embeddingId on the message.
    }
    // Each search runs with what there is to search with, so a message with
    // no text, like an image alone, is still found by its stored embedding.
    const textSearch = opts.searchOptions?.textSearch === true && hasText;
    const vectorSearch =
      opts.searchOptions?.vectorSearch === true &&
      (embedding !== undefined || targetHasEmbedding || hasText);
    if (textSearch || vectorSearch) {
      const searchResults = await ctx.runAction(
        component.messages.searchMessages,
        {
          searchAllMessagesForUserId,
          threadId: args.threadId,
          targetMessageId,
          limit: opts.searchOptions?.limit ?? 10,
          messageRange: {
            ...DEFAULT_MESSAGE_RANGE,
            ...opts.searchOptions?.messageRange,
          },
          text,
          textSearch,
          vectorSearch,
          vectorScoreThreshold:
            opts.searchOptions?.vectorScoreThreshold ??
            DEFAULT_VECTOR_SCORE_THRESHOLD,
          embedding,
          embeddingModel,
        },
      );
      // TODO: track what messages we used for context
      searchMessages = filterOutOrphanedToolMessages(
        sortedByThread(searchResults.filter((m) => !included?.has(m._id))),
      );
    }
  }
  // Ensure we don't include tool messages without a corresponding tool call
  // Only an action can read file storage: a query or mutation returns a
  // stored tool result as saved, with its empty value and the reference.
  if (!("runAction" in ctx)) return { recentMessages, searchMessages };
  return {
    recentMessages: await loadStoredToolOutputs(ctx, component, recentMessages),
    searchMessages: await loadStoredToolOutputs(ctx, component, searchMessages),
  };
}

/**
 * Filter out tool messages that don't have both a tool call and response.
 * For the approval workflow, tool calls with approval responses (but no tool-results yet)
 * should also be kept.
 * @param docs The messages to filter.
 * @returns The filtered messages.
 */
export function filterOutOrphanedToolMessages(docs: MessageDoc[]) {
  const toolCallIds = new Set<string>();
  const toolResultIds = new Set<string>();
  // Track approval workflow: toolCallId → approvalId
  const approvalRequestsByToolCallId = new Map<string, string>();
  // Track which approvalIds have responses
  const approvalResponseIds = new Set<string>();

  const result: MessageDoc[] = [];
  for (const doc of docs) {
    if (doc.message && Array.isArray(doc.message.content)) {
      for (const content of doc.message.content) {
        if (content.type === "tool-call") {
          toolCallIds.add(content.toolCallId);
        } else if (content.type === "tool-result") {
          toolResultIds.add(content.toolCallId);
        } else if (content.type === "tool-approval-request") {
          const approvalRequest = content as {
            type: "tool-approval-request";
            toolCallId: string;
            approvalId: string;
          };
          approvalRequestsByToolCallId.set(
            approvalRequest.toolCallId,
            approvalRequest.approvalId,
          );
        } else if (content.type === "tool-approval-response") {
          const approvalResponse = content as {
            type: "tool-approval-response";
            approvalId: string;
          };
          approvalResponseIds.add(approvalResponse.approvalId);
        }
      }
    }
  }

  // Helper: check if tool call has a corresponding approval response
  const hasApprovalResponse = (toolCallId: string) => {
    const approvalId = approvalRequestsByToolCallId.get(toolCallId);
    return approvalId !== undefined && approvalResponseIds.has(approvalId);
  };

  // Helper: check if tool call has a pending approval request
  // (auto-deny handles these downstream, so they must survive the filter)
  const hasApprovalRequest = (toolCallId: string) => {
    return approvalRequestsByToolCallId.has(toolCallId);
  };

  for (const doc of docs) {
    if (
      doc.message?.role === "assistant" &&
      Array.isArray(doc.message.content)
    ) {
      const content = doc.message.content.filter(
        (p) =>
          p.type !== "tool-call" ||
          toolResultIds.has(p.toolCallId) ||
          hasApprovalResponse(p.toolCallId) ||
          hasApprovalRequest(p.toolCallId),
      );
      if (content.length) {
        result.push({
          ...doc,
          message: {
            ...doc.message,
            content,
          },
        });
      }
    } else if (doc.message?.role === "tool") {
      const content = doc.message.content.filter((c) => {
        // tool-result parts have toolCallId
        if (c.type === "tool-result") {
          return toolCallIds.has(c.toolCallId);
        }
        // tool-approval-response parts don't have toolCallId, so include them
        return true;
      });
      if (content.length) {
        result.push({
          ...doc,
          message: {
            ...doc.message,
            content,
          },
        });
      }
    } else {
      result.push(doc);
    }
  }
  return result;
}

/**
 * Embed a list of messages, including calling any usage handler.
 * This will not save the embeddings to the database.
 */
export async function embedMessages(
  ctx: ActionCtx,
  {
    userId,
    threadId,
    ...options
  }: {
    userId: string | undefined;
    threadId: string | undefined;
    agentName?: string;
  } & Pick<
    Config,
    "usageHandler" | "textEmbeddingModel" | "embeddingModel" | "callSettings"
  >,
  messages: (ModelMessage | Message)[],
): Promise<
  | {
      vectors: (number[] | null)[];
      dimension: VectorDimension;
      model: string;
    }
  | undefined
> {
  const textEmbeddingModel =
    options.embeddingModel ?? options.textEmbeddingModel;
  if (!textEmbeddingModel) {
    return undefined;
  }
  let embeddings:
    | {
        vectors: (number[] | null)[];
        dimension: VectorDimension;
        model: string;
      }
    | undefined;
  const messageTexts = messages.map((m) => !isTool(m) && extractText(m));
  // Find the indexes of the messages that have text.
  const textIndexes = messageTexts
    .map((t, i) => (t ? i : undefined))
    .filter((i) => i !== undefined);
  if (textIndexes.length === 0) {
    return undefined;
  }
  const values = messageTexts
    .map((t) => t && t.trim().slice(0, MAX_EMBEDDING_TEXT_LENGTH))
    .filter((t): t is string => !!t);
  // Then embed those messages.
  const textEmbeddings = await embedMany(ctx, {
    ...options,
    userId,
    threadId,
    values,
  });
  // Then assemble the embeddings into a single array with nulls for the messages without text.
  const embeddingsOrNull = Array(messages.length).fill(null);
  textIndexes.forEach((i, j) => {
    embeddingsOrNull[i] = textEmbeddings.embeddings[j];
  });
  if (textEmbeddings.embeddings.length > 0) {
    const dimension = textEmbeddings.embeddings[0].length;
    validateVectorDimension(dimension);
    const model = getModelName(textEmbeddingModel);
    embeddings = { vectors: embeddingsOrNull, dimension, model };
  }
  return embeddings;
}

/**
 * Embeds many strings, calling any usage handler.
 * @param ctx The ctx parameter to an action.
 * @param args Arguments to AI SDK's embedMany, and context for the embedding,
 *   passed to the usage handler.
 * @returns The embeddings for the strings, matching the order of the values.
 */
export async function embedMany(
  ctx: ActionCtx,
  args: {
    userId: string | undefined;
    threadId: string | undefined;
    values: string[];
    abortSignal?: AbortSignal;
    headers?: Record<string, string>;
    agentName?: string;
  } & Pick<
    Config,
    "usageHandler" | "textEmbeddingModel" | "embeddingModel" | "callSettings"
  >,
): Promise<{ embeddings: number[][] }> {
  const {
    userId,
    threadId,
    values,
    abortSignal,
    headers,
    agentName,
    usageHandler,
    textEmbeddingModel,
    embeddingModel,
    callSettings,
  } = args;
  const effectiveEmbeddingModel = embeddingModel ?? textEmbeddingModel;
  assert(
    effectiveEmbeddingModel,
    "an embeddingModel (or textEmbeddingModel) is required to be set for vector search",
  );
  const result = await embedMany_({
    ...callSettings,
    model: effectiveEmbeddingModel,
    values,
    abortSignal,
    headers,
  });
  if (usageHandler && result.usage) {
    await usageHandler(ctx, {
      userId,
      threadId,
      agentName,
      model: getModelName(effectiveEmbeddingModel),
      provider: getProviderName(effectiveEmbeddingModel),
      providerMetadata: result.providerMetadata,
      usage: {
        inputTokens: result.usage.tokens,
        outputTokens: 0,
        totalTokens: result.usage.tokens,
        // These detail fields are required by LanguageModelUsage type but we don't
        // have the granular data, so we provide objects with undefined values.
        inputTokenDetails: {
          cacheReadTokens: undefined,
          cacheWriteTokens: undefined,
          noCacheTokens: undefined,
        },
        outputTokenDetails: {
          textTokens: undefined,
          reasoningTokens: undefined,
        },
      },
    });
  }
  return { embeddings: result.embeddings };
}

/**
 * Embed a list of messages, and save the embeddings to the database.
 * @param ctx The ctx parameter to an action.
 * @param component The agent component, usually components.agent.
 * @param args The context for the embedding, passed to the usage handler.
 * @param messages The messages to embed, in the Agent MessageDoc format.
 */
export async function generateAndSaveEmbeddings(
  ctx: ActionCtx,
  component: AgentComponent,
  args: {
    threadId: string | undefined;
    userId: string | undefined;
    agentName?: string;
    /**
     * @deprecated Use embeddingModel instead.
     */
    textEmbeddingModel?: EmbeddingModel;
    embeddingModel?: EmbeddingModel;
  } & Pick<Config, "usageHandler" | "callSettings">,
  messages: MessageDoc[],
) {
  const effectiveEmbeddingModel =
    args.embeddingModel ?? args.textEmbeddingModel;
  if (!effectiveEmbeddingModel) {
    throw new Error(
      "an embeddingModel (or textEmbeddingModel) is required to generate and save embeddings",
    );
  }
  const toEmbed = messages.filter((m) => !m.embeddingId && m.message);
  if (toEmbed.length === 0) {
    return;
  }
  const embeddings = await embedMessages(
    ctx,
    { ...args, embeddingModel: effectiveEmbeddingModel },
    toEmbed.map((m) => m.message!),
  );
  if (embeddings && embeddings.vectors.some((v) => v !== null)) {
    await ctx.runMutation(component.vector.index.insertBatch, {
      vectorDimension: embeddings.dimension,
      vectors: toEmbed
        .map((m, i) => ({
          messageId: m._id,
          model: embeddings.model,
          table: "messages",
          userId: m.userId,
          threadId: m.threadId,
          vector: embeddings.vectors[i]!,
        }))
        .filter((v) => v.vector !== null),
    });
  }
}

/**
 * Similar to fetchContextMessages, but also combines the input messages,
 * with search context, recent messages, input messages, then prompt messages.
 * If there is a promptMessageId and prompt message(s) provided, it will splice
 * the prompt messages into the history to replace the promptMessageId message,
 * but still be followed by any existing messages that were in response to the
 * promptMessageId message.
 */
export async function fetchContextWithPrompt(
  ctx: ActionCtx,
  component: AgentComponent,
  args: {
    prompt: string | (ModelMessage | Message)[] | undefined;
    messages: (ModelMessage | Message)[] | undefined;
    promptMessageId: string | undefined;
    userId: string | undefined;
    threadId: string | undefined;
    agentName?: string;
  } & Options &
    Config,
): Promise<{
  messages: ModelMessage[];
  /** The stored messages in the context, before the contextHandler. */
  messageIds: string[];
  order: number | undefined;
  stepOrder: number | undefined;
}> {
  const {
    savedCalls: _,
    decisions: __,
    approvalRequestMessageId: ___,
    ...context
  } = await fetchPromptContext(ctx, component, args);
  return context;
}

/** The row holding an approval's decision, which its result is put in. */
export type ApprovalDecision = { approvalId: string; messageId: string };

/**
 * The context `fetchContextWithPrompt` returns, and the saved calls an
 * approval continuation answers, whose results are saved on their parts, with
 * their decisions by call.
 */
export async function fetchPromptContext(
  ctx: ActionCtx,
  component: AgentComponent,
  args: Parameters<typeof fetchContextWithPrompt>[2],
  /** Rows a retry's replay emits again as its own steps, left out here. */
  skipped?: Set<string>,
): Promise<{
  messages: ModelMessage[];
  messageIds: string[];
  order: number | undefined;
  stepOrder: number | undefined;
  savedCalls?: Map<string, ToolDetails>;
  decisions?: Map<string, ApprovalDecision>;
  /** The request whose decisions this context continues. */
  approvalRequestMessageId?: string;
}> {
  const { threadId, userId, textEmbeddingModel, embeddingModel } = args;
  const effectiveEmbeddingModel = embeddingModel ?? textEmbeddingModel;

  const promptArray = getPromptArray(args.prompt);

  const searchText = promptArray.length
    ? extractText(promptArray.at(-1)!)
    : args.promptMessageId
      ? undefined
      : args.messages?.at(-1)
        ? extractText(args.messages.at(-1)!)
        : undefined;
  // If only a messageId is provided, this will add that message to the end.
  const fetched = await fetchRecentAndSearchMessages(ctx, component, {
    userId,
    threadId,
    targetMessageId: args.promptMessageId,
    searchText,
    contextOptions: args.contextOptions ?? {},
    getEmbedding: async (text) => {
      assert(
        effectiveEmbeddingModel,
        "An embeddingModel (or textEmbeddingModel) is required to be set on the Agent that you're doing vector search with",
      );
      return {
        embedding: (
          await embedMany(ctx, {
            ...args,
            userId,
            values: [text],
            embeddingModel: effectiveEmbeddingModel,
          })
        ).embeddings[0],
        embeddingModel: effectiveEmbeddingModel,
      };
    },
  });

  const kept = (docs: MessageDoc[]) =>
    skipped ? docs.filter((m) => !skipped.has(m._id)) : docs;
  const recentMessages = kept(fetched.recentMessages);
  const searchMessages = kept(fetched.searchMessages);
  const promptMessageIndex = args.promptMessageId
    ? recentMessages.findIndex((m) => m._id === args.promptMessageId)
    : -1;
  const promptMessage =
    promptMessageIndex !== -1 ? recentMessages[promptMessageIndex] : undefined;
  let prePromptDocs = recentMessages;
  const messages = args.messages ?? [];
  let existingResponseDocs: MessageDoc[] = [];
  let promptDocs: MessageDoc[] = [];
  if (promptMessage) {
    prePromptDocs = recentMessages.slice(0, promptMessageIndex);
    existingResponseDocs = recentMessages.slice(promptMessageIndex + 1);
    if (promptArray.length === 0) {
      // If they didn't override the prompt, use the existing prompt message.
      if (promptMessage.message) {
        promptArray.push(promptMessage.message);
        promptDocs = [promptMessage];
      }
    }
    if (!promptMessage.embeddingId && effectiveEmbeddingModel) {
      // Lazily generate embeddings for the prompt message, if it doesn't have
      // embeddings yet. This can happen if the message was saved in a mutation
      // where the LLM is not available.
      await generateAndSaveEmbeddings(
        ctx,
        component,
        {
          ...args,
          userId,
          embeddingModel: effectiveEmbeddingModel,
        },
        [promptMessage],
      );
    }
  }

  const continuation =
    args.prompt === undefined && promptMessage?.message?.role === "tool"
      ? approvalContinuation(
          promptMessage,
          threadId
            ? await ctx.runQuery(component.messages.getRequestMessageId, {
                threadId,
                messageId: promptMessage._id,
              })
            : null,
          searchMessages,
          recentMessages,
        )
      : undefined;
  const search = docsToModelMessages(searchMessages);
  const recent = docsToModelMessages(prePromptDocs);
  const inputMessages = messages.map(toModelMessage);
  const inputPrompt = promptArray.map(toModelMessage);
  const existingResponses = docsToModelMessages(existingResponseDocs);

  const allMessages = [
    ...search,
    ...recent,
    ...inputMessages,
    ...inputPrompt,
    ...existingResponses,
  ];
  let processedMessages = args.contextHandler
    ? await args.contextHandler(ctx, {
        allMessages,
        search,
        recent,
        inputMessages,
        inputPrompt,
        existingResponses,
        userId,
        threadId,
      })
    : allMessages;

  // A generation that saves nothing could not keep an approved call's result,
  // so it leaves the approvals to one that does, as if still undecided.
  const keepsResults = args.storageOptions?.saveMessages !== "none";
  if (continuation) {
    processedMessages = prepareApprovalContext(
      processedMessages,
      keepsResults ? continuation.approvalIds : new Set(),
      continuation.storedContext,
    );
  }

  // Post-process: auto-deny unresolved approvals so the AI SDK sees a
  // complete history. Applied after contextHandler so custom handlers
  // don't need to handle this.
  processedMessages = autoDenyUnresolvedApprovals(processedMessages);
  if (continuation) assertToolCallsAnswered(processedMessages);

  // Process messages to inline localhost files (if not, file urls pointing to localhost will be sent to LLM providers)
  if (process.env.CONVEX_CLOUD_URL?.startsWith("http://127.0.0.1")) {
    processedMessages = await inlineMessagesFiles(processedMessages);
  }

  return {
    messages: processedMessages,
    messageIds: [
      ...searchMessages,
      ...prePromptDocs,
      ...promptDocs,
      ...existingResponseDocs,
    ].map((doc) => doc._id),
    order: promptMessage?.order,
    stepOrder: promptMessage?.stepOrder,
    savedCalls: continuation?.savedCalls,
    decisions: keepsResults ? continuation?.decisions : undefined,
    approvalRequestMessageId: continuation?.requestMessageId,
  };
}

// Read before the context handler runs and from copies, since the messages
// it is given share nested objects with these docs.
function approvalContinuation(
  promptMessage: MessageDoc,
  requestMessageId: string | null,
  searchMessages: MessageDoc[],
  recentMessages: MessageDoc[],
):
  | {
      approvalIds: Set<string>;
      decisions: Map<string, ApprovalDecision>;
      storedContext: ModelMessage[];
      savedCalls: Map<string, ToolDetails>;
      requestMessageId: string;
    }
  | undefined {
  if (promptMessage.message?.role !== "tool") return undefined;
  const responseIds = new Set(
    promptMessage.message.content.flatMap((part) =>
      part.type === "tool-approval-response" ? [part.approvalId] : [],
    ),
  );
  const resultCallIds = new Set(
    promptMessage.message.content.flatMap((part) =>
      part.type === "tool-result" ? [part.toolCallId] : [],
    ),
  );
  // The request is the row the decision was saved for, or, for a row with no
  // parent (a copy's, or one the app saved itself), the row asking for its
  // approvals or holding its results' calls. A client tool's result
  // continues its step like a decision does when that step also requested
  // approvals.
  const request = recentMessages.find((doc) => {
    const content = doc.message?.content;
    return (
      doc.order === promptMessage.order &&
      doc.message?.role === "assistant" &&
      Array.isArray(content) &&
      (requestMessageId !== null
        ? doc._id === requestMessageId
        : content.some((part) =>
            responseIds.size
              ? part.type === "tool-approval-request" &&
                responseIds.has(part.approvalId)
              : part.type === "tool-call" && resultCallIds.has(part.toolCallId),
          )) &&
      content.some((part) => part.type === "tool-approval-request") &&
      content.some(
        (part) =>
          (part.type === "tool-approval-request" &&
            responseIds.has(part.approvalId)) ||
          (part.type === "tool-call" && resultCallIds.has(part.toolCallId)),
      )
    );
  });
  const requestContent = Array.isArray(request?.message?.content)
    ? request.message.content
    : undefined;
  if (!request || !requestContent) {
    if (responseIds.size === 0) return undefined;
    throw new Error(
      "Approval continuation requires one complete request message",
    );
  }
  const approvalIds = new Set(
    requestContent.flatMap((part) =>
      part.type === "tool-approval-request" ? [part.approvalId] : [],
    ),
  );
  if ([...responseIds].some((approvalId) => !approvalIds.has(approvalId))) {
    throw new Error(
      "Approval continuation requires one complete request message",
    );
  }
  const decisions = new Map<string, string>();
  for (const doc of recentMessages) {
    if (doc.order !== promptMessage.order || doc.message?.role !== "tool") {
      continue;
    }
    for (const part of doc.message.content) {
      if (part.type === "tool-approval-response") {
        decisions.set(part.approvalId, doc._id);
      }
    }
  }
  return {
    approvalIds,
    decisions: new Map(
      requestContent.flatMap((part) =>
        part.type === "tool-approval-request" &&
        decisions.has(part.approvalId) &&
        // The AI SDK runs no approved call with a result in the last message.
        !resultCallIds.has(part.toolCallId)
          ? [
              [
                part.toolCallId,
                {
                  approvalId: part.approvalId,
                  messageId: decisions.get(part.approvalId)!,
                },
              ] as const,
            ]
          : [],
      ),
    ),
    requestMessageId: request._id,
    storedContext: docsToModelMessages(
      structuredClone([...searchMessages, ...recentMessages]),
    ),
    savedCalls: new Map(
      requestContent.flatMap((part) =>
        part.type === "tool-call"
          ? [[part.toolCallId, savedToolDetails(part)] as const]
          : [],
      ),
    ),
  };
}

export function getPromptArray(
  prompt: string | (ModelMessage | Message)[] | undefined,
): (ModelMessage | Message)[] {
  return !prompt
    ? []
    : Array.isArray(prompt)
      ? prompt
      : [{ role: "user", content: prompt }];
}
