import {
  type UIMessage as AIMessage,
  type AssistantContent,
  type AssistantModelMessage,
  type ModelMessage,
  type DataContent,
  type FilePart,
  type GenerateObjectResult,
  type ImagePart,
  type StepResult,
  type ToolContent,
  type ToolSet,
  type UserContent,
  type FileUIPart,
  type LanguageModelUsage,
  type CallWarning,
  type TextPart,
  type ToolCallPart,
  type ToolResultPart,
  type ToolApprovalResponse,
  type ProviderMetadata,
  type JSONValue,
  type TextStreamPart,
  type UIMessageChunk,
  isDeepEqualData,
  toUIMessageChunk,
} from "ai";
import {
  vMessageWithMetadata,
  type vSourcePart,
  type Message,
  type MessageWithMetadata,
  type Usage,
  type vFilePart,
  type vCustomContentPart,
  type vImagePart,
  type vReasoningFilePart,
  type vReasoningPart,
  type vRedactedReasoningPart,
  type vTextPart,
  type vToolCallPart,
  type vToolResultPart,
  type SourcePart,
  vToolResultOutput,
  type MessageDoc,
  vToolApprovalRequest,
  vToolApprovalResponse,
  vProviderReference,
} from "../validators.js";
import type { ActionCtx, AgentComponent } from "./client/types.js";
import type { MutationCtx } from "./client/types.js";
import {
  MAX_FILE_SIZE,
  MAX_INLINE_TOOL_OUTPUT,
  storeFile,
} from "./client/files.js";
import {
  inlineBudget,
  type InlineBudget,
  keepInline,
  stepInlineBudget,
  materializeCanonicalToolResultContentFiles,
  materializeInlineFile,
  storeBytes,
} from "./fileMaterialization.js";
import type { Infer } from "convex/values";
import {
  emptyValue,
  isStorableOutput,
  storedChunkMetadata,
  storedEncoding,
  storedFileRef,
  storedText,
  storedValueUrl,
  toolValueJson,
  withLoadedValue,
  withStoredValue,
} from "../streaming/storedToolValue.js";
import { convexValueSize } from "../streaming/valueSize.js";
import {
  decodeToolJsonFields,
  loadInputSchemaInput,
  storeInputSchemaInput,
} from "../streaming/toolJson.js";
import {
  callDetails,
  resultDetails,
  withToolDetails,
  withoutToolDetails,
  type ToolDetails,
} from "../streaming/toolDetails.js";
import {
  convertUint8ArrayToBase64,
  type FileData,
  type ProviderOptions,
  type ProviderReference,
  type ReasoningFilePart,
  type ReasoningPart,
  type ToolApprovalRequest,
  type ToolResultOutput,
} from "@ai-sdk/provider-utils";
import { parse, validate } from "convex-helpers/validators";
import {
  getModelName,
  getProviderName,
  type ModelOrMetadata,
} from "../shared.js";
export type AIMessageWithoutId = Omit<AIMessage, "id">;

export type SerializeUrlsAndUint8Arrays<T> = T extends URL
  ? string
  : T extends Uint8Array | ArrayBufferLike
    ? ArrayBuffer
    : T extends Array<infer Inner>
      ? Array<SerializeUrlsAndUint8Arrays<Inner>>
      : T extends Record<string, any>
        ? { [K in keyof T]: SerializeUrlsAndUint8Arrays<T[K]> }
        : T;

export type Content = UserContent | AssistantContent | ToolContent;
export type SerializedContent = Message["content"];

export type SerializedMessage = Message;

export async function serializeMessage(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  message: ModelMessage | Message,
): Promise<{ message: SerializedMessage; fileIds?: string[] }> {
  const { partFileIds: _, ...serialized } = await serializeMessageParts(
    ctx,
    component,
    message,
  );
  return serialized;
}

/**
 * `serializeMessage`, with the files each part of the message stored:
 * `oneResultPerMessage` gives each message it splits off its own files.
 * `split` says the caller saves through `oneResultPerMessage`, so each result
 * that gets a message of its own is sized for a document of its own.
 */
async function serializeMessageParts(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  message: ModelMessage | Message,
  split = false,
  step?: { bytes: number },
) {
  const { content, fileIds, partFileIds } = await serializeContentParts(
    ctx,
    component,
    message.content,
    split && splitsResults(message),
    step,
  );
  return {
    partFileIds,
    message: {
      role: message.role,
      content,
      ...(message.providerOptions
        ? { providerOptions: message.providerOptions }
        : {}),
    } as SerializedMessage,
    fileIds,
  };
}

// Similar to serializeMessage, but doesn't save any files and is looser
// For use on the frontend / in synchronous environments.
export function fromModelMessage(message: ModelMessage): Message {
  const content = fromModelMessageContent(message.content);
  return {
    role: message.role,
    content,
    ...(message.providerOptions
      ? { providerOptions: message.providerOptions }
      : {}),
  } as SerializedMessage;
}

export function toModelMessage(
  message: SerializedMessage | ModelMessage,
): ModelMessage {
  return {
    ...message,
    content: toModelMessageContent(message.content),
  } as ModelMessage;
}

/**
 * Moves a tool result's value to file storage when its document can't keep
 * it, in the form src/streaming/storedToolValue.ts describes, and returns the
 * files it stored. `loadStoredToolOutputs` reads the value back.
 *
 * A value stays inline when it is at most MAX_INLINE_TOOL_OUTPUT bytes and
 * fits what `budget` has left, and is then counted against `budget`. The
 * caller passes one budget for everything saved in the same document: a
 * message's tool results share it with each other and with the inline files
 * `materializeInlineFile` counts, so the document stays under Convex's 1 MiB
 * however many results it holds. Sizes are `convexValueSize` bytes, which is
 * how Convex measures a document.
 *
 * `storeFile` needs `ctx.storage`, which an action has and a mutation or a
 * workflow step's ctx does not, so there the value stays inline.
 */
export async function storeLargeToolOutput(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  output: unknown,
  budget: InlineBudget = inlineBudget(),
): Promise<{ output: unknown; fileRefs: { url: string; fileId: string }[] }> {
  if (!isRecord(output)) return { output, fileRefs: [] };
  // A value already in file storage stays there, and the message being saved
  // takes a reference to its file: `addMessages` counts each of a message's
  // `fileIds` on its `files` row, so deleting the message the value was first
  // saved in doesn't delete the file under this one. A mutation's ctx can
  // do this too, since it stores nothing.
  const owned = (
    output.type === "content" && Array.isArray(output.value)
      ? (output.value as unknown[])
      : [output]
  ).flatMap((item) => storedFileRef(item) ?? []);
  if (!("runAction" in ctx && "storage" in ctx)) {
    return { output, fileRefs: owned };
  }
  const store = async (text: string, mediaType: string) => {
    const file = await storeBytes(
      ctx,
      component,
      new TextEncoder().encode(text),
      mediaType,
    );
    return { url: file.url, fileId: file.fileId };
  };
  const keepsInline = (value: unknown) => {
    const size = convexValueSize(value);
    return size <= MAX_INLINE_TOOL_OUTPUT && keepInline(budget, size);
  };
  if (output.type === "content" && Array.isArray(output.value)) {
    const fileRefs: { url: string; fileId: string }[] = [];
    let moved = false;
    const value = await Promise.all(
      output.value.map(async (part: unknown) => {
        if (
          !isRecord(part) ||
          part.type !== "text" ||
          typeof part.text !== "string" ||
          storedValueUrl(part) !== undefined ||
          keepsInline(part.text)
        ) {
          return part;
        }
        const ref = await store(part.text, "text/plain");
        fileRefs.push(ref);
        moved = true;
        const { value: _, ...stored } = withStoredValue(
          { ...part, type: "text", value: "" },
          ref,
        );
        return { ...stored, text: "" };
      }),
    );
    return moved
      ? { output: { ...output, value }, fileRefs: [...owned, ...fileRefs] }
      : { output, fileRefs: owned };
  }
  if (
    !isStorableOutput(output) ||
    storedValueUrl(output) !== undefined ||
    keepsInline(output.value)
  ) {
    return { output, fileRefs: owned };
  }
  const isText = output.type === "text" || output.type === "error-text";
  const { text, encoding } = storedText(output);
  const ref = await store(text, isText ? "text/plain" : "application/json");
  return {
    output: withStoredValue(output, { ...ref, encoding }),
    fileRefs: [ref],
  };
}

/**
 * Stream parts with each tool result its delta can't keep moved to file
 * storage. A delta is one document, and stream recovery rebuilds a step's
 * messages from its deltas when the step never saves, so the part keeps a
 * reference to the file: an empty value, and the URL in the part's
 * `providerMetadata` as `storedChunkMetadata` writes it. `toolResult` in
 * streaming/materializePersistedUIMessageChunks.ts turns that into the same
 * saved output `storeLargeToolOutput` makes.
 *
 * The parts are a UI stream's `tool-output-available` and `tool-output-error`
 * chunks, or a text stream's `tool-result` and `tool-error` parts. A failed
 * call's error text is stored as an `error-text` value.
 *
 * Recovery saves each result of the app's tools as a tool message of its own,
 * so each gets a budget of its own. It saves the results of tools the
 * provider ran in the step's one assistant message, so those share
 * `assistant`, which the caller keeps for the stream and a `start-step` part
 * refills.
 */
export async function storeLargeStreamOutputs<T>(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  parts: T[],
  assistant: InlineBudget = inlineBudget(),
): Promise<{ parts: T[]; fileRefs: { url: string; fileId: string }[] }> {
  const fileRefs: { url: string; fileId: string }[] = [];
  const stored = await Promise.all(
    parts.map(async (part): Promise<T> => {
      if (!isRecord(part)) return part;
      if (part.type === "start-step") {
        assistant.bytes = inlineBudget().bytes;
        return part;
      }
      const budget =
        part.providerExecuted === true ? assistant : inlineBudget();
      const metadata = part.providerMetadata as
        | Record<string, Record<string, unknown>>
        | undefined;
      if (part.type === "tool-output-error" || part.type === "tool-error") {
        const field = part.type === "tool-error" ? "error" : "errorText";
        const raw = part[field];
        const moved = await storeLargeToolOutput(
          ctx,
          component,
          {
            type: "error-text",
            value: typeof raw === "string" ? raw : toolValueJson(raw),
          },
          budget,
        );
        if (!moved.fileRefs.length) return part;
        fileRefs.push(...moved.fileRefs);
        return {
          ...part,
          [field]: "",
          providerMetadata: storedChunkMetadata(
            metadata,
            "error-text",
            moved.fileRefs[0],
          ),
        };
      }
      if (
        part.type !== "tool-output-available" &&
        part.type !== "tool-result"
      ) {
        return part;
      }
      // The output a saved tool message would hold for this raw result, as
      // `toolResult` derives it.
      const raw = part.output;
      const output = validate(vToolResultOutput, raw)
        ? raw
        : typeof raw === "string"
          ? { type: "text" as const, value: raw }
          : { type: "json" as const, value: raw ?? null };
      // `materializeUIMessageChunkFiles` left these files of a `content`
      // output inline, with a budget of its own, so they are counted here
      // before the output's text parts.
      if (isRecord(output) && output.type === "content") {
        const files = (output.value as unknown[]).filter(
          (item) => !isRecord(item) || item.type !== "text",
        );
        budget.bytes -= convexValueSize(files);
      }
      const moved = await storeLargeToolOutput(ctx, component, output, budget);
      fileRefs.push(...moved.fileRefs);
      // Unchanged when nothing was stored now, even if the output already
      // named a stored file.
      if (moved.output === output) return part;
      if (!isStorableOutput(output)) return { ...part, output: moved.output };
      return {
        ...part,
        output: emptyValue(output.type),
        providerMetadata: storedChunkMetadata(metadata, output.type, {
          ...moved.fileRefs[0],
          encoding: storedEncoding(moved.output),
        }),
      };
    }),
  );
  return { parts: stored, fileRefs };
}

/**
 * The text the model reads for a stored value whose file is gone. A file is
 * deleted when no message's `fileIds` names it, which a row saved with a
 * reference that has no `storedFileId` can't prevent.
 */
export const STORED_VALUE_GONE =
  "This tool result was kept in file storage and its file has been deleted.";

/**
 * A stored value's text, or undefined when its file no longer exists. A
 * missing file (404) can't come back, so the caller gives the model
 * STORED_VALUE_GONE and the thread keeps working. Any other failure may be
 * transient, so it throws and the generation fails for a retry.
 */
async function readStoredValue(url: string) {
  const response = await fetch(url);
  if (response.status === 404) return undefined;
  if (!response.ok) {
    throw new Error(`A stored tool result could not be read: ${url}`);
  }
  return response.text();
}

/** One tool result's output with every value `storeLargeToolOutput` moved. */
async function loadStoredToolOutput(output: unknown): Promise<unknown> {
  if (!isRecord(output)) return output;
  if (output.type === "content" && Array.isArray(output.value)) {
    const value = await Promise.all(
      output.value.map(async (part: unknown) => {
        const url = storedValueUrl(part);
        if (url === undefined || !isRecord(part)) return part;
        const { value: text, ...loaded } = withLoadedValue(
          { ...part, type: "text", value: "" },
          (await readStoredValue(url)) ?? STORED_VALUE_GONE,
        );
        return { ...loaded, text };
      }),
    );
    return value.some((part, i) => part !== (output.value as unknown[])[i])
      ? { ...output, value }
      : output;
  }
  const url = storedValueUrl(output);
  if (url === undefined || typeof output.type !== "string") return output;
  const text = await readStoredValue(url);
  return text === undefined
    ? withLoadedValue({ ...output, type: "error-text" }, STORED_VALUE_GONE)
    : withLoadedValue(
        output as Record<string, unknown> & { type: string },
        text,
      );
}

/**
 * Downloads each tool result value that `storeLargeToolOutput` moved to file
 * storage and puts it back in its message, so the model reads the result the
 * tool returned. A result is in a tool message, or in an assistant message
 * when the provider ran the tool.
 */
export async function loadStoredToolOutputs<
  T extends { message?: MessageDoc["message"] },
>(docs: T[]): Promise<T[]> {
  return Promise.all(
    docs.map(async (doc) => {
      const content = doc.message?.content;
      if (!Array.isArray(content)) return doc;
      let changed = false;
      const loaded = await Promise.all(
        content.map(async (part) => {
          if (part.type !== "tool-result") return part;
          const output = await loadStoredToolOutput(part.output);
          if (output === part.output) return part;
          changed = true;
          return { ...part, output };
        }),
      );
      return changed
        ? ({ ...doc, message: { ...doc.message, content: loaded } } as T)
        : doc;
    }),
  );
}

export function docsToModelMessages(messages: MessageDoc[]): ModelMessage[] {
  return messages
    .map((m) => m.message)
    .filter((m) => !!m)
    .filter((m) => !!m.content.length)
    .map(toModelMessage);
}

const AUTO_DENIED = "auto-denied: new generation started";

/**
 * Settle every tool approval the AI SDK will not resolve itself, so a new
 * generation sends a complete history. The SDK acts only on the decisions in
 * the final tool message, and rejects a local tool call that has no result
 * once later context follows it. So a local call gets an `execution-denied`
 * result, and an undecided provider-executed call gets a denial, which the
 * provider needs in place of a result.
 */
export function autoDenyUnresolvedApprovals(
  messages: ModelMessage[],
): ModelMessage[] {
  const calls = new Map<string, ToolCallPart>();
  const requests = new Map<
    string,
    { toolCallId: string; messageIndex: number }
  >();
  const decisions = new Map<string, ToolApprovalResponse>();
  const resultIds = new Set<string>();
  for (let i = 0; i < messages.length; i++) {
    const msg = messages[i];
    if (!Array.isArray(msg.content)) continue;
    for (const part of msg.content) {
      if (part.type === "tool-call") {
        calls.set(part.toolCallId, part);
      } else if (part.type === "tool-approval-request") {
        requests.set(part.approvalId, {
          toolCallId: part.toolCallId,
          messageIndex: i,
        });
      } else if (part.type === "tool-approval-response") {
        if (!decisions.has(part.approvalId)) {
          decisions.set(part.approvalId, part);
        }
      } else if (part.type === "tool-result") {
        resultIds.add(part.toolCallId);
      }
    }
  }
  const last = messages.at(-1);
  const sdkDecided = new Set(
    last?.role === "tool"
      ? last.content.flatMap((part) =>
          part.type === "tool-approval-response" ? [part.approvalId] : [],
        )
      : [],
  );

  const byMessageIndex = new Map<number, ToolContent>();
  for (const [approvalId, { toolCallId, messageIndex }] of requests) {
    const call = calls.get(toolCallId);
    if (!call || resultIds.has(toolCallId) || sdkDecided.has(approvalId)) {
      continue;
    }
    const decision = decisions.get(approvalId);
    if (call.providerExecuted && decision) continue;
    const denied = decision?.approved === false;
    if (!denied) {
      console.warn(
        `Auto-denying unresolved tool approval ${approvalId} ` +
          `(toolCallId: ${toolCallId}): new generation started`,
      );
    }
    const reason = denied ? decision.reason : AUTO_DENIED;
    let group = byMessageIndex.get(messageIndex);
    if (!group) {
      group = [];
      byMessageIndex.set(messageIndex, group);
    }
    group.push(
      call.providerExecuted
        ? {
            type: "tool-approval-response",
            approvalId,
            approved: false,
            reason,
            providerExecuted: true,
          }
        : {
            type: "tool-result",
            toolCallId,
            toolName: call.toolName,
            output: {
              type: "execution-denied",
              ...(reason !== undefined ? { reason } : {}),
            },
          },
    );
  }

  if (byMessageIndex.size === 0) {
    return messages;
  }
  return messages.flatMap((message, i) => {
    const content = byMessageIndex.get(i);
    return content ? [message, { role: "tool" as const, content }] : [message];
  });
}

export function serializeUsage(usage: LanguageModelUsage): Usage {
  return {
    promptTokens: usage.inputTokens,
    completionTokens: usage.outputTokens,
    totalTokens: usage.totalTokens,
    reasoningTokens: usage.outputTokenDetails?.reasoningTokens,
    cachedInputTokens: usage.inputTokenDetails?.cacheReadTokens,
    nonCachedInputTokens: usage.inputTokenDetails?.noCacheTokens,
    cacheWriteInputTokens: usage.inputTokenDetails?.cacheWriteTokens,
    textOutputTokens: usage.outputTokenDetails?.textTokens,
    raw: usage.raw,
  };
}

export function serializeWarnings(
  warnings: CallWarning[] | undefined,
): MessageWithMetadata["warnings"] {
  if (!warnings?.length) {
    return undefined;
  }
  return warnings.map((warning) => {
    switch (warning.type) {
      case "unsupported":
      case "compatibility":
        return {
          type: warning.type,
          feature: warning.feature,
          details: warning.details,
        };
      case "deprecated":
        return {
          type: warning.type,
          setting: warning.setting,
          message: warning.message,
        };
      case "other":
        return { type: warning.type, message: warning.message };
    }
  });
}

/**
 * Serialize explicitly provided response messages for a step.
 * Used by the streaming/generation loop where the caller tracks which
 * messages are new via slicing.
 */
export async function serializeResponseMessages<TOOLS extends ToolSet>(
  ctx: ActionCtx,
  component: AgentComponent,
  step: StepResult<TOOLS>,
  model: ModelOrMetadata | undefined,
  responseMessages: ModelMessage[],
  toolDetails?: StepToolDetails,
): Promise<{ messages: MessageWithMetadata[] }> {
  return serializeStepMessages(
    ctx,
    component,
    step,
    model,
    responseMessages,
    toolDetails,
  );
}

async function serializeStepMessages<TOOLS extends ToolSet>(
  ctx: ActionCtx,
  component: AgentComponent,
  step: StepResult<TOOLS>,
  model: ModelOrMetadata | undefined,
  messagesToSerialize: ModelMessage[],
  toolDetails: StepToolDetails | undefined,
): Promise<{ messages: MessageWithMetadata[] }> {
  // If there are tool results, there's another message with the tool results
  // ref: https://github.com/vercel/ai/blob/main/packages/ai/src/generate-text/to-response-messages.ts#L120
  const hasToolMessage = step.response.messages.at(-1)?.role === "tool";
  const resolvedModel = step.model ?? model;
  const sources = step.sources.length ? step.sources : undefined;
  const assistantFields = {
    model: resolvedModel ? getModelName(resolvedModel) : undefined,
    provider: resolvedModel ? getProviderName(resolvedModel) : undefined,
    providerMetadata: step.providerMetadata,
    usage: serializeUsage(step.usage),
    warnings: serializeWarnings(step.warnings),
    finishReason: step.finishReason,
    // Only store the sources on one message
    sources: hasToolMessage ? undefined : sources,
  } satisfies Omit<MessageWithMetadata, "message" | "text" | "fileIds">;
  const toolFields = { sources };
  const toSerialize = withStepToolDetails(
    step,
    withStepCitations(step, messagesToSerialize),
    toolDetails,
  );

  // One for the step: `saveStep` writes all of these messages in one
  // mutation.
  const stepBudget = stepInlineBudget();
  const messages = await Promise.all(
    toSerialize.map(async (msg) => {
      const { message, fileIds, partFileIds } = await serializeMessageParts(
        ctx,
        component,
        msg,
        true,
        stepBudget,
      );
      const saved: MessageWithMetadata = parse(vMessageWithMetadata, {
        message,
        ...(message.role === "tool" ? toolFields : assistantFields),
        text: step.text,
        fileIds,
      });
      return oneResultPerMessage(saved, partFileIds ?? []);
    }),
  );
  return { messages: messages.flat() };
}

/**
 * Splits a step's tool message into one message per tool result, so each
 * result is saved as its own row and a step's results together are not held
 * to the 1 MiB one row can store. Parts that are not results stay together in
 * a message of their own. Each message owns the files its own parts stored,
 * which `partFileIds` lists per part, and the first message keeps the step's
 * `sources` and its `text`, which would otherwise be written once per result.
 */
function oneResultPerMessage(
  saved: MessageWithMetadata,
  partFileIds: string[][],
): MessageWithMetadata[] {
  const { message } = saved;
  if (message.role !== "tool" || !splitsResults(message)) return [saved];
  const parts = message.content.map((part, i) => ({ part, i }));
  const results = parts.filter(({ part }) => part.type === "tool-result");
  const others = parts.filter(({ part }) => part.type !== "tool-result");
  const { fileIds: _, sources, text, ...rest } = saved;
  return [...(others.length ? [others] : []), ...results.map((r) => [r])].map(
    (group, first) => {
      const fileIds = group.flatMap(({ i }) => partFileIds[i] ?? []);
      return {
        ...rest,
        ...(first === 0 && sources ? { sources } : {}),
        ...(first === 0 && text !== undefined ? { text } : {}),
        message: { ...message, content: group.map(({ part }) => part) },
        ...(fileIds.length ? { fileIds } : {}),
      } as MessageWithMetadata;
    },
  );
}

/** Whether `oneResultPerMessage` saves this message as several. */
function splitsResults(message: { role: string; content: unknown }) {
  return (
    message.role === "tool" &&
    Array.isArray(message.content) &&
    message.content.filter((part) => part.type === "tool-result").length > 1
  );
}

// Keyed by the saved fields, so a field the SDK renames fails to compile.
type UIToolDetails = Pick<
  Extract<UIMessageChunk, { type: "tool-input-available" }>,
  keyof ToolDetails
>;

export type StepToolDetails = {
  /** The generation's tools, which the SDK's UI stream derives parts from. */
  tools?: ToolSet;
  /** Saved calls the step answers, such as the ones an approval continues. */
  savedCalls?: Map<string, ToolDetails>;
  /** Each call's input as the AI SDK accepted it, which a replay returns. */
  modelInputs?: Map<string, { toolName: string; input: unknown }>;
};

/**
 * Response messages leave out what the SDK shows on each tool's UI part, which
 * it keeps on the step's own tool calls. It is put back on the saved call with
 * the same id, as `toUIMessageChunk` derives it. A result is shown on its
 * call's part, so it keeps whether that call is dynamic: the call in this
 * step, or the saved one it answers.
 */
function withStepToolDetails<TOOLS extends ToolSet>(
  step: StepResult<TOOLS>,
  messages: ModelMessage[],
  { tools, savedCalls, modelInputs }: StepToolDetails = {},
): ModelMessage[] {
  const calls = new Map<string, { toolName: string } & ToolDetails>();
  for (const part of step.content) {
    if (part.type === "tool-call") {
      const chunk = toUIMessageChunk(part as TextStreamPart<ToolSet>, {
        tools,
      });
      calls.set(part.toolCallId, {
        toolName: part.toolName,
        ...callDetails((chunk ?? {}) as UIToolDetails),
      });
    }
  }
  return messages.map((message) => {
    if (typeof message.content === "string" || message.role === "system") {
      return message;
    }
    return {
      ...message,
      content: message.content.map((part) => {
        if (part.type === "tool-call") {
          const { toolName, ...call } = calls.get(part.toolCallId) ?? {};
          const model = modelInputs?.get(part.toolCallId);
          const kept =
            model?.toolName === part.toolName &&
            !isDeepEqualData(model.input, part.input)
              ? {
                  ...part,
                  providerOptions: storeInputSchemaInput(
                    model.input,
                    part.providerOptions,
                  ),
                }
              : part;
          return toolName === part.toolName
            ? withToolDetails(kept, call)
            : kept;
        }
        if (part.type === "tool-result") {
          const call =
            calls.get(part.toolCallId) ?? savedCalls?.get(part.toolCallId);
          return call ? withToolDetails(part, resultDetails(call)) : part;
        }
        return part;
      }),
    } as ModelMessage;
  });
}

/**
 * Response messages leave out the citations of the step's text, and can leave
 * out text that is empty, which a provider can still cite on. They are put
 * back on the step's assistant message, whose parts are the step's content in
 * order less what `toResponseMessages` skips, or on a new one when the SDK made
 * none. Since ai 7.0.163 the SDK keeps empty text that has provider metadata,
 * and earlier versions in the peer range drop all empty text, so both are
 * tried: only one can account for every part. Anything else is saved as it is.
 */
function withStepCitations<TOOLS extends ToolSet>(
  step: StepResult<TOOLS>,
  messages: ModelMessage[],
): ModelMessage[] {
  if (
    !step.content.some((part) => part.type === "text" && part.citations?.length)
  ) {
    return messages;
  }
  return (
    placeStepCitations(step, messages, true) ??
    placeStepCitations(step, messages, false) ??
    messages
  );
}

function placeStepCitations<TOOLS extends ToolSet>(
  step: StepResult<TOOLS>,
  messages: ModelMessage[],
  keepsEmptyWithMetadata: boolean,
): ModelMessage[] | undefined {
  const skipped = (part: StepResult<TOOLS>["content"][number]) =>
    part.type === "text" &&
    part.text.length === 0 &&
    (!keepsEmptyWithMetadata || part.providerMetadata == null);
  const madeAssistant = step.content.some(
    (part) => responsePartType(part) !== undefined && !skipped(part),
  );
  let index = -1;
  for (let i = messages.length - 1; i >= 0 && index === -1; i--) {
    const message = messages[i];
    if (
      message.role === "assistant" &&
      (madeAssistant || message.content.length === 0)
    ) {
      index = i;
    }
  }
  if (index === -1 && madeAssistant) {
    return undefined;
  }
  const original: AssistantModelMessage =
    index === -1
      ? { role: "assistant", content: [] }
      : (messages[index] as AssistantModelMessage);
  if (typeof original.content === "string") {
    return undefined;
  }
  const content: AssistantPart[] = [];
  let next = 0;
  for (const part of step.content) {
    if (part.type === "text" && skipped(part)) {
      if (part.citations?.length) {
        content.push({
          type: "text",
          text: "",
          citations: part.citations,
          ...(part.providerMetadata
            ? { providerOptions: part.providerMetadata }
            : {}),
        } as TextPart);
      }
      continue;
    }
    const type = responsePartType(part);
    if (type === undefined) {
      continue;
    }
    const responsePart = original.content[next++];
    if (responsePart?.type !== type) {
      return undefined;
    }
    content.push(
      part.type === "text" &&
        responsePart.type === "text" &&
        part.citations?.length
        ? ({ ...responsePart, citations: part.citations } as TextPart)
        : responsePart,
    );
  }
  if (next !== original.content.length) {
    return undefined;
  }
  const message = { ...original, content };
  return index === -1
    ? [...messages, message]
    : [...messages.slice(0, index), message, ...messages.slice(index + 1)];
}

type AssistantPart = Exclude<AssistantContent, string>[number];

function responsePartType(
  part: StepResult<ToolSet>["content"][number],
): AssistantPart["type"] | undefined {
  switch (part.type) {
    case "text":
    case "custom":
    case "reasoning":
    case "file":
    case "reasoning-file":
    case "tool-call":
    case "tool-approval-request":
      return part.type;
    case "tool-result":
    case "tool-error":
      return part.providerExecuted ? "tool-result" : undefined;
    default:
      return undefined;
  }
}

export async function serializeObjectResult(
  ctx: ActionCtx,
  component: AgentComponent,
  result: GenerateObjectResult<unknown>,
  model: ModelOrMetadata | undefined,
): Promise<{ messages: MessageWithMetadata[] }> {
  const text = JSON.stringify(result.object);

  const { message, fileIds } = await serializeMessage(ctx, component, {
    role: "assistant" as const,
    content: text,
  });
  return {
    messages: [
      {
        message,
        model: model ? getModelName(model) : undefined,
        provider: model ? getProviderName(model) : undefined,
        providerMetadata: result.providerMetadata,
        finishReason: result.finishReason,
        text,
        usage: serializeUsage(result.usage),
        warnings: serializeWarnings(result.warnings),
        fileIds,
      },
    ],
  };
}

function getMimeOrMediaType(part: { mediaType?: string; mimeType?: string }) {
  if ("mediaType" in part) {
    return part.mediaType;
  }
  if ("mimeType" in part) {
    return part.mimeType;
  }
  return undefined;
}

export async function serializeContent(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  content: Content | Message["content"],
): Promise<{ content: SerializedContent; fileIds?: string[] }> {
  const { partFileIds: _, ...serialized } = await serializeContentParts(
    ctx,
    component,
    content,
  );
  return serialized;
}

async function serializeContentParts(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  content: Content | Message["content"],
  /** `oneResultPerMessage` saves each tool result as a message of its own. */
  resultsSplit = false,
  /** The inline budget `serializeStepMessages` shares between a step's messages. */
  step?: { bytes: number },
): Promise<{
  content: SerializedContent;
  fileIds?: string[];
  /** The files each part of `content` stored, in the order of its parts. */
  partFileIds?: string[][];
}> {
  if (typeof content === "string") {
    return { content };
  }
  // What the message's one document keeps inline of its files and its tool
  // results' values together.
  const budget = inlineBudget(step);
  const partFileIds: string[][] = [];
  const serialized = await Promise.all(
    content.map(async (part, index) => {
      const fileIds: string[] = (partFileIds[index] = []);
      const metadata: {
        providerOptions?: ProviderOptions;
        providerMetadata?: ProviderMetadata;
      } = {};
      if ("providerOptions" in part) {
        metadata.providerOptions = part.providerOptions as ProviderOptions;
      }
      if ("providerMetadata" in part) {
        metadata.providerMetadata = part.providerMetadata as ProviderMetadata;
      }
      switch (part.type) {
        case "text": {
          return {
            type: part.type,
            text: part.text,
            ...("citations" in part && part.citations
              ? { citations: part.citations }
              : {}),
            ...metadata,
          } satisfies Infer<typeof vTextPart>;
        }
        case "image": {
          let image =
            toStoredProviderReference(part.image) ??
            serializeDataOrUrl(part.image);
          if (
            image instanceof ArrayBuffer &&
            image.byteLength > MAX_FILE_SIZE
          ) {
            const { file } = await storeFile(
              ctx,
              component,
              new Blob([image], {
                type: getMimeOrMediaType(part) || guessMimeType(image),
              }),
            );
            image = file.url;
            fileIds.push(file.fileId);
          }
          return {
            type: part.type,
            mediaType: getMimeOrMediaType(part),
            ...metadata,
            image,
          } satisfies Infer<typeof vImagePart>;
        }
        case "file": {
          let data =
            toStoredProviderReference(part.data) ??
            serializeDataOrUrl(part.data);
          const file = await materializeInlineFile(
            ctx,
            component,
            data,
            getMimeOrMediaType(part) ?? "",
            budget,
          );
          if (file) {
            data = file.url;
            fileIds.push(file.fileId);
          }
          return {
            type: part.type,
            data,
            filename: part.filename,
            mediaType: getMimeOrMediaType(part)!,
            ...metadata,
          } satisfies Infer<typeof vFilePart>;
        }
        case "tool-call": {
          // Handle legacy data where only args field exists
          const input = part.input ?? (part as any)?.args ?? {};
          return {
            type: part.type,
            input,
            /** @deprecated Use `input` instead. */
            args: input,
            toolCallId: part.toolCallId,
            toolName: part.toolName,
            providerExecuted: part.providerExecuted,
            title: "title" in part ? part.title : undefined,
            toolMetadata:
              "toolMetadata" in part ? part.toolMetadata : undefined,
            ...metadata,
          } satisfies Infer<typeof vToolCallPart>;
        }
        case "tool-result": {
          const output =
            "output" in part && part.output !== undefined
              ? part.output
              : normalizeToolOutput("result" in part ? part.result : undefined);
          // An assistant message keeps every result of the tools its provider
          // ran, and a tool message passed to `saveMessages` keeps all of
          // its results, so they share the message's budget.
          const resultBudget = resultsSplit ? inlineBudget(step) : budget;
          const materialized = await materializeCanonicalToolResultContentFiles(
            ctx,
            component,
            output,
            resultBudget,
          );
          const stored = await storeLargeToolOutput(
            ctx,
            component,
            materialized.output,
            resultBudget,
          );
          fileIds.push(
            ...[...materialized.fileRefs, ...stored.fileRefs].map(
              (ref) => ref.fileId,
            ),
          );
          return serializeToolResult(
            { ...part, output: stored.output } as ToolResultPart,
            metadata,
          );
        }
        case "reasoning": {
          return {
            type: part.type,
            text: part.text,
            signature:
              "signature" in part && typeof part.signature === "string"
                ? part.signature
                : undefined,
            ...metadata,
          } satisfies Infer<typeof vReasoningPart>;
        }
        case "reasoning-file": {
          const { url, data } = serializeReasoningFile(part);
          const file =
            data !== undefined &&
            (await materializeInlineFile(
              ctx,
              component,
              data,
              part.mediaType,
              budget,
            ));
          if (file) fileIds.push(file.fileId);
          return {
            type: part.type,
            ...(file ? { url: file.url } : { url, data }),
            mediaType: part.mediaType,
            ...metadata,
          } satisfies Infer<typeof vReasoningFilePart>;
        }
        case "custom": {
          return {
            type: part.type,
            kind: part.kind,
            ...metadata,
          } satisfies Infer<typeof vCustomContentPart>;
        }
        // Not in current generation output, but could be in historical messages
        case "redacted-reasoning": {
          return {
            type: part.type,
            data: part.data,
            ...metadata,
          } satisfies Infer<typeof vRedactedReasoningPart>;
        }
        case "source": {
          return part satisfies Infer<typeof vSourcePart>;
        }
        case "tool-approval-request": {
          return serializeApprovalRequest(part, metadata);
        }
        case "tool-approval-response": {
          return {
            type: part.type,
            approvalId: part.approvalId,
            approved: part.approved,
            reason: part.reason,
            providerExecuted: part.providerExecuted,
            ...metadata,
          } satisfies Infer<typeof vToolApprovalResponse>;
        }
        default:
          return null;
      }
    }),
  );
  const kept = serialized
    .map((part, index) => ({ part, fileIds: partFileIds[index] }))
    .filter(({ part }) => part !== null);
  const fileIds = kept.flatMap((p) => p.fileIds);
  return {
    content: kept.map(({ part }) => part) as SerializedContent,
    fileIds: fileIds.length > 0 ? fileIds : undefined,
    partFileIds: kept.map((p) => p.fileIds),
  };
}

export function fromModelMessageContent(content: Content): Message["content"] {
  if (typeof content === "string") {
    return content;
  }
  return content
    .map((part) => {
      const metadata: {
        providerOptions?: ProviderOptions;
        providerMetadata?: ProviderMetadata;
      } = {};
      if ("providerOptions" in part) {
        metadata.providerOptions = part.providerOptions as ProviderOptions;
      }
      if ("providerMetadata" in part) {
        metadata.providerMetadata = part.providerMetadata as ProviderMetadata;
      }
      switch (part.type) {
        case "text":
          return part satisfies Infer<typeof vTextPart>;
        case "image":
          return {
            type: part.type,
            mediaType: getMimeOrMediaType(part),
            ...metadata,
            image:
              toStoredProviderReference(part.image) ??
              serializeDataOrUrl(part.image),
          } satisfies Infer<typeof vImagePart>;
        case "file":
          return {
            type: part.type,
            data:
              toStoredProviderReference(part.data) ??
              serializeDataOrUrl(part.data),
            filename: part.filename,
            mediaType: getMimeOrMediaType(part)!,
            ...metadata,
          } satisfies Infer<typeof vFilePart>;
        case "tool-call":
          // Handle legacy data where only args field exists
          return {
            type: part.type,
            input: part.input ?? (part as any)?.args ?? {},
            /** @deprecated Use `input` instead. */
            args: part.input ?? (part as any)?.args ?? {},
            toolCallId: part.toolCallId,
            toolName: part.toolName,
            providerExecuted: part.providerExecuted,
            ...metadata,
          } satisfies Infer<typeof vToolCallPart>;
        case "tool-result":
          return serializeToolResult(part, metadata);
        case "reasoning":
          return {
            type: part.type,
            text: part.text,
            signature:
              "signature" in part && typeof part.signature === "string"
                ? part.signature
                : undefined,
            ...metadata,
          } satisfies Infer<typeof vReasoningPart>;
        case "reasoning-file": {
          return {
            type: part.type,
            ...serializeReasoningFile(part),
            mediaType: part.mediaType,
            ...metadata,
          } satisfies Infer<typeof vReasoningFilePart>;
        }
        case "custom":
          return {
            type: part.type,
            kind: part.kind,
            ...metadata,
          } satisfies Infer<typeof vCustomContentPart>;
        case "tool-approval-request":
          return serializeApprovalRequest(part, metadata);
        case "tool-approval-response":
          return {
            type: part.type,
            approvalId: part.approvalId,
            approved: part.approved,
            reason: part.reason,
            providerExecuted: part.providerExecuted,
            ...metadata,
          } satisfies Infer<typeof vToolApprovalResponse>;
        // Not in current generation output, but could be in historical messages
        default:
          return null;
      }
    })
    .filter((p) => p !== null) as Message["content"];
}

export function toModelMessageContent(
  content: SerializedContent | ModelMessage["content"],
): Content {
  if (typeof content === "string") {
    return content;
  }
  return content
    .map((part) => {
      const metadata: {
        providerOptions?: ProviderOptions;
        providerMetadata?: ProviderMetadata;
      } = {};
      if ("providerOptions" in part) {
        metadata.providerOptions = withoutToolDetails(part.providerOptions);
      }
      if ("providerMetadata" in part) {
        metadata.providerMetadata = part.providerMetadata;
      }
      switch (part.type) {
        case "text":
          return {
            type: part.type,
            text: part.text,
            ...metadata,
          } satisfies TextPart;
        case "image":
          return {
            type: "file",
            data: (isStoredProviderReference(part.image)
              ? part.image.reference
              : toModelMessageDataOrUrl(part.image)) as FilePart["data"],
            mediaType: getMimeOrMediaType(part) ?? "image",
            ...metadata,
          } satisfies FilePart;
        case "file":
          return {
            type: part.type,
            data: (isStoredProviderReference(part.data)
              ? { type: "reference" as const, reference: part.data.reference }
              : toModelMessageDataOrUrl(part.data)) as FilePart["data"],
            filename: part.filename,
            mediaType: getMimeOrMediaType(part)!,
            ...metadata,
          } satisfies FilePart;
        case "tool-call": {
          // Handle legacy data where only args field exists
          const input = part.input ?? (part as any)?.args ?? {};
          const { providerOptions, ...call } = decodeToolJsonFields(
            { input, ...metadata },
            ["input"],
          );
          // The model's own input is only for a replay of its step.
          const { inputSchemaInput: _, ...options } =
            loadInputSchemaInput(providerOptions);
          return {
            type: part.type,
            toolCallId: part.toolCallId,
            toolName: part.toolName,
            providerExecuted: part.providerExecuted,
            ...call,
            ...options,
          } satisfies ToolCallPart;
        }
        case "tool-result": {
          return deserializeToolResult(part, metadata);
        }
        case "reasoning":
          return {
            type: part.type,
            text: part.text,
            ...metadata,
          } satisfies ReasoningPart;
        case "reasoning-file":
          return {
            type: "reasoning-file",
            data: deserializeReasoningFile(
              part as Infer<typeof vReasoningFilePart>,
            ),
            mediaType: part.mediaType,
            ...metadata,
          } satisfies ReasoningFilePart;
        case "custom":
          return { type: "custom", kind: part.kind, ...metadata };
        case "redacted-reasoning":
          // Legacy v5 part: round-trip the redacted payload via providerOptions.
          return {
            type: "reasoning",
            text: "",
            ...metadata,
            providerOptions: metadata.providerOptions
              ? Object.fromEntries(
                  Object.entries(metadata.providerOptions ?? {}).map(
                    ([key, value]) => [
                      key,
                      { ...value, redactedData: part.data },
                    ],
                  ),
                )
              : undefined,
          } satisfies ReasoningPart;
        case "source":
          return part satisfies SourcePart;
        case "tool-approval-request": {
          const { inputSchemaInput, providerOptions } =
            "inputSchemaInput" in part
              ? {
                  inputSchemaInput: part.inputSchemaInput,
                  providerOptions: metadata.providerOptions,
                }
              : loadInputSchemaInput(metadata.providerOptions);
          return {
            type: part.type,
            approvalId: part.approvalId,
            toolCallId: part.toolCallId,
            isAutomatic: "isAutomatic" in part ? part.isAutomatic : undefined,
            signature: "signature" in part ? part.signature : undefined,
            ...(metadata.providerMetadata
              ? { providerMetadata: metadata.providerMetadata }
              : {}),
            ...(providerOptions ? { providerOptions } : {}),
            ...(inputSchemaInput !== undefined ? { inputSchemaInput } : {}),
          } satisfies Infer<typeof vToolApprovalRequest> &
            Pick<ToolApprovalRequest, "inputSchemaInput">;
        }
        case "tool-approval-response":
          return {
            type: part.type,
            approvalId: part.approvalId,
            approved: part.approved,
            reason: part.reason,
            providerExecuted: part.providerExecuted,
            ...metadata,
          } satisfies Infer<typeof vToolApprovalResponse>;
        default:
          return null;
      }
    })
    .filter((p) => p !== null) as Content;
}

export function normalizeToolOutput(
  result: string | JSONValue | undefined,
): ToolResultPart["output"] {
  if (typeof result === "string") {
    return {
      type: "text",
      value: result,
    };
  }
  if (validate(vToolResultOutput, result)) {
    return result as unknown as ToolResultOutput;
  }
  return {
    type: "json",
    value: result ?? null,
  };
}

function serializeApprovalRequest(
  part: ToolApprovalRequest | Infer<typeof vToolApprovalRequest>,
  metadata: {
    providerOptions?: ProviderOptions;
    providerMetadata?: ProviderMetadata;
  },
): Infer<typeof vToolApprovalRequest> {
  const providerOptions = storeInputSchemaInput(
    "inputSchemaInput" in part ? part.inputSchemaInput : undefined,
    metadata.providerOptions,
  );
  return {
    type: part.type,
    approvalId: part.approvalId,
    toolCallId: part.toolCallId,
    isAutomatic: "isAutomatic" in part ? part.isAutomatic : undefined,
    signature: "signature" in part ? part.signature : undefined,
    ...metadata,
    ...(providerOptions ? { providerOptions } : {}),
  };
}

function serializeToolResult(
  part: ToolResultPart | Infer<typeof vToolResultPart>,
  metadata: {
    providerOptions?: ProviderOptions;
    providerMetadata?: ProviderMetadata;
  },
): Infer<typeof vToolResultPart> {
  return {
    type: part.type,
    output:
      "output" in part && part.output !== undefined
        ? serializeToolResultOutput(part.output)
        : (normalizeToolOutput(
            "result" in part ? part.result : undefined,
          ) as Infer<typeof vToolResultOutput>),
    toolCallId: part.toolCallId,
    toolName: part.toolName,
    ...("providerExecuted" in part
      ? { providerExecuted: part.providerExecuted }
      : {}),
    // Preserve isError flag for error reporting
    ...("isError" in part && part.isError ? { isError: true } : {}),
    ...metadata,
  } as Infer<typeof vToolResultPart>;
}

function deserializeToolResult(
  part: ToolResultPart | Infer<typeof vToolResultPart>,
  metadata: {
    providerOptions?: ProviderOptions;
    providerMetadata?: ProviderMetadata;
  },
): ToolResultPart {
  return {
    type: part.type,
    output:
      "output" in part && part.output !== undefined
        ? deserializeToolResultOutput(part.output)
        : normalizeToolOutput("result" in part ? part.result : undefined),
    toolCallId: part.toolCallId,
    toolName: part.toolName,
    ...("isError" in part && part.isError ? { isError: true } : {}),
    ...metadata,
  } satisfies ToolResultPart;
}

function serializeToolResultOutput(
  output: unknown,
): Infer<typeof vToolResultOutput> {
  if (output === undefined) {
    return normalizeToolOutput(undefined) as Infer<typeof vToolResultOutput>;
  }
  if (!isRecord(output) || typeof output.type !== "string") {
    return normalizeToolOutput(output as JSONValue) as Infer<
      typeof vToolResultOutput
    >;
  }
  if (output.type !== "content") {
    if (validate(vToolResultOutput, output)) {
      return output as Infer<typeof vToolResultOutput>;
    }
    throw new Error(`Invalid AI SDK 7 tool-result output: ${output.type}`);
  }
  if (!Array.isArray(output.value)) {
    throw new Error("Invalid AI SDK 7 tool-result content output");
  }
  const serialized = {
    ...output,
    value: output.value.map(serializeToolResultContentPart),
  };
  if (!validate(vToolResultOutput, serialized)) {
    throw new Error("Invalid AI SDK 7 tool-result content part");
  }
  return serialized as Infer<typeof vToolResultOutput>;
}

function serializeToolResultContentPart(part: unknown): unknown {
  if (!isRecord(part) || typeof part.type !== "string") {
    throw new Error("Invalid AI SDK 7 tool-result content part");
  }
  if (part.type !== "file") return part;
  if (!isRecord(part.data) || typeof part.data.type !== "string") {
    throw new Error("Invalid AI SDK 7 tool-result file data");
  }

  const common = {
    type: "file" as const,
    mediaType: part.mediaType,
    ...(typeof part.filename === "string" ? { filename: part.filename } : {}),
    ...(isRecord(part.providerOptions)
      ? { providerOptions: part.providerOptions }
      : {}),
  };
  switch (part.data.type) {
    case "data":
      return {
        ...common,
        data: {
          type: "data" as const,
          data: serializeDataOrUrl(part.data.data as DataContent),
        },
      };
    case "url": {
      const { url } = part.data;
      if (typeof url !== "string" && !(url instanceof URL)) {
        throw new Error("Invalid AI SDK 7 tool-result file URL");
      }
      return { ...common, data: { type: "url" as const, url: url.toString() } };
    }
    case "text":
      if (typeof part.data.text !== "string") {
        throw new Error("Invalid AI SDK 7 tool-result file text");
      }
      return {
        ...common,
        data: { type: "text" as const, text: part.data.text },
      };
    case "reference":
      if (!isProviderReference(part.data.reference)) {
        throw new Error("Invalid AI SDK 7 tool-result file reference");
      }
      return {
        ...common,
        data: { type: "reference" as const, reference: part.data.reference },
      };
    default:
      throw new Error(
        `Invalid AI SDK 7 tool-result file data: ${part.data.type}`,
      );
  }
}

function deserializeToolResultOutput(output: unknown): ToolResultOutput {
  if (!validate(vToolResultOutput, output)) {
    return normalizeToolOutput(output as JSONValue);
  }
  const stored = output as Infer<typeof vToolResultOutput>;
  if (stored.type === "json" || stored.type === "error-json") {
    return decodeToolJsonFields(stored, ["value"]);
  }
  if (stored.type !== "content") return stored as unknown as ToolResultOutput;
  return {
    type: "content",
    value: stored.value.map(deserializeToolResultContentPart),
  } as ToolResultOutput;
}

function deserializeToolResultContentPart(
  part: Extract<
    Infer<typeof vToolResultOutput>,
    { type: "content" }
  >["value"][number],
) {
  if (part.type === "file") {
    return {
      ...part,
      data:
        part.data.type === "url"
          ? { type: "url" as const, url: new URL(part.data.url) }
          : part.data,
    };
  }
  switch (part.type) {
    case "media":
      return {
        type: "file" as const,
        data: { type: "data" as const, data: part.data },
        mediaType: part.mediaType,
      };
    case "file-data":
      return {
        type: "file" as const,
        data: { type: "data" as const, data: part.data },
        mediaType: part.mediaType,
        ...(part.filename !== undefined ? { filename: part.filename } : {}),
        ...(part.providerOptions !== undefined
          ? { providerOptions: part.providerOptions }
          : {}),
      };
    case "file-url":
      return {
        type: "file" as const,
        data: { type: "url" as const, url: new URL(part.url) },
        mediaType: part.mediaType ?? "application/octet-stream",
        ...(part.providerOptions !== undefined
          ? { providerOptions: part.providerOptions }
          : {}),
      };
    case "file-id":
    case "image-file-id":
      if (typeof part.fileId === "string") return part;
      return {
        type: "file" as const,
        data: {
          type: "reference" as const,
          reference: part.fileId,
        },
        mediaType:
          part.type === "image-file-id" ? "image" : "application/octet-stream",
        ...(part.providerOptions !== undefined
          ? { providerOptions: part.providerOptions }
          : {}),
      };
    case "file-reference":
    case "image-file-reference":
      return {
        type: "file" as const,
        data: { type: "reference" as const, reference: part.providerReference },
        mediaType:
          part.type === "image-file-reference"
            ? "image"
            : "application/octet-stream",
        ...(part.providerOptions !== undefined
          ? { providerOptions: part.providerOptions }
          : {}),
      };
    case "image-data":
      return {
        type: "file" as const,
        data: { type: "data" as const, data: part.data },
        mediaType: part.mediaType,
        ...(part.providerOptions !== undefined
          ? { providerOptions: part.providerOptions }
          : {}),
      };
    case "image-url":
      return {
        type: "file" as const,
        data: { type: "url" as const, url: new URL(part.url) },
        mediaType: "image",
        ...(part.providerOptions !== undefined
          ? { providerOptions: part.providerOptions }
          : {}),
      };
    default:
      return part;
  }
}

function serializeReasoningFile(
  part: ReasoningFilePart | Infer<typeof vReasoningFilePart>,
): Pick<Infer<typeof vReasoningFilePart>, "url" | "data"> {
  if ("url" in part && part.url !== undefined) {
    return { url: part.url.toString() };
  }
  if (!("data" in part) || part.data === undefined) {
    throw new Error("reasoning-file requires data or url");
  }
  const { data } = part;
  if (data instanceof URL) return { url: data.toString() };
  if (isRecord(data) && data.type === "url" && data.url instanceof URL) {
    return { url: data.url.toString() };
  }
  if (isRecord(data) && data.type === "data") {
    return { data: serializeDataOrUrl(data.data as DataContent) };
  }
  if (isRecord(data) && "type" in data) {
    throw new Error("Invalid AI SDK 7 reasoning-file data");
  }
  return { data: serializeDataOrUrl(data) };
}

function deserializeReasoningFile(
  part: Infer<typeof vReasoningFilePart>,
): Extract<ReasoningFilePart["data"], { type: string }> {
  if (part.url !== undefined) {
    return { type: "url", url: new URL(part.url) };
  }
  if (part.data !== undefined) {
    return { type: "data", data: part.data };
  }
  throw new Error("reasoning-file requires data or url");
}

/**
 * Return a best-guess MIME type based on the magic-number signature
 * found at the start of an ArrayBuffer.
 *
 * @param buf – the source ArrayBuffer
 * @returns the detected MIME type, or `"application/octet-stream"` if unknown
 */
export function guessMimeType(buf: ArrayBuffer | string): string {
  if (typeof buf === "string") {
    if (buf.match(/^data:\w+\/\w+;base64/)) {
      return buf.split(";")[0].split(":")[1]!;
    }
    return "text/plain";
  }
  if (buf.byteLength < 4) return "application/octet-stream";

  // Read the first 12 bytes (enough for all signatures below)
  const bytes = new Uint8Array(buf.slice(0, 12));
  const hex = [...bytes].map((b) => b.toString(16).padStart(2, "0")).join("");

  // Helper so we can look at only the needed prefix
  const startsWith = (sig: string) => hex.startsWith(sig.toLowerCase());

  // --- image formats ---
  if (startsWith("89504e47")) return "image/png"; // PNG  - 89 50 4E 47
  if (
    startsWith("ffd8ffdb") ||
    startsWith("ffd8ffe0") ||
    startsWith("ffd8ffee") ||
    startsWith("ffd8ffe1")
  )
    return "image/jpeg"; // JPEG
  if (startsWith("47494638")) return "image/gif"; // GIF
  if (startsWith("424d")) return "image/bmp"; // BMP
  if (startsWith("52494646") && hex.substr(16, 8) === "57454250")
    return "image/webp"; // WEBP (RIFF....WEBP)
  if (startsWith("49492a00")) return "image/tiff"; // TIFF
  // <svg in hex is 3c 3f 78 6d 6c
  if (startsWith("3c737667")) return "image/svg+xml"; // <svg
  if (startsWith("3c3f786d")) return "image/svg+xml"; // <?xm

  // --- audio/video ---
  if (startsWith("494433")) return "audio/mpeg"; // MP3 (ID3)
  if (startsWith("000001ba") || startsWith("000001b3")) return "video/mpeg"; // MPEG container
  if (startsWith("1a45dfa3")) return "video/webm"; // WEBM / Matroska
  if (startsWith("00000018") && hex.substr(16, 8) === "66747970")
    return "video/mp4"; // MP4
  if (startsWith("4f676753")) return "audio/ogg"; // OGG / Opus

  // --- documents & archives ---
  if (startsWith("25504446")) return "application/pdf"; // PDF
  if (
    startsWith("504b0304") ||
    startsWith("504b0506") ||
    startsWith("504b0708")
  )
    return "application/zip"; // ZIP / DOCX / PPTX / XLSX / EPUB
  if (startsWith("52617221")) return "application/x-rar-compressed"; // RAR
  if (startsWith("7f454c46")) return "application/x-elf"; // ELF binaries
  if (startsWith("1f8b08")) return "application/gzip"; // GZIP
  if (startsWith("425a68")) return "application/x-bzip2"; // BZIP2
  if (startsWith("3c3f786d6c")) return "application/xml"; // XML

  // Plain text, JSON and others are trickier—fallback:
  return "application/octet-stream";
}

/**
 * Serialize an AI SDK `DataContent` or `URL` to a Convex-serializable format.
 * @param dataOrUrl - The data or URL to serialize.
 * @returns The serialized data as an ArrayBuffer or the URL as a string.
 */
export function serializeDataOrUrl(
  dataOrUrl: DataContent | URL | ProviderReference | FileData,
): ArrayBuffer | string {
  if (typeof dataOrUrl === "string") {
    return dataOrUrl;
  }
  if (dataOrUrl instanceof ArrayBuffer) {
    return dataOrUrl; // Already an ArrayBuffer
  }
  if (dataOrUrl instanceof URL) {
    return dataOrUrl.toString();
  }
  if ("type" in dataOrUrl) {
    switch (dataOrUrl.type) {
      case "data":
        return serializeDataOrUrl(dataOrUrl.data);
      case "url":
        return dataOrUrl.url.toString();
      case "text":
        return convertUint8ArrayToBase64(
          new TextEncoder().encode(dataOrUrl.text),
        );
      case "reference":
        throw new Error("Provider references must be stored as references");
    }
  }
  if (!(dataOrUrl instanceof Uint8Array)) {
    throw new Error("Unsupported provider reference");
  }
  return dataOrUrl.buffer.slice(
    dataOrUrl.byteOffset,
    dataOrUrl.byteOffset + dataOrUrl.byteLength,
  ) as ArrayBuffer;
}

export function toModelMessageDataOrUrl(
  urlOrString:
    | string
    | ArrayBuffer
    | URL
    | DataContent
    | ProviderReference
    | FileData,
): URL | DataContent | ProviderReference | FileData {
  if (urlOrString instanceof URL) {
    return urlOrString;
  }
  if (typeof urlOrString === "string") {
    if (
      urlOrString.startsWith("http://") ||
      urlOrString.startsWith("https://")
    ) {
      return new URL(urlOrString);
    }
    return urlOrString;
  }
  return urlOrString;
}

type StoredProviderReference = Infer<typeof vProviderReference>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isProviderReference(value: unknown): value is ProviderReference {
  return (
    isRecord(value) &&
    !(value instanceof ArrayBuffer) &&
    !(value instanceof Uint8Array) &&
    !(value instanceof URL) &&
    !("type" in value) &&
    Object.values(value).every((id) => typeof id === "string")
  );
}

function isStoredProviderReference(
  value: unknown,
): value is StoredProviderReference {
  return (
    isRecord(value) &&
    value.type === "reference" &&
    isProviderReference(value.reference)
  );
}

function toStoredProviderReference(
  value: unknown,
): StoredProviderReference | undefined {
  if (isStoredProviderReference(value)) return value;
  if (isProviderReference(value))
    return { type: "reference", reference: value };
  if (
    isRecord(value) &&
    value.type === "reference" &&
    isProviderReference(value.reference)
  ) {
    return { type: "reference", reference: value.reference };
  }
  return undefined;
}

function isFileReference(
  value: unknown,
): value is { type: "reference"; reference: ProviderReference } {
  return (
    isRecord(value) &&
    value.type === "reference" &&
    isProviderReference(value.reference)
  );
}

export function toUIFilePart(part: ImagePart | FilePart): FileUIPart {
  const dataOrUrl = part.type === "image" ? part.image : part.data;
  const providerReference = isProviderReference(dataOrUrl)
    ? dataOrUrl
    : isFileReference(dataOrUrl)
      ? dataOrUrl.reference
      : undefined;
  const url = providerReference
    ? ""
    : toUIFileUrl(dataOrUrl, part.mediaType ?? "application/octet-stream");

  return {
    type: "file",
    mediaType: part.mediaType!,
    filename: part.type === "file" ? part.filename : undefined,
    url,
    ...(providerReference !== undefined ? { providerReference } : {}),
    providerMetadata: part.providerOptions,
  };
}

function toUIFileUrl(data: unknown, mediaType: string): string {
  if (isFileReference(data)) return "";
  if (isRecord(data) && typeof data.type === "string") {
    switch (data.type) {
      case "url":
        return (data.url as URL).toString();
      case "data":
        return toUIFileDataUrl(data.data as DataContent, mediaType);
      case "text":
        return toUIFileDataUrl(
          new TextEncoder().encode(data.text as string),
          mediaType,
        );
    }
  }
  if (data instanceof URL) return data.toString();
  if (typeof data === "string") return data;
  return toUIFileDataUrl(data as DataContent, mediaType);
}

function toUIFileDataUrl(data: DataContent, mediaType: string): string {
  if (typeof data === "string") {
    return data.startsWith("data:") ? data : `data:${mediaType};base64,${data}`;
  }
  const bytes =
    data instanceof ArrayBuffer
      ? new Uint8Array(data)
      : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  return `data:${mediaType};base64,${convertUint8ArrayToBase64(bytes)}`;
}
