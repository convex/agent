import { omitUndefined } from "../shared.js";
import {
  storedChunkOutput,
  storedRefsOf,
  toolRows,
} from "./storedToolValue.js";
import {
  vToolResultOutput,
  type Message,
  type MessageContentParts,
  type MessageWithMetadataInternal,
  type ProviderOptions,
  type StreamMessage,
} from "../validators.js";
import { validate } from "convex-helpers/validators";
import {
  encodeStoredToolCall,
  encodeToolJsonFields,
  messageProviderMetadata,
  storeInputSchemaInput,
} from "./toolJson.js";
import {
  resultDetails,
  toolPartDetails,
  withToolDetails,
} from "./toolDetails.js";
import {
  createPersistedUIMessageChunkState,
  isSupportedUIMessageChunkType,
  reducePersistedUIMessageChunks,
  setParsedToolInput,
  toolInputText,
  type PersistedSourcePart,
  type PersistedToolPart,
  type PersistedUIMessagePart,
} from "./persistedUIMessageChunks.js";

type AssistantContentPart = Exclude<
  Extract<Message, { role: "assistant" }>["content"],
  string
>[number];
type ToolContentPart = Extract<Message, { role: "tool" }>["content"][number];
export type PersistedStreamMetadata = {
  status: "success" | "failed";
  error?: string;
};

/** Projects persisted UI-message chunks into durable component messages. */
export function projectPersistedUIMessageChunks(
  stream: StreamMessage,
  chunks: readonly unknown[],
  metadata: PersistedStreamMetadata,
  fileRefs: readonly { url: string; fileId: string }[] = [],
  resultPerRow = true,
): MessageWithMetadataInternal[] {
  return projectPersistedUIMessageChunkSteps(
    stream,
    chunks,
    metadata,
    fileRefs,
    resultPerRow,
  ).flat();
}

/**
 * The messages each step of the chunks projects to, by step: a step begins at
 * its `start-step`, and what comes before the first one is the first step's.
 */
export function projectPersistedUIMessageChunkSteps(
  stream: StreamMessage,
  chunks: readonly unknown[],
  metadata: PersistedStreamMetadata,
  fileRefs: readonly { url: string; fileId: string }[] = [],
  resultPerRow = true,
): MessageWithMetadataInternal[][] {
  if (stream.format !== "UIMessageChunk") {
    throw new Error(
      `projectPersistedUIMessageChunks: unsupported stream format "${stream.format ?? "text"}" for stream ${stream.streamId}`,
    );
  }
  validatePersistedUIMessageChunks(stream.streamId, chunks);
  const reduced = reducePersistedUIMessageChunks(
    createPersistedUIMessageChunkState(),
    chunks,
  );
  if (reduced.stop) {
    throw new Error(reduced.stop.reason);
  }
  for (const toolCallId of reduced.touchedToolCallIds) {
    setParsedToolInput(
      reduced.state,
      toolCallId,
      parseCompleteJson(toolInputText(reduced.state, toolCallId)),
    );
  }
  return projectPersistedUIMessageChunkParts(
    reduced.state.parts,
    stream,
    metadata,
    fileRefs,
    resultPerRow,
  );
}

export function validatePersistedUIMessageChunks(
  streamId: string,
  chunks: readonly unknown[],
) {
  for (const value of chunks) {
    if (!value || typeof value !== "object" || Array.isArray(value)) continue;
    const chunk = value as Record<string, unknown>;
    if (
      typeof chunk.type === "string" &&
      !isSupportedUIMessageChunkType(chunk.type)
    ) {
      throw new Error(
        `persisted chunk type "${chunk.type}" is not part of the supported UIMessageChunk wire format`,
      );
    }
    if (
      chunk.type === "start" &&
      typeof chunk.messageId === "string" &&
      chunk.messageId !== `stream:${streamId}`
    ) {
      throw new Error("Expecting to only make one UIMessage in a stream");
    }
  }
}

export function projectPersistedUIMessageChunkParts(
  parts: PersistedUIMessagePart[],
  stream: StreamMessage,
  metadata: PersistedStreamMetadata,
  fileRefs: readonly { url: string; fileId: string }[] = [],
  resultPerRow = true,
): MessageWithMetadataInternal[][] {
  const blocks: { step: number; parts: PersistedUIMessagePart[] }[] = [];
  let block: (typeof blocks)[number] = { step: 0, parts: [] };
  let stepStarts = 0;
  for (const part of parts) {
    if (part.type === "step-start") {
      if (block.parts.length > 0) blocks.push(block);
      block = { step: stepStarts++, parts: [] };
    } else if (
      part.type === "text" ||
      part.type === "reasoning" ||
      part.type === "file" ||
      part.type === "reasoning-file" ||
      part.type === "custom" ||
      part.type === "source-url" ||
      part.type === "source-document" ||
      isToolPart(part) ||
      part.type.startsWith("data-")
    ) {
      block.parts.push(part);
    }
  }
  if (block.parts.length > 0) blocks.push(block);

  const messages: Array<{
    step: number;
    message: Message;
    sources: ReturnType<typeof projectSources>;
  }> = [];
  for (const { step, parts: current } of blocks) {
    const sources = projectSources(current);
    const assistantContent: AssistantContentPart[] = [];
    const tools = current.filter(isToolPart);
    for (const part of current) {
      if (part.type === "text") {
        assistantContent.push({
          type: "text",
          text: part.text,
          ...(part.citations ? { citations: part.citations } : {}),
          ...(part.providerMetadata
            ? { providerOptions: part.providerMetadata }
            : {}),
        });
      } else if (part.type === "reasoning") {
        assistantContent.push({
          type: "reasoning",
          text: part.text,
          ...(part.providerMetadata
            ? { providerOptions: part.providerMetadata }
            : {}),
        });
      } else if (part.type === "file") {
        assistantContent.push({
          type: "file",
          data: part.url,
          ...(part.filename ? { filename: part.filename } : {}),
          mediaType: part.mediaType,
          ...(part.providerMetadata
            ? { providerOptions: part.providerMetadata }
            : {}),
        });
      } else if (part.type === "reasoning-file") {
        assistantContent.push({
          type: "reasoning-file",
          url: part.url,
          mediaType: part.mediaType,
          ...(part.providerMetadata
            ? { providerOptions: part.providerMetadata }
            : {}),
        });
      } else if (part.type === "custom") {
        assistantContent.push({
          type: "custom",
          kind: part.kind,
          ...(part.providerMetadata
            ? { providerOptions: part.providerMetadata }
            : {}),
        });
      } else if (isToolPart(part) && part.state !== "input-streaming") {
        const input = part.input ?? {};
        const call = encodeStoredToolCall(
          withToolDetails(
            {
              type: "tool-call" as const,
              toolCallId: part.toolCallId,
              toolName: getToolName(part),
              input,
              ...(part.providerExecuted !== undefined && {
                providerExecuted: part.providerExecuted,
              }),
              ...(part.callProviderMetadata
                ? { providerOptions: part.callProviderMetadata }
                : {}),
            },
            toolPartDetails(part),
          ),
        );
        assistantContent.push({ ...call, args: call.input });
        if (part.approval) {
          assistantContent.push({
            type: "tool-approval-request",
            approvalId: part.approval.id,
            toolCallId: part.toolCallId,
            ...(part.approval.isAutomatic !== undefined
              ? { isAutomatic: part.approval.isAutomatic }
              : {}),
            ...(part.approval.signature
              ? { signature: part.approval.signature }
              : {}),
            ...(part.approval.inputSchemaInput !== undefined
              ? omitUndefined<{
                  providerOptions?: NonNullable<ProviderOptions>;
                }>({
                  providerOptions: storeInputSchemaInput(
                    part.approval.inputSchemaInput,
                  ),
                })
              : {}),
          });
        }
        if (
          part.providerExecuted === true &&
          part.state !== "approval-responded" &&
          (part.state === "output-available" || part.state === "output-error")
        ) {
          assistantContent.push(
            toolResult(
              part,
              part.state === "output-error" ? "error-json" : "normal",
            ),
          );
        }
      }
    }
    if (assistantContent.length > 0) {
      messages.push({
        step,
        message: { role: "assistant", content: assistantContent },
        sources,
      });
    }

    const toolContent: ToolContentPart[] = [];
    for (const part of tools) {
      if (part.approval?.approved !== undefined) {
        toolContent.push(
          omitUndefined({
            type: "tool-approval-response",
            approvalId: part.approval.id,
            approved: part.approval.approved,
            reason: part.approval.reason,
            providerExecuted: part.providerExecuted,
          }),
        );
      }
      if (
        part.state === "approval-responded" &&
        part.approval?.approved === false
      ) {
        toolContent.push(
          toolResult(part, "execution-denied", part.approval.reason),
        );
      }
      if (part.providerExecuted === true) continue;
      if (part.state === "output-denied") {
        toolContent.push(
          toolResult(part, "execution-denied", part.approval?.reason),
        );
      } else if (part.state === "output-error") {
        toolContent.push(toolResult(part, "error-text"));
      } else if (part.state === "output-available") {
        toolContent.push(toolResult(part, "normal"));
      }
    }
    // A step's save replaces its stand-ins row by row, and recovery from a
    // stream started before 0.7.12 skips saved rows by counting them, so it
    // makes the rows `toolRows` makes. A stream an earlier client started
    // saved one tool row per step.
    const rows = resultPerRow ? toolRows(toolContent) : [toolContent];
    for (const content of rows.filter((content) => content.length > 0)) {
      messages.push({ step, message: { role: "tool", content }, sources: [] });
    }
  }

  const steps: MessageWithMetadataInternal[][] = Array.from(
    { length: Math.max(stepStarts, 1) },
    () => [],
  );
  for (const { step, message, sources } of messages) {
    const content = Array.isArray(message.content) ? message.content : [];
    const providerMetadataValue = messageProviderMetadata(content);
    const hasToolCall =
      message.role === "tool" ||
      content.some((part) => part.type === "tool-call");
    const fileIds = referencedFileIds(message, fileRefs);
    steps[step].push(
      omitUndefined({
        message,
        status: metadata.status,
        finishReason: hasToolCall ? "tool-calls" : "stop",
        model: stream.model,
        provider: stream.provider,
        ...(providerMetadataValue
          ? { providerMetadata: providerMetadataValue }
          : {}),
        sources,
        ...(fileIds.length > 0
          ? {
              fileIds: fileIds as NonNullable<
                MessageWithMetadataInternal["fileIds"]
              >,
            }
          : {}),
        ...(metadata.error !== undefined ? { error: metadata.error } : {}),
      }) satisfies MessageWithMetadataInternal,
    );
  }
  return steps;
}

function projectSources(parts: PersistedUIMessagePart[]) {
  return parts
    .filter((part): part is PersistedSourcePart =>
      ["source-url", "source-document"].includes(part.type),
    )
    .map((part) =>
      part.type === "source-url"
        ? {
            type: "source" as const,
            sourceType: "url" as const,
            url: part.url,
            id: part.sourceId,
            ...(part.providerMetadata !== undefined && {
              providerMetadata: part.providerMetadata,
            }),
            ...(part.title !== undefined && { title: part.title }),
          }
        : {
            type: "source" as const,
            sourceType: "document" as const,
            mediaType: part.mediaType,
            id: part.sourceId,
            ...(part.providerMetadata !== undefined && {
              providerMetadata: part.providerMetadata,
            }),
            title: part.title,
            ...(part.filename !== undefined && { filename: part.filename }),
          },
    );
}

function referencedFileIds(
  message: Message,
  fileRefs: readonly { url: string; fileId: string }[],
) {
  if (typeof message.content === "string") return [];
  const urls = new Set<string>();
  for (const part of message.content) {
    if (part.type === "file") {
      if (typeof part.data === "string") urls.add(part.data);
    } else if (part.type === "reasoning-file") {
      if ("url" in part && part.url) urls.add(part.url);
    } else if (part.type === "tool-result" && part.output?.type === "content") {
      for (const outputPart of part.output.value) {
        if (
          outputPart.type === "file" &&
          outputPart.data.type === "url" &&
          typeof outputPart.data.url === "string"
        ) {
          urls.add(outputPart.data.url);
        }
      }
    }
    if (part.type === "tool-result") {
      for (const ref of storedRefsOf(part.output)) urls.add(ref.url);
    }
  }
  return [
    ...new Set(
      fileRefs.filter((ref) => urls.has(ref.url)).map((ref) => ref.fileId),
    ),
  ];
}

function toolResult(
  part: PersistedToolPart,
  mode: "normal" | "error-text" | "error-json" | "execution-denied",
  deniedReason?: string,
): Extract<MessageContentParts, { type: "tool-result" }> {
  const raw =
    mode === "execution-denied"
      ? deniedReason
      : part.state === "output-error"
        ? part.errorText
        : part.output;
  const output =
    mode === "execution-denied"
      ? {
          type: "execution-denied" as const,
          ...(deniedReason !== undefined ? { reason: deniedReason } : {}),
        }
      : mode === "error-text"
        ? { type: "error-text" as const, value: String(raw) }
        : mode === "error-json"
          ? { type: "error-json" as const, value: raw ?? null }
          : validate(vToolResultOutput, raw)
            ? (raw as NonNullable<
                Extract<MessageContentParts, { type: "tool-result" }>["output"]
              >)
            : typeof raw === "string"
              ? { type: "text" as const, value: raw }
              : { type: "json" as const, value: raw ?? null };
  // A stored result streamed with an empty value and a reference to its
  // file. A failed call's stored error is an `error-text` value in either
  // mode: its file holds the text itself.
  const stored =
    mode === "execution-denied"
      ? undefined
      : storedChunkOutput(part.resultProviderMetadata);
  const providerOptions =
    stored !== undefined
      ? (stored.metadata ?? part.callProviderMetadata)
      : (part.resultProviderMetadata ?? part.callProviderMetadata);
  return withToolDetails(
    {
      type: "tool-result" as const,
      toolCallId: part.toolCallId,
      toolName: getToolName(part),
      output:
        stored !== undefined
          ? (stored.output as typeof output)
          : output?.type === "json" || output?.type === "error-json"
            ? encodeToolJsonFields(output, ["value"], "providerOptions")
            : output,
      ...(providerOptions ? { providerOptions } : {}),
    },
    resultDetails(toolPartDetails(part)),
  );
}

function isToolPart(part: PersistedUIMessagePart): part is PersistedToolPart {
  return part.type === "dynamic-tool" || part.type.startsWith("tool-");
}

function getToolName(part: PersistedToolPart): string {
  if (part.type === "dynamic-tool") {
    if (!part.toolName)
      throw new Error("Dynamic tool part is missing toolName");
    return part.toolName;
  }
  // AI SDK's UI wire format encodes static tools as `tool-${name}`.
  if (!part.type.startsWith("tool-")) {
    throw new Error(`Invalid static tool part type "${part.type}"`);
  }
  return part.type.slice("tool-".length);
}

function parseCompleteJson(value: string): unknown {
  try {
    return JSON.parse(value);
  } catch {
    return undefined;
  }
}
