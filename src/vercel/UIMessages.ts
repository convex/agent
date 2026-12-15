import { omitUndefined } from "../shared.js";
import {
  convertToModelMessages,
  type UIMessage as AIUIMessage,
  type CustomContentUIPart,
  type DeepPartial,
  type DynamicToolUIPart,
  type ReasoningFileUIPart,
  type ReasoningUIPart,
  type SourceDocumentUIPart,
  type SourceUrlUIPart,
  type StepStartUIPart,
  type TextUIPart,
  type ToolResultPart,
  type ToolUIPart,
  type UIDataTypes,
  type UITools,
} from "ai";
import {
  convertUint8ArrayToBase64,
  type ReasoningFilePart,
} from "@ai-sdk/provider-utils";
import type { Infer } from "convex/values";
import {
  type Content,
  toModelMessage,
  toModelMessageContent,
  fromModelMessage,
  toUIFilePart,
} from "./mapping.js";
import {
  deriveReasoning,
  extractText,
  isTool,
  joinText,
  sorted,
} from "../shared.js";
import type {
  MessageDoc,
  MessageStatus,
  ProviderOptions,
  SourcePart,
  vSource,
} from "../validators.js";
import {
  chunkMetadataWithRef,
  isStorableOutput,
  savedValueOf,
} from "../streaming/storedToolValue.js";
import { omit, pick } from "convex-helpers";
import {
  decodeToolJsonFields,
  encodeToolJsonFields,
  messageProviderMetadata,
} from "../streaming/toolJson.js";
import {
  resultDetails,
  withToolDetails,
  toolPartDetails,
  toolPartFields,
} from "../streaming/toolDetails.js";

export type UIStatus = "streaming" | MessageStatus;

export type UIMessage<
  METADATA = unknown,
  DATA_PARTS extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
> = AIUIMessage<METADATA, DATA_PARTS, TOOLS> & {
  key: string;
  order: number;
  stepOrder: number;
  status: UIStatus;
  agentName?: string;
  userId?: string;
  text: string;
  _creationTime: number;
};

type UIMessageWithParts = { parts: UIMessage["parts"] };

export function encodeUIMessageToolJson<M extends UIMessageWithParts>(
  message: M,
): M {
  return mapUIToolJson(message, encodeToolJsonFields);
}

/** Restore tool data after receiving a UI message from a Convex query. */
export function decodeUIMessageToolJson<M extends UIMessageWithParts>(
  message: M,
): M {
  return mapUIToolJson(message, decodeToolJsonFields);
}

function mapUIToolJson<M extends UIMessageWithParts>(
  message: M,
  transform: <T extends object>(part: T, keys: readonly string[]) => T,
): M {
  const parts = message.parts.map((part) => {
    if (!part.type.startsWith("tool-") && part.type !== "dynamic-tool") {
      return part;
    }
    const mapped = transform(part, [
      "input",
      "rawInput",
      "output",
      "toolMetadata",
    ]);
    const approval = (mapped as { approval?: object }).approval;
    const mappedApproval =
      approval && transform(approval, ["inputSchemaInput"]);
    return mappedApproval === approval
      ? mapped
      : { ...mapped, approval: mappedApproval };
  });
  return parts.some((part, i) => part !== message.parts[i])
    ? { ...message, parts }
    : message;
}

/**
 * Converts a list of UIMessages to MessageDocs, along with extra metadata that
 * may be available to associate with the MessageDocs.
 * @param messages - The UIMessages to convert to MessageDocs.
 * @param meta - The metadata to add to the MessageDocs.
 * @returns
 */
export async function fromUIMessages<METADATA = unknown>(
  messages: UIMessage<METADATA>[],
  // Each optional field also allows `undefined`, so an app with
  // `exactOptionalPropertyTypes` on can pass fields read from a stored
  // `MessageDoc` or `ThreadDoc`, such as `userId: thread.userId`.
  meta: {
    threadId: string;
    userId?: string | undefined;
    model?: string | undefined;
    provider?: string | undefined;
    providerOptions?: ProviderOptions | undefined;
    metadata?: METADATA | undefined;
  },
): Promise<(MessageDoc & { streaming: boolean; metadata?: METADATA })[]> {
  const nested = await Promise.all(
    messages.map(async (uiMessage) => {
      const stepOrder = uiMessage.stepOrder;
      const commonFields = omitUndefined({
        ...pick(meta, [
          "threadId",
          "userId",
          "model",
          "provider",
          "providerOptions",
          "metadata",
        ]),
        ...omit(uiMessage, ["parts", "role", "key", "text", "userId"]),
        userId: uiMessage.userId ?? meta.userId,
        status: uiMessage.status === "streaming" ? "pending" : "success",
        streaming: uiMessage.status === "streaming",
        // to override
        _id: uiMessage.id,
        tool: false,
      }) satisfies MessageDoc & { streaming: boolean; metadata?: METADATA };
      const decoded = decodeUIMessageToolJson(uiMessage);
      const modelMessages = await convertToModelMessages([decoded]);
      const citations = uiMessage.parts.flatMap((part) =>
        part.type === "text" ? [part.citations] : [],
      );
      const cited = citations.some((partCitations) => partCitations?.length);
      let textPartIndex = 0;
      const toolDetails = new Map(
        decoded.parts.flatMap((part) =>
          part.type === "dynamic-tool" || part.type.startsWith("tool-")
            ? [
                [
                  (part as { toolCallId: string }).toolCallId,
                  toolPartDetails(part),
                ] as const,
              ]
            : [],
        ),
      );
      const docs = modelMessages
        .map((modelMessage, i) => {
          if (modelMessage.content.length === 0) {
            return undefined;
          }
          const message = fromModelMessage(modelMessage);
          if (toolDetails.size && Array.isArray(message.content)) {
            message.content = message.content.map((part) => {
              const details =
                "toolCallId" in part && toolDetails.get(part.toolCallId);
              if (!details) return part;
              return part.type === "tool-call"
                ? withToolDetails(part, details)
                : part.type === "tool-result"
                  ? withToolDetails(part, resultDetails(details))
                  : part;
            }) as typeof message.content;
          }
          if (cited && Array.isArray(message.content)) {
            message.content = message.content.map((part) => {
              if (part.type !== "text") {
                return part;
              }
              const partCitations = citations[textPartIndex++];
              return partCitations?.length
                ? { ...part, citations: partCitations }
                : part;
            }) as typeof message.content;
          }
          const tool = isTool(message);
          const doc: MessageDoc & { streaming: boolean; metadata?: METADATA } =
            omitUndefined({
              ...commonFields,
              _id: uiMessage.id + `-${i}`,
              stepOrder: stepOrder + i,
              message,
              tool,
              text: extractText(message),
              ...deriveReasoning(message),
              finishReason: tool ? "tool-calls" : "stop",
            });
          if (Array.isArray(modelMessage.content)) {
            // convertToModelMessages changes providerMetadata to providerOptions
            const providerOptions = messageProviderMetadata(
              modelMessage.content,
            );
            if (providerOptions) {
              doc.providerMetadata = providerOptions;
              doc.providerOptions ??= providerOptions;
            }
          }
          return doc;
        })
        .filter((d) => d !== undefined);
      // The sources of every step go on one doc, as a step's are saved on one
      // message, so toUIMessages shows each once.
      if (docs.length) docs[0].sources = fromSourceParts(uiMessage.parts);
      return docs;
    }),
  );
  return nested.flat();
}

function fromSourceParts(parts: UIMessage["parts"]): Infer<typeof vSource>[] {
  return parts
    .map((part) => {
      if (part.type === "source-url") {
        return omitUndefined({
          type: "source",
          sourceType: "url",
          url: part.url,
          id: part.sourceId,
          providerMetadata: part.providerMetadata,
          title: part.title,
        }) satisfies Infer<typeof vSource>;
      }
      if (part.type === "source-document") {
        return omitUndefined({
          type: "source",
          sourceType: "document",
          mediaType: part.mediaType,
          id: part.sourceId,
          providerMetadata: part.providerMetadata,
          title: part.title,
          filename: part.filename,
        }) satisfies Infer<typeof vSource>;
      }
      return undefined;
    })
    .filter((p) => p !== undefined);
}

type ExtraFields<METADATA = unknown> = {
  streaming?: boolean;
  metadata?: METADATA;
};

/**
 * Converts a list of MessageDocs to UIMessages.
 * This is somewhat lossy, as many fields are not supported by UIMessages, e.g.
 * the model, provider, userId, etc.
 * The UIMessage type is the augmented type that includes more fields such as
 * key, order, stepOrder, status, agentName, text, etc.
 */
export function toUIMessages<
  METADATA = unknown,
  DATA_PARTS extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
>(
  messages: (MessageDoc & ExtraFields<METADATA>)[],
): UIMessage<METADATA, DATA_PARTS, TOOLS>[] {
  // Group assistant and tool messages together
  const assistantGroups = groupAssistantMessages(sorted(messages));

  const uiMessages: UIMessage<METADATA, DATA_PARTS, TOOLS>[] = [];
  for (const group of assistantGroups) {
    if (group.role === "system") {
      uiMessages.push(createSystemUIMessage(group.message));
    } else if (group.role === "user") {
      uiMessages.push(createUserUIMessage(group.message));
    } else {
      // Assistant/tool group
      uiMessages.push(createAssistantUIMessage(group.messages));
    }
  }

  return uiMessages;
}

type Group<METADATA = unknown> =
  | {
      role: "user";
      message: MessageDoc & ExtraFields<METADATA>;
    }
  | {
      role: "system";
      message: MessageDoc & ExtraFields<METADATA>;
    }
  | {
      role: "assistant";
      messages: (MessageDoc & ExtraFields<METADATA>)[];
    };

function groupAssistantMessages<METADATA = unknown>(
  messages: (MessageDoc & ExtraFields<METADATA>)[],
): Group<METADATA>[] {
  const groups: Group<METADATA>[] = [];

  let currentAssistantGroup: (MessageDoc & ExtraFields<METADATA>)[] = [];

  for (const message of messages) {
    const role = message.message?.role;
    if (!role) continue;

    if (role === "user" || role === "system") {
      // Finish any current assistant group
      if (currentAssistantGroup.length > 0) {
        groups.push({
          role: "assistant",
          messages: currentAssistantGroup,
        });
        currentAssistantGroup = [];
      }
      // Add singleton group
      groups.push({
        role,
        message,
      });
    } else {
      // Assistant or tool message
      const previous = currentAssistantGroup.at(-1);
      if (
        previous &&
        !continuesReply(previous, { order: message.order, role })
      ) {
        groups.push({
          role: "assistant",
          messages: currentAssistantGroup,
        });
        currentAssistantGroup = [];
      }

      currentAssistantGroup.push(message);

      // End group if this is an assistant message without tool calls
      if (role === "assistant" && !message.tool) {
        groups.push({
          role: "assistant",
          messages: currentAssistantGroup,
        });
        currentAssistantGroup = [];
      }
    }
  }

  // Add any remaining assistant group
  if (currentAssistantGroup.length > 0) {
    groups.push({
      role: "assistant",
      messages: currentAssistantGroup,
    });
  }

  return groups;
}

function createSystemUIMessage<
  METADATA = unknown,
  DATA_PARTS extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
>(
  message: MessageDoc & ExtraFields<METADATA>,
): UIMessage<METADATA, DATA_PARTS, TOOLS> {
  const text = extractTextFromMessageDoc(message);
  const partCommon = {
    state: message.streaming ? ("streaming" as const) : ("done" as const),
    ...(message.providerMetadata
      ? { providerMetadata: message.providerMetadata }
      : {}),
  };

  return omitUndefined({
    id: message._id,
    _creationTime: message._creationTime,
    order: message.order,
    stepOrder: message.stepOrder,
    status: message.streaming ? ("streaming" as const) : message.status,
    key: `${message.threadId}-${message.order}-${message.stepOrder}`,
    text,
    role: "system",
    agentName: message.agentName,
    userId: message.userId,
    parts: [{ type: "text", text, ...partCommon } satisfies TextUIPart],
    metadata: message.metadata,
  });
}

function extractTextFromMessageDoc(message: MessageDoc): string {
  return (
    (message.message && extractText(message.message)) || message.text || ""
  );
}

function createUserUIMessage<
  METADATA = unknown,
  DATA_PARTS extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
>(
  message: MessageDoc & ExtraFields<METADATA>,
): UIMessage<METADATA, DATA_PARTS, TOOLS> {
  const text = extractTextFromMessageDoc(message);
  const coreMessage = toModelMessage(message.message!);
  const content = coreMessage.content;
  const nonStringContent =
    content && typeof content !== "string" ? content : [];

  const state = message.streaming ? ("streaming" as const) : ("done" as const);
  const metadataOf = partProviderMetadata(message, nonStringContent);

  const parts: UIMessage<METADATA, DATA_PARTS, TOOLS>["parts"] = [];
  if (text && !nonStringContent.length) {
    parts.push({ type: "text", text, state, ...metadataOf() });
  }
  for (const contentPart of nonStringContent) {
    switch (contentPart.type) {
      case "text":
        parts.push({
          type: "text",
          text: contentPart.text,
          state,
          ...metadataOf(contentPart),
        });
        break;
      case "file":
      case "image":
        parts.push(toUIFilePart(contentPart));
        break;
      default:
        console.warn("Unknown content part type for user", contentPart);
        break;
    }
  }

  return omitUndefined({
    id: message._id,
    _creationTime: message._creationTime,
    order: message.order,
    stepOrder: message.stepOrder,
    status: message.streaming ? ("streaming" as const) : message.status,
    key: `${message.threadId}-${message.order}-${message.stepOrder}`,
    text,
    role: "user",
    userId: message.userId,
    parts,
    metadata: message.metadata,
  });
}

function createAssistantUIMessage<
  METADATA = unknown,
  DATA_PARTS extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
>(
  groupUnordered: (MessageDoc & ExtraFields<METADATA>)[],
): UIMessage<METADATA, DATA_PARTS, TOOLS> {
  const group = sorted(groupUnordered);
  const firstMessage = group[0];

  // Use first message for special fields
  const common = {
    id: firstMessage._id,
    _creationTime: firstMessage._creationTime,
    order: firstMessage.order,
    stepOrder: firstMessage.stepOrder,
    key: `${firstMessage.threadId}-${firstMessage.order}-${firstMessage.stepOrder}`,
    agentName: firstMessage.agentName,
    userId: firstMessage.userId,
  };

  // Get status from last message
  const lastMessage = group[group.length - 1];
  const status = lastMessage.streaming
    ? ("streaming" as const)
    : lastMessage.status;

  // Collect all parts from all messages
  const allParts: UIMessage<METADATA, DATA_PARTS, TOOLS>["parts"] = [];

  for (const message of group) {
    if (!message.message) continue;
    const storedContent = message.message.content;
    // Each stored part is read with the model part it is sent as, which drops
    // what only the UI shows.
    const parts =
      typeof storedContent === "string"
        ? []
        : storedContent.flatMap((stored) =>
            (toModelMessageContent([stored] as Content) as ModelPart[]).map(
              (contentPart) => ({ stored, contentPart }),
            ),
          );
    const nonStringContent = parts.map(({ contentPart }) => contentPart);
    const text = extractTextFromMessageDoc(message);

    const state = message.streaming
      ? ("streaming" as const)
      : ("done" as const);
    const metadataOf = partProviderMetadata(message, nonStringContent);

    // Add reasoning parts
    if (
      message.reasoning &&
      !nonStringContent.some((c) => c.type === "reasoning")
    ) {
      allParts.push({
        type: "reasoning",
        text: message.reasoning,
        state,
        ...metadataOf(),
      } satisfies ReasoningUIPart);
    }

    // Add text parts if no structured content
    if (text && !nonStringContent.length) {
      allParts.push({
        type: "text",
        text: text,
        state,
        ...metadataOf(),
      } satisfies TextUIPart);
    }

    // Add all structured content parts
    for (const { stored, contentPart } of parts) {
      switch (contentPart.type) {
        case "text": {
          const citations = stored.type === "text" && stored.citations;
          allParts.push({
            state,
            ...metadataOf(contentPart),
            type: "text",
            text: contentPart.text,
            ...(citations ? { citations } : {}),
          } satisfies TextUIPart);
          break;
        }
        case "reasoning":
          allParts.push({
            state,
            ...metadataOf(contentPart),
            type: "reasoning",
            text: contentPart.text,
          } satisfies ReasoningUIPart);
          break;
        case "reasoning-file":
          allParts.push(toUIReasoningFilePart(contentPart));
          break;
        case "custom":
          allParts.push(
            omitUndefined({
              type: "custom",
              kind: contentPart.kind,
              providerMetadata: contentPart.providerOptions,
            }) satisfies CustomContentUIPart,
          );
          break;
        case "file":
        case "image":
          allParts.push(toUIFilePart(contentPart));
          break;
        case "tool-call": {
          allParts.push({
            type: "step-start",
          } satisfies StepStartUIPart);
          const callProviderMetadata = ownProviderMetadata(contentPart);
          const shownProviderMetadata =
            metadataOf(contentPart).providerMetadata;
          const toolPart = {
            ...toolPartFields(contentPart.toolName, stored),
            toolCallId: contentPart.toolCallId,
            input: contentPart.input as DeepPartial<
              TOOLS[keyof TOOLS & string]["input"]
            >,
            ...(contentPart.providerExecuted !== undefined && {
              providerExecuted: contentPart.providerExecuted,
            }),
            ...(message.streaming
              ? {
                  state: "input-streaming",
                  ...(callProviderMetadata ? { callProviderMetadata } : {}),
                }
              : {
                  state: "input-available",
                  ...(shownProviderMetadata !== undefined && {
                    callProviderMetadata: shownProviderMetadata,
                  }),
                }),
          } as ToolUIPart<TOOLS> | DynamicToolUIPart;
          allParts.push(toolPart);
          break;
        }
        case "tool-result": {
          const typedPart = contentPart as unknown as ToolResultPart & {
            output: { type: string; value?: unknown; reason?: string };
          };
          const result = {
            ...toolPartFields(contentPart.toolName, stored),
            toolCallId: contentPart.toolCallId,
            input: undefined,
          };
          if (typedPart.output?.type === "execution-denied") {
            joinToolPart(allParts, {
              ...result,
              state: "output-denied",
              approval: {
                id: "",
                approved: false,
                ...(typedPart.output.reason !== undefined && {
                  reason: typedPart.output.reason,
                }),
              },
            } as ToolUIPart<TOOLS> | DynamicToolUIPart);
            break;
          }
          const output =
            typeof typedPart.output?.type === "string"
              ? typedPart.output.value
              : typedPart.output;
          // isError may exist on stored tool results but isn't in ToolResultPart type.
          // A failed row's `error` says why its step ended, not how this call
          // did, so it never marks a result as failed.
          const outputType = typedPart.output?.type;
          const hasError =
            (contentPart as { isError?: boolean }).isError ||
            outputType === "error-text" ||
            outputType === "error-json";
          // A value kept in file storage shows as empty, with its reference
          // in the part's metadata, as its stream chunk showed it.
          const savedMetadata = metadataOf(contentPart).providerMetadata;
          const savedOutput = typedPart.output;
          const where = savedValueOf(savedOutput);
          const resultProviderMetadata =
            where.kind === "stored" && isStorableOutput(savedOutput)
              ? chunkMetadataWithRef(savedMetadata, where.ref, savedOutput.type)
              : savedMetadata;
          joinToolPart(allParts, {
            ...result,
            ...(hasError
              ? {
                  state: "output-error",
                  output,
                  errorText:
                    outputType === "error-json" && typeof output !== "string"
                      ? JSON.stringify(output)
                      : String(output),
                }
              : { state: "output-available", output }),
            ...(resultProviderMetadata ? { resultProviderMetadata } : {}),
          } as ToolUIPart<TOOLS> | DynamicToolUIPart);
          break;
        }
        case "tool-approval-request":
          // A request names its call but not its tool: one whose call is on
          // another page joins it in combineUIMessages.
          joinToolPart(allParts, {
            type: "dynamic-tool",
            toolName: "",
            toolCallId: contentPart.toolCallId,
            input: undefined,
            state: "approval-requested",
            approval: {
              id: contentPart.approvalId,
              ...(contentPart.isAutomatic !== undefined
                ? { isAutomatic: contentPart.isAutomatic }
                : {}),
              ...(contentPart.signature !== undefined
                ? { signature: contentPart.signature }
                : {}),
              ...(contentPart.inputSchemaInput !== undefined
                ? { inputSchemaInput: contentPart.inputSchemaInput }
                : {}),
            },
          });
          break;
        case "tool-approval-response":
          // A decision whose request is on another page is known only by its
          // approval id: combineUIMessages joins it to the request's part.
          joinToolPart(allParts, {
            type: "dynamic-tool",
            toolName: "",
            toolCallId: "",
            input: undefined,
            ...(contentPart.approved
              ? {
                  state: "approval-responded",
                  approval: {
                    id: contentPart.approvalId,
                    approved: true,
                    ...(contentPart.reason !== undefined && {
                      reason: contentPart.reason,
                    }),
                  },
                }
              : {
                  state: "output-denied",
                  approval: {
                    id: contentPart.approvalId,
                    approved: false,
                    ...(contentPart.reason !== undefined && {
                      reason: contentPart.reason,
                    }),
                  },
                }),
          });
          break;
        default: {
          const maybeSource = contentPart as unknown as SourcePart;
          if (maybeSource.type === "source") {
            allParts.push(toSourcePart(maybeSource));
          } else {
            console.warn(
              "Unknown content part type for assistant",
              contentPart,
            );
          }
        }
      }
    }

    // Add source parts
    for (const source of message.sources ?? []) {
      allParts.push(toSourcePart(source));
    }
  }

  return omitUndefined({
    ...common,
    role: "assistant",
    text: joinText(allParts),
    status,
    parts: allParts,
    metadata: group.find((m) => m.metadata)?.metadata,
  });
}

type ModelPart = Exclude<Content, string>[number];

type ContentMetadata = {
  providerOptions?: ProviderOptions;
  providerMetadata?: ProviderOptions;
};

function ownProviderMetadata(part: object): ProviderOptions | undefined {
  const { providerOptions, providerMetadata } = part as ContentMetadata;
  return providerOptions ?? providerMetadata;
}

// Messages saved without per-part metadata only have the message's, so their
// parts keep showing it. Once any part has its own, each part carries only
// its own, as in the AI SDK's UI message stream, so a signature or item id
// never lands on a part it doesn't belong to. A tool result's metadata only
// ever fills resultProviderMetadata: combineUIMessages merges a result from
// another page into its call, which must keep the call's own.
function partProviderMetadata(
  message: MessageDoc,
  content: readonly object[],
): (part?: object) => { providerMetadata?: NonNullable<ProviderOptions> } {
  const own = content.some((part) => ownProviderMetadata(part));
  return (part) => {
    const providerMetadata = own
      ? part && ownProviderMetadata(part)
      : message.providerMetadata;
    return providerMetadata ? { providerMetadata } : {};
  };
}

function toUIReasoningFilePart(part: ReasoningFilePart): ReasoningFileUIPart {
  const data = part.data;
  return omitUndefined({
    type: "reasoning-file",
    mediaType: part.mediaType,
    url: toUIReasoningFileUrl(data, part.mediaType),
    providerMetadata: part.providerOptions,
  });
}

function toUIReasoningFileUrl(
  data: ReasoningFilePart["data"],
  mediaType: string,
): string {
  if (isTaggedReasoningFileData(data)) {
    if (data.type === "url") return data.url.toString();
    data = data.data;
  }
  if (data instanceof URL) return data.toString();
  if (typeof data === "string") {
    return data.startsWith("data:") ? data : `data:${mediaType};base64,${data}`;
  }
  const bytes =
    data instanceof ArrayBuffer
      ? new Uint8Array(data)
      : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  return `data:${mediaType};base64,${convertUint8ArrayToBase64(bytes)}`;
}

function isTaggedReasoningFileData(
  data: ReasoningFilePart["data"],
): data is Extract<ReasoningFilePart["data"], { type: string }> {
  return (
    typeof data === "object" &&
    data !== null &&
    !(data instanceof URL) &&
    !(data instanceof ArrayBuffer) &&
    !(data instanceof Uint8Array) &&
    "type" in data
  );
}

function toSourcePart(
  part: SourcePart | Infer<typeof vSource>,
): SourceUrlUIPart | SourceDocumentUIPart {
  if (part.sourceType === "url") {
    return omitUndefined({
      type: "source-url",
      url: part.url,
      sourceId: part.id,
      providerMetadata: part.providerMetadata,
      title: part.title,
    }) satisfies SourceUrlUIPart;
  }
  return omitUndefined({
    type: "source-document",
    mediaType: part.mediaType,
    sourceId: part.id,
    title: part.title,
    filename: part.filename,
    providerMetadata: part.providerMetadata,
  }) satisfies SourceDocumentUIPart;
}

/**
 * Whether an assistant or tool message continues the reply of the assistant
 * message before it. toUIMessages groups rows by it, and combineUIMessages
 * re-joins UI messages split by pages or streams by it.
 * A failed attempt ends its reply after its own tool results: an assistant
 * message after it is a retry, shown as a reply of its own.
 */
function continuesReply(
  previous: { order: number; status: UIStatus },
  next: { order: number; role: "assistant" | "tool" },
): boolean {
  return (
    next.order === previous.order &&
    (previous.status !== "failed" || next.role === "tool")
  );
}

export function combineUIMessages(messages: UIMessage[]): UIMessage[] {
  const combined = messages.reduce((acc, message) => {
    if (!acc.length) {
      return [message];
    }
    const previous = acc.at(-1)!;
    // A UI message that starts with a part of a call in the one before is that
    // call's tool row, split from it by a page. A retry's call, even with a
    // reused id, can't start one: a call always follows its step-start part.
    const first = message.parts.at(0);
    const role =
      first !== undefined &&
      isToolPart(first) &&
      ownerIndex(previous.parts, first) !== -1
        ? "tool"
        : "assistant";
    if (
      previous.role !== "assistant" ||
      message.role !== "assistant" ||
      !continuesReply(previous, { order: message.order, role })
    ) {
      acc.push(message);
      return acc;
    }
    // We will replace it with a combined message
    acc.pop();
    const newParts = [...previous.parts];
    // A call follows its step's step-start and starts its own part, as in
    // toUIMessages; any other part of a call joins the part it belongs to.
    for (const [i, part] of message.parts.entries()) {
      if (isToolPart(part) && message.parts[i - 1]?.type !== "step-start") {
        joinToolPart(newParts, part);
      } else {
        newParts.push(part);
      }
    }
    // `pick` types agentName as `string | undefined`, which UIMessage's
    // optional agentName does not accept, so omitUndefined drops it when unset.
    acc.push(
      omitUndefined({
        ...previous,
        ...pick(message, ["status", "metadata", "agentName"]),
        parts: newParts,
        text: joinText(newParts),
      }),
    );
    return acc;
  }, [] as UIMessage[]);
  return combined;
}

type ToolPart = ToolUIPart | DynamicToolUIPart;

type ToolFragment = {
  type: string;
  toolName?: string;
  toolCallId: string;
  state: ToolPart["state"];
  approval?: { id: string };
};

// How far a tool call has got. A part's state only moves forward, and a
// result ends it.
const stage = {
  "input-streaming": 0,
  "input-available": 1,
  "approval-requested": 2,
  "approval-responded": 3,
  "output-denied": 4,
  "output-available": 5,
  "output-error": 5,
} satisfies Record<ToolPart["state"], number>;

function isToolPart(part: { type: string }): part is ToolPart {
  return part.type === "dynamic-tool" || part.type.startsWith("tool-");
}

function toolNameOf(part: { type: string; toolName?: string }) {
  return part.type === "dynamic-tool" ? part.toolName : part.type.slice(5);
}

/**
 * The index of the part a fragment of a tool call joins: the part with its
 * approval, or else the latest part for its call (same toolCallId, and same
 * tool unless the fragment's tool name is empty) that has no result yet, or
 * -1. A model may reuse a toolCallId in a later step, and a page may hold a
 * request without its call, named by its toolCallId alone, or a decision
 * without its request, named by its approval id alone. toUIMessages joins each request, decision and result to
 * its call by this, and combineUIMessages joins the parts of pages and streams
 * by it, so a thread shows the same whether it is converted whole or by page.
 */
function ownerIndex(
  parts: readonly { type: string }[],
  fragment: ToolFragment,
): number {
  const approvalId = fragment.approval?.id;
  if (approvalId !== undefined && approvalId !== "") {
    const i = parts.findIndex(
      (part) => isToolPart(part) && part.approval?.id === approvalId,
    );
    if (i !== -1) return i;
  }
  if (fragment.toolCallId === "") return -1;
  const toolName = toolNameOf(fragment);
  for (let i = parts.length - 1; i >= 0; i--) {
    const part = parts[i];
    if (
      isToolPart(part) &&
      part.toolCallId === fragment.toolCallId &&
      (toolName === "" || toolNameOf(part) === toolName) &&
      part.state !== "output-available" &&
      part.state !== "output-error"
    ) {
      return i;
    }
  }
  return -1;
}

function joinToolPart<P extends { type: string }>(
  parts: P[],
  fragment: P & ToolFragment,
): void {
  const i = ownerIndex(parts, fragment);
  if (i === -1) {
    parts.push(fragment);
  } else {
    parts[i] = mergeParts(parts[i], fragment);
  }
}

// A part keeps its call's identity, its approval's id and a state further on
// than the fragment's; the fragment's other fields overlay it.
function mergeParts<P>(owner: P, fragment: ToolFragment): P {
  const state = (owner as { state: ToolPart["state"] }).state;
  const merged: Record<string, unknown> = { ...(owner as object) };
  for (const [key, value] of Object.entries(fragment)) {
    if (
      value !== undefined &&
      key !== "type" &&
      key !== "toolName" &&
      key !== "toolCallId" &&
      (key !== "state" || stage[fragment.state] >= stage[state])
    ) {
      merged[key] = value;
    }
  }
  const approval = (owner as { approval?: { id: string } }).approval;
  const update = (fragment as { approval?: object }).approval;
  if (approval !== undefined && update !== undefined) {
    merged.approval = { ...approval, ...update, id: approval.id };
  }
  return merged as P;
}
