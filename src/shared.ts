import type { MessageDoc } from "./validators.js";

type MessagePartLike = {
  type: string;
  text?: string;
  providerExecuted?: boolean;
  toolCallId?: string;
  approvalId?: string;
};

type MessageLike =
  | { role: "system"; content: string }
  | {
      role: "user" | "assistant";
      content: string | readonly MessagePartLike[];
    }
  | { role: "tool"; content: readonly MessagePartLike[] };

export const DEFAULT_RECENT_MESSAGES = 100;

export function isTool(message: MessageLike) {
  return (
    message.role === "tool" ||
    (message.role === "assistant" &&
      Array.isArray(message.content) &&
      message.content.some((c) => c.type === "tool-call"))
  );
}

/**
 * An assistant message that ends its reply: it has no call or approval request
 * the app has to answer.
 */
export function finishesAnswer(message: MessageLike | undefined): boolean {
  if (message === undefined || message.role !== "assistant") return false;
  return callsAsked([message]).size === 0;
}

/**
 * Whether a step's messages leave a call or an approval request the app has to
 * answer: a call they ask that they don't answer.
 */
export function waitsOnApp(messages: readonly MessageLike[]): boolean {
  const answered = callsAnswered(messages);
  return [...callsAsked(messages)].some((id) => !answered.has(id));
}

/**
 * The calls these messages ask the app to run or decide on: each tool call a
 * provider doesn't run itself. An approval request asks about its call, so it
 * asks the app exactly when its call does.
 */
export function callsAsked(
  messages: readonly (MessageLike | undefined)[],
): Set<string | undefined> {
  return new Set(
    partsOf(messages)
      .filter(
        (part) => part.type === "tool-call" && part.providerExecuted !== true,
      )
      .map((part) => part.toolCallId),
  );
}

/** The approval requests these messages ask the app: one per call it asks. */
export function approvalsAsked(
  messages: readonly (MessageLike | undefined)[],
): MessagePartLike[] {
  const asked = callsAsked(messages);
  return partsOf(messages).filter(
    (part) =>
      part.type === "tool-approval-request" && asked.has(part.toolCallId),
  );
}

/**
 * The calls these messages answer: a tool result answers its call, and an
 * approval response the call its request names. The AI SDK saves the result
 * of an approved or denied call on the next generation.
 */
export function callsAnswered(
  messages: readonly (MessageLike | undefined)[],
): Set<string | undefined> {
  const parts = partsOf(messages);
  const responded = new Set(
    parts
      .filter((part) => part.type === "tool-approval-response")
      .map((part) => part.approvalId),
  );
  return new Set(
    parts.flatMap((part) => {
      if (part.type === "tool-result") return [part.toolCallId];
      if (
        part.type === "tool-approval-request" &&
        responded.has(part.approvalId)
      ) {
        return [part.toolCallId];
      }
      return [];
    }),
  );
}

function partsOf(messages: readonly (MessageLike | undefined)[]) {
  return messages.flatMap((message) =>
    Array.isArray(message?.content) ? message.content : [],
  );
}

export function extractText(message: MessageLike) {
  switch (message.role) {
    case "user":
      if (typeof message.content === "string") {
        return message.content;
      }
      return joinText(message.content);
    case "assistant":
      if (typeof message.content === "string") {
        return message.content;
      } else {
        return joinText(message.content) || undefined;
      }
    case "system":
      return message.content;
    // we don't extract text from tool messages
  }
  return undefined;
}

export function joinText(parts: readonly MessagePartLike[]) {
  return parts
    .filter(
      (part): part is MessagePartLike & { text: string } =>
        part.type === "text" && typeof part.text === "string",
    )
    .map((part) => part.text)
    .filter(Boolean)
    .join(" ");
}

// A step's reasoning is stored once, in content (#418). Older documents also
// stored `reasoning` and `reasoningDetails`, and those are returned as stored.
export function deriveReasoning(
  message: MessageDoc["message"],
): Pick<MessageDoc, "reasoning" | "reasoningDetails"> {
  const content = message?.content;
  const parts = Array.isArray(content)
    ? content.filter((part) => part.type === "reasoning")
    : [];
  if (parts.length === 0) {
    return {};
  }
  // Joined and emptied as the AI SDK's reasoningText is.
  const reasoning = parts.map((part) => part.text).join("");
  return {
    reasoning: reasoning || undefined,
    reasoningDetails: parts,
  };
}

export function withDerivedReasoning<
  T extends Pick<MessageDoc, "message" | "reasoning" | "reasoningDetails">,
>(doc: T): T {
  if (doc.reasoning !== undefined || doc.reasoningDetails !== undefined) {
    return doc;
  }
  return { ...doc, ...deriveReasoning(doc.message) };
}

export const DEFAULT_MESSAGE_RANGE = { before: 2, after: 1 };

export function sorted<T extends { order: number; stepOrder: number }>(
  messages: T[],
  order: "asc" | "desc" = "asc",
): T[] {
  return [...messages].sort(
    order === "asc"
      ? (a, b) => a.order - b.order || a.stepOrder - b.stepOrder
      : (a, b) => b.order - a.order || b.stepOrder - a.stepOrder,
  );
}

export type ModelOrMetadata =
  | string
  | ({ provider: string } & ({ modelId: string } | { model: string }));

export function getModelName(embeddingModel: ModelOrMetadata): string {
  if (typeof embeddingModel === "string") {
    if (embeddingModel.includes("/")) {
      return embeddingModel.split("/").slice(1).join("/");
    }
    return embeddingModel;
  }
  return "modelId" in embeddingModel
    ? embeddingModel.modelId
    : embeddingModel.model;
}

export function getProviderName(embeddingModel: ModelOrMetadata): string {
  if (typeof embeddingModel === "string") {
    return embeddingModel.split("/").at(0)!;
  }
  return embeddingModel.provider;
}
