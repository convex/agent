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
 * the app has to answer. A provider runs its own calls.
 */
export function finishesAnswer(message: MessageLike | undefined): boolean {
  if (message === undefined || message.role !== "assistant") return false;
  if (typeof message.content === "string") return true;
  return !message.content.some(asksTheApp);
}

function asksTheApp(part: MessagePartLike): boolean {
  const appToolCall =
    part.type === "tool-call" && part.providerExecuted !== true;
  const approvalRequest = part.type === "tool-approval-request";
  return appToolCall || approvalRequest;
}

/**
 * Whether a step's messages leave a call or an approval request the app has to
 * answer: an app tool call with no result among them, or an approval request
 * with no response among them.
 */
export function waitsOnApp(messages: readonly MessageLike[]): boolean {
  const parts = messages.flatMap((message) =>
    typeof message.content === "string" ? [] : message.content,
  );
  const resultCallIds = new Set(
    parts
      .filter((part) => part.type === "tool-result")
      .map((part) => part.toolCallId),
  );
  const responseApprovalIds = new Set(
    parts
      .filter((part) => part.type === "tool-approval-response")
      .map((part) => part.approvalId),
  );
  const unansweredCall = parts.some(
    (part) =>
      part.type === "tool-call" &&
      part.providerExecuted !== true &&
      !resultCallIds.has(part.toolCallId),
  );
  const unansweredRequest = parts.some(
    (part) =>
      part.type === "tool-approval-request" &&
      !responseApprovalIds.has(part.approvalId),
  );
  return unansweredCall || unansweredRequest;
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
