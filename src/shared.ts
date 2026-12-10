import type { MessageDoc } from "./validators.js";

type MessagePartLike = {
  type: string;
  text?: string;
  providerExecuted?: boolean;
  toolCallId?: string;
  approvalId?: string;
  approved?: boolean;
  isAutomatic?: boolean;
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

/**
 * What a step's saved rows leave for the app to send: decisions on approval
 * requests, by approval id with the call each names, and outputs of client
 * calls, by call id. A step answered needs neither.
 */
export type StepWaits =
  | { kind: "answered" }
  | {
      kind: "awaitsApproval";
      approvals: Map<string, string>;
      outputs: Set<string>;
    }
  | { kind: "awaitsOutput"; outputs: Set<string> };

/**
 * What a step waits on, over all of its rows: the step's own and those saved
 * after it, its decisions and outputs. Only a `success` row holds a request,
 * a call, or an answer: a pending or failed one is in no prompt. A request a
 * policy decided is saved with its response in the step's tool row. A call
 * without a tool result waits for the client's output when it asked nothing,
 * or a policy approved it: the AI SDK ran no execute for it. A call a user
 * approved gets its result from the next generation.
 */
export function stepWaits(
  rows: readonly { status: string; message?: MessageLike }[],
): StepWaits {
  const parts = partsOf(
    rows.filter((row) => row.status === "success").map((row) => row.message),
  );
  const results = new Set<string | undefined>();
  const responses = new Map<string | undefined, boolean | undefined>();
  const requests = new Map<string | undefined, MessagePartLike>();
  for (const part of parts) {
    if (part.type === "tool-result") results.add(part.toolCallId);
    if (part.type === "tool-approval-response") {
      responses.set(part.approvalId, part.approved);
    }
    if (part.type === "tool-approval-request") {
      requests.set(part.toolCallId, part);
    }
  }
  const approvals = new Map<string, string>();
  for (const part of parts) {
    if (
      part.type === "tool-approval-request" &&
      !responses.has(part.approvalId) &&
      !results.has(part.toolCallId)
    ) {
      approvals.set(part.approvalId!, part.toolCallId!);
    }
  }
  const outputs = new Set<string>();
  for (const part of parts) {
    if (
      part.type !== "tool-call" ||
      part.providerExecuted === true ||
      results.has(part.toolCallId)
    ) {
      continue;
    }
    const request = requests.get(part.toolCallId);
    if (
      request === undefined ||
      (request.isAutomatic === true &&
        responses.get(request.approvalId) === true)
    ) {
      outputs.add(part.toolCallId!);
    }
  }
  if (approvals.size > 0) return { kind: "awaitsApproval", approvals, outputs };
  if (outputs.size > 0) return { kind: "awaitsOutput", outputs };
  return { kind: "answered" };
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
