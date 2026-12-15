import type { MessageDoc } from "./validators.js";

// Each optional field also allows `undefined`, as the parts of a stored
// `MessageDoc["message"]` do: `v.optional` infers `?: T | undefined`. Without
// it, an app with `exactOptionalPropertyTypes` on can't pass a stored message
// to `extractText` or `isTool` (#681).
type MessagePartLike = {
  type: string;
  text?: string | undefined;
  providerExecuted?: boolean | undefined;
  toolCallId?: string | undefined;
  approvalId?: string | undefined;
  approved?: boolean | undefined;
  isAutomatic?: boolean | undefined;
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
 * What a step waits on, over all of its rows in order: the step's own and
 * those saved after it, its decisions and outputs. Only a `success` row holds
 * a request, a call, or an answer: a pending or failed one is in no prompt.
 * A model may reuse a call's id in a later step, so a request or result
 * belongs to the latest call before it with its id, as in the continuation's
 * context: a later call's result never answers an earlier call. A request a
 * policy decided is saved with its response in the step's tool row. A call
 * without a tool result waits for the client's output when it asked nothing,
 * or a policy approved it: the AI SDK ran no execute for it. A call a user
 * approved gets its result from the next generation.
 */
export function stepWaits(
  rows: readonly { status: string; message?: MessageLike | undefined }[],
): StepWaits {
  const parts = partsOf(
    rows.filter((row) => row.status === "success").map((row) => row.message),
  );
  type Call = {
    call?: MessagePartLike;
    request?: MessagePartLike;
    answered: boolean;
  };
  const calls: Call[] = [];
  const latest = new Map<string | undefined, Call>();
  const responses = new Map<string | undefined, boolean | undefined>();
  for (const part of parts) {
    switch (part.type) {
      case "tool-call": {
        const call: Call = { call: part, answered: false };
        calls.push(call);
        latest.set(part.toolCallId, call);
        break;
      }
      case "tool-approval-request": {
        let call = latest.get(part.toolCallId);
        if (call === undefined) {
          call = { answered: false };
          calls.push(call);
          latest.set(part.toolCallId, call);
        }
        call.request = part;
        break;
      }
      case "tool-result": {
        const call = latest.get(part.toolCallId);
        if (call !== undefined) call.answered = true;
        break;
      }
      case "tool-approval-response":
        responses.set(part.approvalId, part.approved);
        break;
    }
  }
  const approvals = new Map<string, string>();
  const outputs = new Set<string>();
  for (const { call, request, answered } of calls) {
    if (answered) continue;
    if (request !== undefined && !responses.has(request.approvalId)) {
      approvals.set(request.approvalId!, request.toolCallId!);
    }
    if (
      call !== undefined &&
      call.providerExecuted !== true &&
      (request === undefined ||
        (request.isAutomatic === true &&
          responses.get(request.approvalId) === true))
    ) {
      outputs.add(call.toolCallId!);
    }
  }
  if (approvals.size > 0) return { kind: "awaitsApproval", approvals, outputs };
  if (outputs.size > 0) return { kind: "awaitsOutput", outputs };
  return { kind: "answered" };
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
    ...(reasoning && { reasoning }),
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

/**
 * Search results in the order the model reads them: each thread's messages
 * together and in order, threads in the order they first appear. Given hits
 * ranked best first, threads come in order of their best hit.
 */
export function sortedByThread<
  T extends { threadId: string; order: number; stepOrder: number },
>(messages: T[]): T[] {
  const rank = new Map<string, number>();
  for (const m of messages) {
    if (!rank.has(m.threadId)) rank.set(m.threadId, rank.size);
  }
  return [...messages].sort(
    (a, b) =>
      rank.get(a.threadId)! - rank.get(b.threadId)! ||
      a.order - b.order ||
      a.stepOrder - b.stepOrder,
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

type AllowUndefined<T> = { [K in keyof T]: T[K] | undefined };

/**
 * Returns a copy of `value` without the keys whose value is `undefined`.
 *
 * With `exactOptionalPropertyTypes` on, `{ userId: maybeUndefined }` does not
 * fit a field declared `userId?: string`. Wrapping the object literal in this
 * call makes it fit, and matches what Convex does when it serializes the
 * object: it drops `undefined` fields. `NoInfer` makes TypeScript take `T` from
 * the place the result is used, so the literal is still checked against the
 * type it is being built for.
 */
export function omitUndefined<T extends object>(
  value: NoInfer<AllowUndefined<T>>,
): T {
  // The spread copies symbol keys too, as `{ ...value }` did before the wrap.
  // `Object.entries` would drop them, and tool contexts carry their
  // generation state under the `GENERATION` symbol.
  const result: Record<PropertyKey, unknown> = { ...value };
  for (const key of Reflect.ownKeys(result)) {
    if (result[key] === undefined) delete result[key];
  }
  return result as T;
}
