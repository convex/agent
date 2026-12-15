import type { Citation, ProviderMetadata, StreamDelta } from "../validators.js";
import { storedChunkOutput } from "./storedToolValue.js";
import { decodeToolJsonFields, toolChunkJsonFields } from "./toolJson.js";

export type PersistedUIMessageChunkRecord = Record<string, unknown> & {
  type: string;
};

class PersistedUIMessageChunkError extends Error {}

// `reducePersistedUIMessageChunks` builds these parts with a key for every
// field it reads from the chunk, set to `undefined` when the chunk has none
// (persistedUIMessageChunks.test.ts asserts that shape with `toStrictEqual`),
// so each optional field also accepts `undefined`.
export type PersistedTextPart = {
  type: "text";
  text: string;
  state: "streaming" | "done";
  citations?: Citation[] | undefined;
  providerMetadata?: ProviderMetadata | undefined;
};

export type PersistedReasoningPart = {
  type: "reasoning";
  id?: string | undefined;
  text: string;
  state: "streaming" | "done";
  providerMetadata?: ProviderMetadata | undefined;
};

export type PersistedFilePart = {
  type: "file";
  url: string;
  mediaType: string;
  filename?: string | undefined;
  providerMetadata?: ProviderMetadata | undefined;
};

export type PersistedReasoningFilePart = {
  type: "reasoning-file";
  url: string;
  mediaType: string;
  providerMetadata?: ProviderMetadata | undefined;
};

export type PersistedCustomPart = {
  type: "custom";
  kind: string;
  providerMetadata?: ProviderMetadata | undefined;
};

export type PersistedSourcePart =
  | {
      type: "source-url";
      sourceId: string;
      url: string;
      title?: string | undefined;
      providerMetadata?: ProviderMetadata | undefined;
    }
  | {
      type: "source-document";
      sourceId: string;
      mediaType: string;
      title: string;
      filename?: string | undefined;
      providerMetadata?: ProviderMetadata | undefined;
    };

export type PersistedToolPart = {
  type: `tool-${string}` | "dynamic-tool";
  toolName?: string | undefined;
  toolCallId: string;
  state:
    | "input-streaming"
    | "input-available"
    | "approval-requested"
    | "approval-responded"
    | "output-available"
    | "output-error"
    | "output-denied";
  input?: unknown;
  rawInput?: string | undefined;
  inputEncoding?: "json" | "text" | undefined;
  output?: unknown;
  errorText?: string | undefined;
  providerExecuted?: boolean | undefined;
  callProviderMetadata?: ProviderMetadata | undefined;
  resultProviderMetadata?: ProviderMetadata | undefined;
  preliminary?: boolean | undefined;
  title?: string | undefined;
  toolMetadata?: Record<string, unknown> | undefined;
  approval?: {
    id: string;
    approved?: boolean | undefined;
    reason?: string | undefined;
    isAutomatic?: boolean | undefined;
    signature?: string | undefined;
    inputSchemaInput?: unknown;
  };
};

export type PersistedDataPart = {
  type: `data-${string}`;
  id?: string | undefined;
  data: unknown;
};

export type PersistedUIMessagePart =
  | PersistedTextPart
  | PersistedReasoningPart
  | PersistedFilePart
  | PersistedReasoningFilePart
  | PersistedCustomPart
  | PersistedSourcePart
  | PersistedToolPart
  | PersistedDataPart
  | { type: "step-start" };

/** Incremental state for UI-message chunks without a provider SDK. */
export type PersistedUIMessageChunkState = {
  readonly format: "UIMessageChunk";
  parts: PersistedUIMessagePart[];
  metadata?: unknown;
  activeText: Map<string, number>;
  activeReasoning: Map<string, number>;
};

export function createPersistedUIMessageChunkState(): PersistedUIMessageChunkState {
  return {
    format: "UIMessageChunk",
    parts: [],
    activeText: new Map(),
    activeReasoning: new Map(),
  };
}

/**
 * Stops at the first chunk the AI SDK would reject, leaving it unapplied, and
 * returns why with its index so the caller decides whether to skip it.
 */
export function reducePersistedUIMessageChunks(
  previous: PersistedUIMessageChunkState,
  chunks: readonly unknown[],
): {
  state: PersistedUIMessageChunkState;
  touchedToolCallIds: string[];
  stop?: { reason: string; index: number };
} {
  const parts = structuredClone(previous.parts);
  let metadata = previous.metadata;
  let stop: { reason: string; index: number } | undefined;
  const activeText = new Map(previous.activeText);
  const activeReasoning = new Map(previous.activeReasoning);
  const toolIndexById = new Map<string, number>();
  parts.forEach((part, index) => {
    if (isToolPart(part)) toolIndexById.set(part.toolCallId, index);
  });
  const touchedToolCallIds = new Set<string>();
  const toolPart = (toolCallId: string): PersistedToolPart | undefined => {
    const index = toolIndexById.get(toolCallId);
    return index === undefined
      ? undefined
      : (parts[index] as PersistedToolPart | undefined);
  };
  const addToolPart = (part: PersistedToolPart) => {
    parts.push(part);
    toolIndexById.set(part.toolCallId, parts.length - 1);
    return part;
  };

  for (const [index, value] of chunks.entries()) {
    try {
      reduceChunk(value);
    } catch (error) {
      if (!(error instanceof PersistedUIMessageChunkError)) throw error;
      stop = { reason: error.message, index };
      break;
    }
  }

  return {
    state: {
      format: "UIMessageChunk",
      parts,
      ...(metadata === undefined ? {} : { metadata }),
      activeText,
      activeReasoning,
    },
    touchedToolCallIds: [...touchedToolCallIds],
    ...(stop ? { stop } : {}),
  };

  // Each case reads every required field before it changes anything, so a
  // chunk that stops the reduction leaves no trace.
  function reduceChunk(value: unknown) {
    const chunk = chunkRecord(value);
    switch (chunk.type) {
      case "text-start": {
        const id = stringField(chunk, "id");
        parts.push({
          type: "text",
          text: "",
          state: "streaming",
          providerMetadata: providerMetadata(chunk.providerMetadata),
        });
        activeText.set(id, parts.length - 1);
        break;
      }
      case "text-delta": {
        const id = stringField(chunk, "id");
        const index = activeText.get(id);
        if (index === undefined) {
          throw missingPart(chunk.type, id, "text");
        }
        const part = parts[index] as PersistedTextPart;
        part.text += stringField(chunk, "delta");
        part.providerMetadata =
          providerMetadata(chunk.providerMetadata) ?? part.providerMetadata;
        break;
      }
      case "text-end": {
        const id = stringField(chunk, "id");
        const index = activeText.get(id);
        if (index === undefined) {
          throw missingPart(chunk.type, id, "text");
        }
        const part = parts[index] as PersistedTextPart;
        part.state = "done";
        if (Array.isArray(chunk.citations)) {
          part.citations = chunk.citations as Citation[];
        }
        part.providerMetadata =
          providerMetadata(chunk.providerMetadata) ?? part.providerMetadata;
        activeText.delete(id);
        break;
      }
      case "reasoning-start": {
        const id = stringField(chunk, "id");
        parts.push({
          type: "reasoning",
          id,
          text: "",
          state: "streaming",
          providerMetadata: providerMetadata(chunk.providerMetadata),
        });
        activeReasoning.set(id, parts.length - 1);
        break;
      }
      case "reasoning-delta": {
        const id = stringField(chunk, "id");
        const index = activeReasoning.get(id);
        if (index === undefined) {
          throw missingPart(chunk.type, id, "reasoning");
        }
        const part = parts[index] as PersistedReasoningPart;
        part.text += stringField(chunk, "delta");
        part.providerMetadata =
          providerMetadata(chunk.providerMetadata) ?? part.providerMetadata;
        break;
      }
      case "reasoning-end": {
        const id = stringField(chunk, "id");
        const index = activeReasoning.get(id);
        if (index === undefined) {
          throw missingPart(chunk.type, id, "reasoning");
        }
        const part = parts[index] as PersistedReasoningPart;
        part.state = "done";
        part.providerMetadata =
          providerMetadata(chunk.providerMetadata) ?? part.providerMetadata;
        activeReasoning.delete(id);
        break;
      }
      case "tool-input-start": {
        const toolCallId = stringField(chunk, "toolCallId");
        const toolName = stringField(chunk, "toolName");
        const dynamic = chunk.dynamic === true;
        const inputEncoding = chunk.inputEncoding;
        addToolPart({
          type: dynamic ? "dynamic-tool" : `tool-${toolName}`,
          toolName: dynamic ? toolName : undefined,
          toolCallId,
          state: "input-streaming",
          providerExecuted: optionalBoolean(chunk.providerExecuted),
          callProviderMetadata: providerMetadata(chunk.providerMetadata),
          title: optionalString(chunk.title),
          toolMetadata: optionalRecord(chunk.toolMetadata),
          ...(inputEncoding === "json" || inputEncoding === "text"
            ? { inputEncoding }
            : {}),
        });
        break;
      }
      case "tool-input-delta": {
        const toolCallId = stringField(chunk, "toolCallId");
        const part = toolPart(toolCallId);
        if (!part) {
          throw missingPart(chunk.type, toolCallId, "tool call");
        }
        part.rawInput =
          (part.rawInput ?? "") + stringField(chunk, "inputTextDelta");
        if (part.inputEncoding === "text") {
          part.input = part.rawInput;
        } else {
          touchedToolCallIds.add(toolCallId);
        }
        break;
      }
      case "tool-input-available": {
        const toolCallId = stringField(chunk, "toolCallId");
        const toolName = stringField(chunk, "toolName");
        const dynamic = chunk.dynamic === true;
        const part =
          toolPart(toolCallId) ??
          addToolPart({
            type: dynamic ? "dynamic-tool" : `tool-${toolName}`,
            toolName: dynamic ? toolName : undefined,
            toolCallId,
            state: "input-available",
          });
        Object.assign(part, {
          state: "input-available" as const,
          input: chunk.input,
          callProviderMetadata:
            providerMetadata(chunk.providerMetadata) ??
            part.callProviderMetadata,
          title: optionalString(chunk.title) ?? part.title,
          toolMetadata: optionalRecord(chunk.toolMetadata) ?? part.toolMetadata,
          providerExecuted:
            optionalBoolean(chunk.providerExecuted) ?? part.providerExecuted,
        });
        delete part.rawInput;
        delete part.inputEncoding;
        touchedToolCallIds.delete(toolCallId);
        break;
      }
      case "tool-input-error": {
        const toolCallId = stringField(chunk, "toolCallId");
        const toolName = stringField(chunk, "toolName");
        const errorText = stringField(chunk, "errorText");
        const dynamic = chunk.dynamic === true;
        const part =
          toolPart(toolCallId) ??
          addToolPart({
            type: dynamic ? "dynamic-tool" : `tool-${toolName}`,
            toolName: dynamic ? toolName : undefined,
            toolCallId,
            state: "output-error",
          });
        Object.assign(part, {
          state: "output-error" as const,
          errorText,
          input: chunk.input,
          resultProviderMetadata: resultMetadata(chunk, part),
          title: optionalString(chunk.title) ?? part.title,
          toolMetadata: optionalRecord(chunk.toolMetadata) ?? part.toolMetadata,
          providerExecuted:
            optionalBoolean(chunk.providerExecuted) ?? part.providerExecuted,
        });
        delete part.rawInput;
        delete part.inputEncoding;
        touchedToolCallIds.delete(toolCallId);
        break;
      }
      case "tool-output-available": {
        const toolCallId = stringField(chunk, "toolCallId");
        const part = toolPart(toolCallId);
        // A continuation's chunks for a call in an earlier stream have no part
        // here. They are skipped so the rest of the stream still counts.
        if (!part) break;
        Object.assign(part, {
          state: "output-available" as const,
          output: chunk.output,
          preliminary: optionalBoolean(chunk.preliminary),
          providerExecuted:
            optionalBoolean(chunk.providerExecuted) ?? part.providerExecuted,
          resultProviderMetadata: resultMetadata(chunk, part),
          toolMetadata: optionalRecord(chunk.toolMetadata) ?? part.toolMetadata,
        });
        break;
      }
      case "tool-output-error": {
        const toolCallId = stringField(chunk, "toolCallId");
        const part = toolPart(toolCallId);
        if (!part) break;
        Object.assign(part, {
          state: "output-error" as const,
          errorText: stringField(chunk, "errorText"),
          output: undefined,
          preliminary: undefined,
          providerExecuted:
            optionalBoolean(chunk.providerExecuted) ?? part.providerExecuted,
          resultProviderMetadata: resultMetadata(chunk, part),
          toolMetadata: optionalRecord(chunk.toolMetadata) ?? part.toolMetadata,
        });
        break;
      }
      case "tool-output-denied": {
        const toolCallId = stringField(chunk, "toolCallId");
        const part = toolPart(toolCallId);
        if (!part) break;
        if (!part.approval) {
          throw new PersistedUIMessageChunkError(
            `Received tool-output-denied for tool call with ID "${toolCallId}" without a preceding tool-approval-request.`,
          );
        }
        part.state = "output-denied";
        break;
      }
      case "tool-approval-request": {
        const toolCallId = stringField(chunk, "toolCallId");
        const part = toolPart(toolCallId);
        if (!part) break;
        const approvalId = stringField(chunk, "approvalId");
        part.state = "approval-requested";
        part.approval = {
          id: approvalId,
          isAutomatic: optionalBoolean(chunk.isAutomatic),
          signature: optionalString(chunk.signature),
          inputSchemaInput: chunk.inputSchemaInput,
        };
        break;
      }
      case "tool-approval-response": {
        const approvalId = stringField(chunk, "approvalId");
        const part = parts.find(
          (candidate): candidate is PersistedToolPart =>
            isToolPart(candidate) && candidate.approval?.id === approvalId,
        );
        if (!part) break;
        const approved = booleanField(chunk, "approved");
        part.state = "approval-responded";
        part.approval = {
          ...part.approval!,
          approved,
          reason: optionalString(chunk.reason),
        };
        part.providerExecuted =
          optionalBoolean(chunk.providerExecuted) ?? part.providerExecuted;
        part.callProviderMetadata =
          providerMetadata(chunk.providerMetadata) ?? part.callProviderMetadata;
        break;
      }
      case "custom":
        parts.push({
          type: "custom",
          kind: stringField(chunk, "kind"),
          providerMetadata: providerMetadata(chunk.providerMetadata),
        });
        break;
      case "source-url":
        parts.push({
          type: "source-url",
          sourceId: stringField(chunk, "sourceId"),
          url: stringField(chunk, "url"),
          title: optionalString(chunk.title),
          providerMetadata: providerMetadata(chunk.providerMetadata),
        });
        break;
      case "source-document":
        parts.push({
          type: "source-document",
          sourceId: stringField(chunk, "sourceId"),
          mediaType: stringField(chunk, "mediaType"),
          title: stringField(chunk, "title"),
          filename: optionalString(chunk.filename),
          providerMetadata: providerMetadata(chunk.providerMetadata),
        });
        break;
      case "file":
        parts.push({
          type: "file",
          mediaType: stringField(chunk, "mediaType"),
          url: stringField(chunk, "url"),
          filename: optionalString(chunk.filename),
          providerMetadata: providerMetadata(chunk.providerMetadata),
        });
        break;
      case "reasoning-file":
        parts.push({
          type: "reasoning-file",
          mediaType: stringField(chunk, "mediaType"),
          url: stringField(chunk, "url"),
          providerMetadata: providerMetadata(chunk.providerMetadata),
        });
        break;
      case "start-step":
        parts.push({ type: "step-start" });
        break;
      case "finish-step":
        activeText.clear();
        activeReasoning.clear();
        break;
      case "start":
      case "finish":
      case "message-metadata":
        if (chunk.messageMetadata != null) {
          metadata = mergeObjects(metadata, chunk.messageMetadata);
        }
        break;
      case "error":
      case "abort":
        break;
      case "steering-message":
        // Saved messages don't include steering messages, so recovery skips
        // them too.
        break;
      default:
        if (chunk.type.startsWith("data-")) {
          if (chunk.transient === true) break;
          const id = optionalString(chunk.id);
          const existingIndex =
            id === undefined
              ? -1
              : parts.findIndex(
                  (part) =>
                    part.type === chunk.type && "id" in part && part.id === id,
                );
          if (existingIndex >= 0) {
            (parts[existingIndex] as PersistedDataPart).data = chunk.data;
          } else {
            parts.push({
              type: chunk.type as `data-${string}`,
              id,
              data: chunk.data,
            });
          }
        }
    }
  }
}

// A call's input text stays on its part until tool-input-available or
// tool-input-error replaces it, even when an approval request comes first.
function partialInputToolPart(
  state: PersistedUIMessageChunkState,
  toolCallId: string,
): PersistedToolPart | undefined {
  for (let i = state.parts.length - 1; i >= 0; i--) {
    const part = state.parts[i];
    if (isToolPart(part) && part.toolCallId === toolCallId) {
      return part.rawInput === undefined ? undefined : part;
    }
  }
  return undefined;
}

export function toolInputText(
  state: PersistedUIMessageChunkState,
  toolCallId: string,
): string {
  return partialInputToolPart(state, toolCallId)?.rawInput ?? "";
}

export function setParsedToolInput(
  state: PersistedUIMessageChunkState,
  toolCallId: string,
  input: unknown,
): void {
  const part = partialInputToolPart(state, toolCallId);
  if (part) part.input = input;
}

export function collectContiguousStreamParts<
  T extends StreamDelta["parts"][number],
>(
  deltas: readonly StreamDelta[],
  fromCursor = 0,
): { parts: T[]; cursor: number } {
  const parts: T[] = [];
  let cursor = fromCursor;
  for (const delta of [...deltas].sort((a, b) => a.start - b.start)) {
    if (delta.parts.length === 0) continue;
    if (cursor !== delta.start) {
      if (cursor >= delta.end) continue;
      if (cursor < delta.start) break;
      throw new Error(
        `Got unexpected delta for stream ${delta.streamId}: delta: ${delta.start} -> ${delta.end} existing cursor: ${cursor}`,
      );
    }
    parts.push(...(delta.parts as T[]));
    cursor = delta.end;
  }
  return { parts, cursor };
}

function missingPart(
  chunkType: string,
  id: string,
  partType: string,
): PersistedUIMessageChunkError {
  return new PersistedUIMessageChunkError(
    `Received ${chunkType} for missing ${partType} part with ID "${id}".`,
  );
}

function chunkRecord(value: unknown): PersistedUIMessageChunkRecord {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new PersistedUIMessageChunkError("Invalid persisted UIMessageChunk");
  }
  const record = value as Record<string, unknown>;
  if (typeof record.type !== "string") {
    throw new PersistedUIMessageChunkError(
      "Persisted UIMessageChunk is missing a type",
    );
  }
  try {
    return decodeToolJsonFields(
      record as PersistedUIMessageChunkRecord,
      toolChunkJsonFields(record.type),
    );
  } catch (error) {
    throw new PersistedUIMessageChunkError((error as Error).message);
  }
}

const supportedChunkTypes = new Set([
  "text-start",
  "text-delta",
  "text-end",
  "reasoning-start",
  "reasoning-delta",
  "reasoning-end",
  "custom",
  "error",
  "tool-input-start",
  "tool-input-delta",
  "tool-input-available",
  "tool-input-error",
  "tool-approval-request",
  "tool-approval-response",
  "tool-output-available",
  "tool-output-error",
  "tool-output-denied",
  "source-url",
  "source-document",
  "file",
  "reasoning-file",
  "start-step",
  "finish-step",
  "start",
  "finish",
  "abort",
  "message-metadata",
  "steering-message",
]);

/** Chunk types the reducer reads. Like the AI SDK, it skips any others. */
export function isSupportedUIMessageChunkType(type: string): boolean {
  return supportedChunkTypes.has(type) || type.startsWith("data-");
}

function stringField(record: Record<string, unknown>, field: string): string {
  const value = record[field];
  if (typeof value !== "string") {
    throw new PersistedUIMessageChunkError(
      `Persisted UIMessageChunk field ${field} must be a string`,
    );
  }
  return value;
}

function booleanField(record: Record<string, unknown>, field: string): boolean {
  const value = record[field];
  if (typeof value !== "boolean") {
    throw new PersistedUIMessageChunkError(
      `Persisted UIMessageChunk field ${field} must be a boolean`,
    );
  }
  return value;
}

function optionalString(value: unknown): string | undefined {
  return typeof value === "string" ? value : undefined;
}

function optionalBoolean(value: unknown): boolean | undefined {
  return typeof value === "boolean" ? value : undefined;
}

function optionalRecord(value: unknown): Record<string, unknown> | undefined {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined;
}

function providerMetadata(value: unknown): ProviderMetadata | undefined {
  return optionalRecord(value) as ProviderMetadata | undefined;
}

/**
 * A tool part's result metadata after a chunk that sets its result. A chunk
 * without metadata keeps the part's own, less any reference to an earlier
 * result's stored value: a stored preliminary result followed by a small
 * final one would otherwise recover as the preliminary value.
 */
function resultMetadata(
  chunk: PersistedUIMessageChunkRecord,
  part: PersistedToolPart,
): ProviderMetadata | undefined {
  const own = providerMetadata(chunk.providerMetadata);
  if (own) return own;
  const earlier = part.resultProviderMetadata;
  const stored = storedChunkOutput(earlier);
  if (stored === undefined) return earlier;
  return stored.metadata as ProviderMetadata | undefined;
}

function isToolPart(part: PersistedUIMessagePart): part is PersistedToolPart {
  return part.type === "dynamic-tool" || part.type.startsWith("tool-");
}

// The AI SDK's merge for message metadata: nested objects merge, and an
// undefined value keeps what was there.
function mergeObjects(base: unknown, overrides: unknown): unknown {
  if (!isPlainObject(base) || !isPlainObject(overrides)) return overrides;
  const merged: Record<string, unknown> = { ...base };
  for (const [key, value] of Object.entries(overrides)) {
    if (value === undefined || unsafeKeys.has(key)) continue;
    merged[key] = mergeObjects(base[key], value);
  }
  return merged;
}

const unsafeKeys = new Set(["__proto__", "constructor", "prototype"]);

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return (
    value !== null &&
    typeof value === "object" &&
    !Array.isArray(value) &&
    !(value instanceof Date) &&
    !(value instanceof RegExp)
  );
}
