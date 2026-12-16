import type { UIMessageChunk } from "ai";
import { MAX_FILE_SIZE, storeFile } from "./client/files.js";
import type { ActionCtx, AgentComponent, MutationCtx } from "./client/types.js";
import { guessMimeType } from "./mapping.js";
import { convexValueSize, MAX_INLINE_BYTES } from "../streaming/valueSize.js";

export type MaterializedFileRef = { url: string; fileId: string };

/**
 * What a document still keeps inline of its files' data and its tool results'
 * values, and what its step's one save still keeps inline across all of its
 * documents.
 */
export type InlineBudget = { bytes: number; step?: { bytes: number } };

export const inlineBudget = (step?: { bytes: number }): InlineBudget => ({
  bytes: MAX_INLINE_BYTES,
  ...(step ? { step } : {}),
});

/**
 * Whether a value of `size` bytes stays inline: it does when it fits what its
 * document's budget and its step's budget have left, and it is then counted
 * against both. It checks and counts in one synchronous step, so parts
 * serialized concurrently each see what the others kept.
 */
export function keepInline(budget: InlineBudget, size: number): boolean {
  if (size > budget.bytes || (budget.step && size > budget.step.bytes)) {
    return false;
  }
  budget.bytes -= size;
  if (budget.step) budget.step.bytes -= size;
  return true;
}

/**
 * Replaces oversized inline files in persisted UI chunks with storage URLs.
 * Recovery uses the accompanying URL-to-file ownership references to attach
 * the stored files to the durable messages it creates.
 */
export async function materializeUIMessageChunkFiles(
  ctx: ActionCtx,
  component: AgentComponent,
  parts: readonly UIMessageChunk[],
): Promise<{ parts: UIMessageChunk[]; fileRefs: MaterializedFileRef[] }> {
  const fileRefs: MaterializedFileRef[] = [];
  const budget = inlineBudget();
  const materialized = await Promise.all(
    parts.map(async (part): Promise<UIMessageChunk> => {
      if (part.type === "tool-output-available") {
        const result = await materializeCanonicalToolResultContentFiles(
          ctx,
          component,
          part.output,
          budget,
        );
        fileRefs.push(...result.fileRefs);
        return { ...part, output: result.output };
      }
      if (part.type !== "file" && part.type !== "reasoning-file") {
        return { ...part };
      }
      const file = await materializeInlineFile(
        ctx,
        component,
        part.url,
        part.mediaType,
        budget,
      );
      if (!file) {
        return { ...part };
      }
      fileRefs.push({ url: file.url, fileId: file.fileId });
      return { ...part, url: file.url };
    }),
  );
  return { parts: materialized, fileRefs };
}

/**
 * Materializes files in the AI SDK's canonical tool-result content output.
 * Other tool outputs are application-defined and intentionally remain opaque.
 */
export async function materializeCanonicalToolResultContentFiles(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  output: unknown,
  budget: InlineBudget,
): Promise<{ output: unknown; fileRefs: MaterializedFileRef[] }> {
  if (!isCanonicalToolResultContent(output)) {
    return { output, fileRefs: [] };
  }
  const fileRefs: MaterializedFileRef[] = [];
  const value = await Promise.all(
    output.value.map(async (part): Promise<unknown> => {
      if (isDeprecatedInlineFile(part)) {
        const file = await materializeInlineFile(
          ctx,
          component,
          part.data,
          part.mediaType,
          budget,
          typeof part.filename === "string" ? part.filename : undefined,
        );
        if (!file) return part;
        fileRefs.push({ url: file.url, fileId: file.fileId });
        const { type: _, data: __, ...rest } = part;
        return { ...rest, type: "file", data: { type: "url", url: file.url } };
      }
      if (!isCanonicalToolResultFile(part)) return part;
      const file = await materializeInlineFile(
        ctx,
        component,
        part.data.type === "url"
          ? part.data.url
          : part.data.type === "data"
            ? part.data.data
            : new TextEncoder().encode(part.data.text),
        part.mediaType,
        budget,
        part.filename,
      );
      if (!file) return part;
      fileRefs.push({ url: file.url, fileId: file.fileId });
      return {
        ...part,
        data: { type: "url", url: file.url },
      };
    }),
  );
  return { output: { ...output, value }, fileRefs };
}

/**
 * A file's inline data in file storage, if its document can't keep it: past
 * 64 KiB, or past what the document has left inline. A mutation can't store
 * a file, so there it stays inline, as only the document's size limits it.
 */
export async function materializeInlineFile(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  data: unknown,
  mediaType: string,
  budget: InlineBudget,
  filename?: string,
) {
  const bytes = bytesToStore(ctx, data, budget);
  const declared =
    typeof data === "string" && data.startsWith("data:")
      ? data.slice(5, data.search(/[;,]/))
      : "";
  return (
    bytes && storeBytes(ctx, component, bytes, mediaType || declared, filename)
  );
}

/**
 * The bytes of a file's inline data its document can't keep, as
 * materializeInlineFile decides, or undefined after counting what it keeps.
 */
export function bytesToStore(
  ctx: ActionCtx | MutationCtx,
  data: unknown,
  budget: InlineBudget,
) {
  if (!("runAction" in ctx && "storage" in ctx)) return undefined;
  const bytes = decodeInlineFileData(data);
  if (!bytes) return undefined;
  if (
    bytes.byteLength <= MAX_FILE_SIZE &&
    keepInline(budget, convexValueSize(data))
  ) {
    return undefined;
  }
  return bytes;
}

export async function storeBytes(
  ctx: ActionCtx | MutationCtx,
  component: AgentComponent,
  bytes: Uint8Array,
  mediaType: string,
  filename?: string,
) {
  const blobBytes = bytes.buffer.slice(
    bytes.byteOffset,
    bytes.byteOffset + bytes.byteLength,
  ) as ArrayBuffer;
  const { file } = await storeFile(
    ctx,
    component,
    new Blob([blobBytes], { type: mediaType || guessMimeType(blobBytes) }),
    filename ? { filename } : {},
  );
  return file;
}

function isCanonicalToolResultContent(
  value: unknown,
): value is { type: "content"; value: unknown[] } {
  return (
    isRecord(value) && value.type === "content" && Array.isArray(value.value)
  );
}

function isCanonicalToolResultFile(value: unknown): value is {
  type: "file";
  data:
    | { type: "url"; url: string }
    | { type: "data"; data: unknown }
    | { type: "text"; text: string };
  mediaType: string;
  filename?: string;
} {
  return (
    isRecord(value) &&
    value.type === "file" &&
    typeof value.mediaType === "string" &&
    isRecord(value.data) &&
    ((value.data.type === "url" && typeof value.data.url === "string") ||
      value.data.type === "data" ||
      (value.data.type === "text" && typeof value.data.text === "string"))
  );
}

/**
 * A `media`, `file-data` or `image-data` part of a tool result's content: the
 * AI SDK deprecates each for a `file` part, and still accepts them. Its base64
 * `data` is stored as a `file` part's is, and the part saved as a `file` part
 * with the stored file's URL.
 */
function isDeprecatedInlineFile(
  value: unknown,
): value is Record<string, unknown> & { data: string; mediaType: string } {
  return (
    isRecord(value) &&
    (value.type === "media" ||
      value.type === "file-data" ||
      value.type === "image-data") &&
    typeof value.data === "string" &&
    typeof value.mediaType === "string"
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function decodeInlineFileData(value: unknown): Uint8Array | undefined {
  if (typeof value === "string") {
    if (!value.startsWith("data:")) {
      // Remote and already-stored files are references, not inline payloads.
      if (/^[a-z][a-z0-9+.-]*:/i.test(value)) return undefined;
      return decodeBase64(value);
    }
    const separator = value.indexOf(",");
    if (separator === -1) return undefined;
    const metadata = value.slice(5, separator);
    const payload = value.slice(separator + 1);
    try {
      return metadata.includes(";base64")
        ? decodeBase64(payload)
        : new TextEncoder().encode(decodeURIComponent(payload));
    } catch {
      return undefined;
    }
  }
  if (value instanceof Uint8Array) return value;
  if (value instanceof ArrayBuffer) return new Uint8Array(value);
  return undefined;
}

function decodeBase64(value: string): Uint8Array | undefined {
  try {
    const binary = atob(value.replace(/-/g, "+").replace(/_/g, "/"));
    return Uint8Array.from(binary, (character) => character.charCodeAt(0));
  } catch {
    return undefined;
  }
}
