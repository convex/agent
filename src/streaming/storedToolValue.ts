import {
  convexToJson,
  jsonToConvex,
  v,
  type Infer,
  type JSONValue,
} from "convex/values";
import { NAMESPACE } from "./toolJson.js";

type Options = Record<string, Record<string, unknown>>;

/**
 * A tool result too large for its document keeps its value in file storage.
 * Its saved output keeps its `type` with an empty `value`, and the reference
 * in `providerOptions.convexAgent`: the file's URL as `storedValue`, the
 * `files` row that owns it as `storedFileId`, and how the file's text holds
 * the value as `storedEncoding`. An output of type `content` has no options
 * of its own, so each long text part in it holds its own reference. A stream
 * chunk for a stored result carries an empty output, and the reference with
 * the output's type, `storedType`, in its `providerMetadata`.
 *
 * A message saved again with a reference in it counts itself on the file's
 * row, so the file outlives the message it was first saved in.
 */
export type StoredRef = {
  url: string;
  fileId: string;
  encoding: StoredEncoding;
};

/** Where a saved tool value is: in its document, or in file storage. */
export type SavedValue =
  | { kind: "inline" }
  | { kind: "stored"; ref: StoredRef };

/**
 * A string is stored as its text. Anything else is stored as Convex's JSON
 * encoding, which keeps bytes, int64s, NaN and the infinities. `convexToJson`
 * and `jsonToConvex` refuse a field Convex can't hold, such as one named
 * "$ref", so they encode each value inside the object, not the whole of it.
 */
export const vStoredEncoding = v.union(v.literal("text"), v.literal("convex"));
export type StoredEncoding = Infer<typeof vStoredEncoding>;

/** The output types whose `value` can be kept in file storage. */
export type StoredValueType = "text" | "error-text" | "json" | "error-json";

export type StorableOutput = {
  type: StoredValueType;
  value: unknown;
  providerOptions?: unknown;
};

export function isStorableOutput(output: unknown): output is StorableOutput {
  if (!isRecord(output)) return false;
  switch (output.type) {
    case "text":
    case "error-text":
    case "json":
    case "error-json":
      return true;
    default:
      return false;
  }
}

/**
 * The value a stored output of this type shows in place of its own. A UI
 * tool part shows an error as its `errorText`, so a stored error of either
 * type is empty text there, as its streamed chunk is.
 */
export function emptyValue(type: StoredValueType): "" | null {
  switch (type) {
    case "text":
    case "error-text":
    case "error-json":
      return "";
    case "json":
      return null;
  }
}

export function encodeStoredValue(value: unknown): {
  text: string;
  encoding: StoredEncoding;
} {
  if (typeof value === "string") {
    return { text: value, encoding: "text" };
  }
  const text = JSON.stringify(value, (_key, v: unknown) =>
    typeof v === "bigint" || typeof v === "number" || v instanceof ArrayBuffer
      ? convexToJson(v)
      : isRecord(v) && !Array.isArray(v)
        ? renameKeys(v, (key) => (key.startsWith("$") ? `$${key}` : key))
        : v,
  );
  return { text: text ?? "null", encoding: "convex" };
}

export function decodeStoredValue(
  text: string,
  encoding: StoredEncoding,
): unknown {
  switch (encoding) {
    case "text":
      return text;
    case "convex":
      return JSON.parse(text, (_key, v: unknown) =>
        isEncodedValue(v)
          ? jsonToConvex(v)
          : isRecord(v) && !Array.isArray(v)
            ? renameKeys(v, (key) => (key.startsWith("$") ? key.slice(1) : key))
            : v,
      ) as unknown;
  }
}

/** Where the value of a saved output, or of a `content` output's part, is. */
export function savedValueOf(item: unknown): SavedValue {
  const ours = isRecord(item)
    ? (item.providerOptions as Options | undefined)?.[NAMESPACE]
    : undefined;
  return readRef(ours);
}

/** The references to stored values in a tool result's output. */
export function storedRefsOf(output: unknown): StoredRef[] {
  const items =
    isRecord(output) && output.type === "content" && Array.isArray(output.value)
      ? output.value
      : [output];
  const refs: StoredRef[] = [];
  for (const item of items) {
    const saved = savedValueOf(item);
    if (saved.kind === "stored") refs.push(saved.ref);
  }
  return refs;
}

/** Provider options naming a stored value, kept beside the ones given. */
export function optionsWithRef(options: unknown, ref: StoredRef): Options {
  const given = options as Options | undefined;
  return {
    ...given,
    [NAMESPACE]: { ...given?.[NAMESPACE], ...refFields(ref) },
  };
}

/** Provider options without a stored value's reference. */
export function optionsWithoutRef(options: unknown): Options | undefined {
  const given = options as Options | undefined;
  if (given === undefined) return undefined;
  const {
    storedValue: _url,
    storedFileId: _fileId,
    storedEncoding: _encoding,
    storedType: _type,
    ...ours
  } = given[NAMESPACE] ?? {};
  const { [NAMESPACE]: _ours, ...others } = given;
  const kept: Options =
    Object.keys(ours).length > 0 ? { ...others, [NAMESPACE]: ours } : others;
  return Object.keys(kept).length > 0 ? kept : undefined;
}

/**
 * A stream chunk's provider metadata naming the stored value of its result,
 * with the type its saved output has.
 */
export function chunkMetadataWithRef(
  metadata: unknown,
  ref: StoredRef,
  type: StoredValueType,
): Options {
  const given = metadata as Options | undefined;
  return {
    ...given,
    [NAMESPACE]: {
      ...given?.[NAMESPACE],
      ...refFields(ref),
      storedType: type,
    },
  };
}

/**
 * For a stream chunk whose metadata `chunkMetadataWithRef` wrote, the output
 * its result is saved as, and the metadata without the reference.
 */
export function storedChunkOutput(metadata: unknown):
  | {
      output: StorableOutput;
      metadata: Options | undefined;
    }
  | undefined {
  const ours = (metadata as Options | undefined)?.[NAMESPACE];
  if (ours === undefined) return undefined;
  const saved = readRef(ours);
  if (saved.kind === "inline") return undefined;
  const type = ours.storedType as StoredValueType;
  return {
    output: {
      type,
      value: emptyValue(type),
      providerOptions: optionsWithRef(undefined, saved.ref),
    },
    metadata: optionsWithoutRef(metadata),
  };
}

/**
 * A tool message's content as the rows a step saves. A message with several
 * results saves each in a row of its own, after a row of its other parts, so
 * a step's results together are not held to the 1 MiB of one row.
 */
export function toolRows<P extends { type: string }>(content: P[]): P[][] {
  const results = content.filter((part) => part.type === "tool-result");
  if (results.length <= 1) return [content];
  const others = content.filter((part) => part.type !== "tool-result");
  const resultRows = results.map((result) => [result]);
  return others.length > 0 ? [others, ...resultRows] : resultRows;
}

function refFields(ref: StoredRef) {
  return {
    storedValue: ref.url,
    storedFileId: ref.fileId,
    storedEncoding: ref.encoding,
  };
}

function readRef(ours: Record<string, unknown> | undefined): SavedValue {
  const url = ours?.storedValue;
  const fileId = ours?.storedFileId;
  const encoding = ours?.storedEncoding;
  if (
    typeof url !== "string" ||
    typeof fileId !== "string" ||
    !isStoredEncoding(encoding)
  ) {
    return { kind: "inline" };
  }
  return { kind: "stored", ref: { url, fileId, encoding } };
}

function isStoredEncoding(value: unknown): value is StoredEncoding {
  return value === "text" || value === "convex";
}

/**
 * The value's own fields that start with "$" are written with one more "$",
 * so a field of the value never reads back as one of Convex's encoded values.
 */
function isEncodedValue(value: unknown): value is JSONValue {
  if (!isRecord(value) || Array.isArray(value)) return false;
  const keys = Object.keys(value);
  return (
    keys.length === 1 &&
    (keys[0] === "$integer" || keys[0] === "$bytes" || keys[0] === "$float")
  );
}

function renameKeys(
  value: Record<string, unknown>,
  rename: (key: string) => string,
): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(value).map(([key, v]) => [rename(key), v]),
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}
