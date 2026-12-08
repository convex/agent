import { convexToJson, jsonToConvex, type Value } from "convex/values";
import { NAMESPACE } from "./toolJson.js";

type Options = Record<string, Record<string, unknown>>;
type Output = Record<string, unknown> & { type: string };

/**
 * A tool result too large for a document keeps its value in file storage.
 * Its saved output keeps its `type` with an empty `value`, and the file's URL
 * in `providerOptions.convexAgent.storedValue`. `storeLargeToolOutput` in
 * vercel/mapping.ts writes this form and `loadStoredToolOutputs` there reads
 * it back. A stream chunk for the same result carries an empty output and the
 * URL in its `providerMetadata`, as `storedChunkMetadata` writes it. An output
 * of type `content` has no options of its own, so each long text part in it
 * is stored the same way, with the reference in that part's providerOptions.
 *
 * The file holds the value's JSON text. A value with bytes, an int64, NaN or
 * an infinity has no plain JSON form, so `storedText` writes that one in
 * Convex's JSON encoding (`convexToJson`) and the reference says so with
 * `storedEncoding: "convex"`. A reference without it names a plain JSON file.
 *
 * The reference also names the `files` row that owns the file, as
 * `storedFileId`. A message saved again with the reference in it, such as one
 * an app copies to another thread, gets that row in its `fileIds` from
 * `storeLargeToolOutput`, so the file outlives the message it was first saved
 * in. A reference written before this has no `storedFileId`.
 */
export type StoredValueType = "text" | "error-text" | "json" | "error-json";

const STORED_TYPES: readonly string[] = [
  "text",
  "error-text",
  "json",
  "error-json",
];

export function isStorableOutput(
  output: unknown,
): output is Output & { type: StoredValueType } {
  return (
    typeof output === "object" &&
    output !== null &&
    STORED_TYPES.includes((output as Output).type)
  );
}

/** The value a stored output of this type shows in place of its own. */
export function emptyValue(type: StoredValueType) {
  return type === "text" || type === "error-text" ? "" : null;
}

/**
 * JSON text for sizing or storing a tool value. A Convex value can hold a
 * bigint, which `JSON.stringify` throws on, so one is written as a number
 * when it is a safe integer and as its decimal text otherwise.
 */
export function toolValueJson(value: unknown): string {
  return (
    JSON.stringify(value, (_key, item: unknown) =>
      typeof item !== "bigint"
        ? item
        : item >= BigInt(Number.MIN_SAFE_INTEGER) &&
            item <= BigInt(Number.MAX_SAFE_INTEGER)
          ? Number(item)
          : item.toString(),
    ) ?? "null"
  );
}

/** How a stored file's text encodes its value, when it isn't plain JSON. */
export type StoredEncoding = "convex";

/**
 * Whether a value holds something plain JSON text changes: an ArrayBuffer
 * becomes `{}`, NaN and the infinities become null, -0 becomes 0, and a
 * bigint has no JSON form at all.
 */
function holdsConvexOnlyValue(value: unknown): boolean {
  if (typeof value === "bigint" || value instanceof ArrayBuffer) return true;
  if (typeof value === "number") {
    return !Number.isFinite(value) || Object.is(value, -0);
  }
  if (typeof value !== "object" || value === null) return false;
  const items = Array.isArray(value) ? value : Object.values(value);
  return items.some(holdsConvexOnlyValue);
}

/**
 * The text of an output's value that goes to file storage, and its encoding
 * when that isn't plain JSON. `convexToJson` throws on a value Convex can't
 * hold, such as one with a field named "$ref". That value is written as
 * plain JSON, as `encodeToolJsonFields` in toolJson.ts saves it inline.
 */
export function storedText(output: Output & { type: StoredValueType }): {
  text: string;
  encoding?: StoredEncoding;
} {
  if (output.type === "text" || output.type === "error-text") {
    return { text: String(output.value) };
  }
  if (holdsConvexOnlyValue(output.value)) {
    try {
      return {
        text: JSON.stringify(convexToJson(output.value as Value)),
        encoding: "convex",
      };
    } catch {
      // Falls through to plain JSON.
    }
  }
  return { text: toolValueJson(output.value) };
}

/** The encoding of an output's stored value, if `storedText` gave it one. */
export function storedEncoding(output: unknown): StoredEncoding | undefined {
  const options = (output as { providerOptions?: Options } | null | undefined)
    ?.providerOptions;
  return options?.[NAMESPACE]?.storedEncoding === "convex"
    ? "convex"
    : undefined;
}

/** What a reference to a stored value holds. */
export type StoredRef = {
  url: string;
  fileId?: string;
  encoding?: StoredEncoding;
};

/** The file that owns an output's stored value, if its reference names it. */
export function storedFileRef(
  output: unknown,
): { url: string; fileId: string } | undefined {
  const options = (output as { providerOptions?: Options } | null | undefined)
    ?.providerOptions;
  const url = options?.[NAMESPACE]?.storedValue;
  const fileId = options?.[NAMESPACE]?.storedFileId;
  return typeof url === "string" && typeof fileId === "string"
    ? { url, fileId }
    : undefined;
}

/** The URL of an output's stored value, if its value is in file storage. */
export function storedValueUrl(output: unknown): string | undefined {
  const options = (output as { providerOptions?: Options } | null | undefined)
    ?.providerOptions;
  const url = options?.[NAMESPACE]?.storedValue;
  return typeof url === "string" ? url : undefined;
}

/** The output with an empty value and the URL of the file that holds it. */
export function withStoredValue<T extends Output & { type: StoredValueType }>(
  output: T,
  { url, fileId, encoding }: StoredRef,
): T {
  const options = (output.providerOptions ?? {}) as Options;
  return {
    ...output,
    value: emptyValue(output.type),
    providerOptions: {
      ...options,
      [NAMESPACE]: {
        ...options[NAMESPACE],
        storedValue: url,
        ...(fileId ? { storedFileId: fileId } : {}),
        ...(encoding ? { storedEncoding: encoding } : {}),
      },
    },
  };
}

/** The output with the value read from its file, and no reference to it. */
export function withLoadedValue<T extends Output>(output: T, text: string): T {
  const { providerOptions, ...bare } = output;
  const { [NAMESPACE]: ours = {}, ...rest } = (providerOptions ??
    {}) as Options;
  const {
    storedValue: _,
    storedFileId: __,
    storedEncoding: encoding,
    ...kept
  } = ours;
  const options = {
    ...rest,
    ...(Object.keys(kept).length ? { [NAMESPACE]: kept } : {}),
  };
  const isText = output.type === "text" || output.type === "error-text";
  return {
    ...bare,
    value: isText
      ? text
      : encoding === "convex"
        ? jsonToConvex(JSON.parse(text))
        : JSON.parse(text),
    ...(Object.keys(options).length ? { providerOptions: options } : {}),
  } as unknown as T;
}

/**
 * A stream chunk's provider metadata naming the file that holds its tool
 * result, with the output type the result is saved as. The chunk's own
 * `output` is the empty value, so a delta stays small.
 */
export function storedChunkMetadata(
  metadata: Options | undefined,
  type: StoredValueType,
  { url, fileId, encoding }: StoredRef,
): Options {
  return {
    ...metadata,
    [NAMESPACE]: {
      ...metadata?.[NAMESPACE],
      storedValue: url,
      storedType: type,
      ...(fileId ? { storedFileId: fileId } : {}),
      ...(encoding ? { storedEncoding: encoding } : {}),
    },
  };
}

/**
 * Reads what `storedChunkMetadata` wrote: the saved output for the chunk's
 * result, and the chunk's metadata without the reference.
 */
export function storedChunkOutput(metadata: Options | undefined):
  | {
      output: Output & { type: StoredValueType };
      metadata: Options | undefined;
    }
  | undefined {
  const ours = metadata?.[NAMESPACE];
  const url = ours?.storedValue;
  const type = ours?.storedType;
  if (typeof url !== "string" || !STORED_TYPES.includes(type as string)) {
    return undefined;
  }
  const {
    storedValue: _,
    storedType: __,
    storedFileId: fileId,
    storedEncoding: encoding,
    ...kept
  } = ours!;
  const { [NAMESPACE]: ___, ...rest } = metadata!;
  const left = {
    ...rest,
    ...(Object.keys(kept).length ? { [NAMESPACE]: kept } : {}),
  };
  return {
    output: withStoredValue(
      { type: type as StoredValueType, value: null },
      {
        url,
        ...(typeof fileId === "string" ? { fileId } : {}),
        ...(encoding === "convex" ? { encoding } : {}),
      },
    ),
    metadata: Object.keys(left).length ? left : undefined,
  };
}
