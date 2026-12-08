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

/** The text of an output's value that goes to file storage. */
export function storedText(output: Output & { type: StoredValueType }) {
  return output.type === "text" || output.type === "error-text"
    ? String(output.value)
    : toolValueJson(output.value);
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
  url: string,
): T {
  const options = (output.providerOptions ?? {}) as Options;
  return {
    ...output,
    value: emptyValue(output.type),
    providerOptions: {
      ...options,
      [NAMESPACE]: { ...options[NAMESPACE], storedValue: url },
    },
  };
}

/** The output with the value read from its file, and no reference to it. */
export function withLoadedValue<T extends Output>(output: T, text: string): T {
  const { providerOptions, ...bare } = output;
  const { [NAMESPACE]: ours = {}, ...rest } = (providerOptions ??
    {}) as Options;
  const { storedValue: _, ...kept } = ours;
  const options = {
    ...rest,
    ...(Object.keys(kept).length ? { [NAMESPACE]: kept } : {}),
  };
  const isText = output.type === "text" || output.type === "error-text";
  return {
    ...bare,
    value: isText ? text : JSON.parse(text),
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
  url: string,
): Options {
  return {
    ...metadata,
    [NAMESPACE]: {
      ...metadata?.[NAMESPACE],
      storedValue: url,
      storedType: type,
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
  const { storedValue: _, storedType: __, ...kept } = ours!;
  const { [NAMESPACE]: ___, ...rest } = metadata!;
  const left = {
    ...rest,
    ...(Object.keys(kept).length ? { [NAMESPACE]: kept } : {}),
  };
  return {
    output: withStoredValue(
      { type: type as StoredValueType, value: null },
      url,
    ),
    metadata: Object.keys(left).length ? left : undefined,
  };
}
