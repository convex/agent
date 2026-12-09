import { convexToJson, jsonToConvex, type JSONValue } from "convex/values";

/**
 * A value as text in Convex's JSON encoding, which keeps bytes, int64s, NaN
 * and the infinities. `convexToJson` refuses a field Convex can't hold, such as
 * one named "$ref", so each value inside an object is encoded on its own. The
 * value's own fields that start with "$" are written with one more "$", so a
 * field of the value never reads back as one of Convex's encoded values.
 */
export function toConvexJsonText(value: unknown): string {
  const text = JSON.stringify(value, (_key, v: unknown) =>
    typeof v === "bigint" || typeof v === "number" || v instanceof ArrayBuffer
      ? convexToJson(v)
      : isObject(v)
        ? renameKeys(v, (key) => (key.startsWith("$") ? `$${key}` : key))
        : v,
  );
  return text ?? "null";
}

export function fromConvexJsonText(text: string): unknown {
  return JSON.parse(text, (_key, v: unknown) =>
    isEncodedValue(v)
      ? jsonToConvex(v)
      : isObject(v)
        ? renameKeys(v, (key) => (key.startsWith("$") ? key.slice(1) : key))
        : v,
  ) as unknown;
}

function isEncodedValue(value: unknown): value is JSONValue {
  if (!isObject(value)) return false;
  const keys = Object.keys(value);
  return (
    keys.length === 1 &&
    (keys[0] === "$integer" || keys[0] === "$bytes" || keys[0] === "$float")
  );
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function renameKeys(
  value: Record<string, unknown>,
  rename: (key: string) => string,
): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(value).map(([key, v]) => [rename(key), v]),
  );
}
