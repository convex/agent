/**
 * The bytes Convex counts for a value toward a document's 1 MiB, as
 * convex/values size.js computes them: 9 for a number or bigint, a string's
 * UTF-8 bytes plus 2, and each object field's key and value. JSON text
 * undercounts this: `0` is one character and 9 bytes. `convexValueSize` in
 * component/streams.ts is the same sum for a transaction's reads; this copy
 * is for client code, which can't import the component.
 */
export function convexValueSize(value: unknown): number {
  if (value === undefined) return 0;
  if (value === null || typeof value === "boolean") return 1;
  if (typeof value === "number" || typeof value === "bigint") return 9;
  if (typeof value === "string") return 2 + utf8Length(value);
  if (value instanceof ArrayBuffer) return 2 + value.byteLength;
  if (ArrayBuffer.isView(value)) return 2 + value.byteLength;
  if (Array.isArray(value)) {
    return value.reduce<number>((size, v) => size + convexValueSize(v), 2);
  }
  if (typeof value !== "object") return 0;
  let size = 2;
  for (const [key, v] of Object.entries(value)) {
    if (v !== undefined) size += utf8Length(key) + 1 + convexValueSize(v);
  }
  return size;
}

const encoder = new TextEncoder();

function utf8Length(text: string): number {
  return encoder.encode(text).length;
}
