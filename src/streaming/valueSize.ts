/**
 * A document keeps at most this many bytes of files and tool result values
 * inline, so with the rest of it the document stays well under Convex's
 * 1 MiB. What doesn't fit goes to file storage.
 */
export const MAX_INLINE_BYTES = 512 * 1024;

/**
 * A step saves all its messages in one mutation, and Convex lets one mutation
 * write 16 MiB (the figure convex-test's DEFAULT_TRANSACTION_LIMITS enforces
 * as `bytesWritten`). A step's messages keep at most a quarter of that inline
 * in all.
 */
export const MAX_STEP_INLINE_BYTES = 4 * 1024 * 1024;

/**
 * A streamed step's tool results keep at most this inline across its deltas.
 * A delta can hold the end of one step and the start of the next, and up to
 * MAX_INLINE_BYTES of files besides. A stream that never saves recovers its
 * provider-executed results into one assistant message.
 */
export const MAX_STREAMED_STEP_RESULT_BYTES = 128 * 1024;

/**
 * One stream delta keeps at most this of tool results inline, whatever steps
 * its parts belong to: twice a step's share, for the end of one step and the
 * start of the next. With MAX_INLINE_BYTES of files the delta's document
 * stays under 1 MiB even when one write holds many short steps.
 */
export const MAX_STREAMED_DELTA_RESULT_BYTES =
  2 * MAX_STREAMED_STEP_RESULT_BYTES;

/**
 * A mutation tool's recorded output over this goes to file storage: a record
 * also holds its step's model content, and a thread's deletion reads every
 * record of a turn.
 */
export const MAX_RECORD_INLINE_BYTES = 32 * 1024;

/**
 * The bytes Convex counts for a value toward a document's 1 MiB, as
 * convex/values size.js computes them: 9 for a number or bigint, a string's
 * UTF-8 bytes plus 2, and each object field's key and value. JSON text
 * undercounts this: `0` is one character and 9 bytes. `getConvexSize` in
 * convex/values throws on a value Convex can't hold, such as a tool result
 * with a field named "$ref", which this still sizes.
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
