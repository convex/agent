import { test, vi } from "vitest";
import { defineTestApp } from "convex-test";
import { TransactionMetricsTracker } from "convex-test/dist/transactionMetrics.js";
import { defineSchema } from "convex/server";
import componentTest from "../../test.js";

/**
 * A test app with the agent component registered as `agent`.
 * Tests that need their own functions can call `app.defineModules`.
 */
export const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
export const components = app.components;

/** Create a fresh test instance with no app functions defined. */
export const initConvexTest = app.defineModules({}).createTest;

/**
 * Fails a write of a document over 1 MiB, as a deployment does: convex-test
 * doesn't. Every insert, patch and replace reports its document's size here.
 * Restored by `vi.restoreAllMocks()`.
 */
export function limitDocumentSize() {
  const track = TransactionMetricsTracker.prototype.trackWrite;
  vi.spyOn(
    TransactionMetricsTracker.prototype,
    "trackWrite",
  ).mockImplementation(function (
    this: TransactionMetricsTracker,
    size: number,
  ) {
    if (size > 1 << 20) {
      throw new Error(`Document is too large (${size} bytes > 1 MiB)`);
    }
    return track.call(this, size);
  });
}

test("setup", () => {});
