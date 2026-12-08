/// <reference types="vite/client" />
import { convexTest } from "convex-test";
import { expect, test, vi } from "vitest";
import { api } from "./_generated/api.js";
import schema from "./schema.js";
import { modules } from "./setup.test.js";

test("dropBetaRecords deletes every row 0.7.12-beta.0 left in `records` and releases their files", async () => {
  vi.useFakeTimers();
  const t = convexTest(schema, modules);
  await t.run(async (ctx) => {
    const fileId = await ctx.db.insert("files", {
      storageId: "storage",
      hash: "hash",
      refcount: 120,
      lastTouchedAt: 0,
    });
    // More rows than one batch deletes. Each owns the file, as each of a
    // step's records did.
    for (let i = 0; i < 120; i++) {
      await ctx.db.insert(
        "records" as never,
        {
          key: `turn:0:call${i}`,
          step: 0,
          output: null,
          contentParts: 0,
          fileIds: [fileId],
        } as never,
      );
    }
  });
  await t.mutation(api.migrations.dropBetaRecords, {});
  await t.finishAllScheduledFunctions(vi.runAllTimers);
  vi.useRealTimers();
  expect(
    await t.run(async (ctx) => ({
      records: (await ctx.db.query("records" as never).collect()).length,
      refcount: (await ctx.db.query("files").first())!.refcount,
    })),
  ).toEqual({ records: 0, refcount: 0 });
});
