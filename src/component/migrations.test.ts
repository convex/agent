/// <reference types="vite/client" />
import { convexTest } from "convex-test";
import { expect, test, vi } from "vitest";
import { api } from "./_generated/api.js";
import schema from "./schema.js";
import { modules } from "./setup.test.js";

test("dropBetaRecords deletes every row 0.7.12-beta.0 left in `records` and releases their files", async () => {
  vi.useFakeTimers();
  const t = convexTest({ schema, modules, transactionLimits: true });
  await t.run(async (ctx) => {
    const fileId = await ctx.db.insert("files", {
      storageId: "storage",
      hash: "hash",
      refcount: 20,
      lastTouchedAt: 0,
    });
    // More bytes than one batch reads. Each row owns the file, as rows
    // written by builds of main after beta.0 can.
    const content = "x".repeat(500_000);
    for (let i = 0; i < 20; i++) {
      await ctx.db.insert(
        "records" as never,
        {
          key: `turn:0:call${i}`,
          step: 0,
          output: null,
          content,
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
