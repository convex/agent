import type { GenericDatabaseWriter, GenericDataModel } from "convex/server";
import { v } from "convex/values";
import { internal } from "./_generated/api.js";
import type { Id } from "./_generated/dataModel.js";
import { internalMutation, mutation } from "./_generated/server.js";
import { changeRefcount } from "./files.js";

const BATCH = 50;

/**
 * Deletes the rows 0.7.12-beta.0 left in its `records` table, a batch per
 * transaction, releasing the files each row owned. The table is no longer in
 * the schema, so nothing else reads or deletes these rows, and a file a row
 * owned would keep its refcount and never be vacuumed. Run it once after
 * upgrading: see MIGRATION.md.
 */
export const dropBetaRecords = mutation({
  args: {},
  returns: v.null(),
  handler: async (ctx) => {
    await ctx.scheduler.runAfter(0, internal.migrations.dropBetaRecordsBatch);
    return null;
  },
});

export const dropBetaRecordsBatch = internalMutation({
  args: {},
  returns: v.null(),
  handler: async (ctx) => {
    // `records` is not in schema.ts, so the typed `ctx.db` has no such table.
    const db = ctx.db as unknown as GenericDatabaseWriter<GenericDataModel>;
    const rows = await db.query("records").take(BATCH);
    // One at a time: rows of one step share their files' refcounts.
    for (const row of rows) {
      const fileIds = (row.fileIds ?? []) as Id<"files">[];
      await changeRefcount(ctx, fileIds, []);
      await db.delete("records", row._id as never);
    }
    if (rows.length === BATCH) {
      await ctx.scheduler.runAfter(0, internal.migrations.dropBetaRecordsBatch);
    }
    return null;
  },
});
