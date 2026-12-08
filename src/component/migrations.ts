import type { GenericDatabaseWriter, GenericDataModel } from "convex/server";
import { v } from "convex/values";
import { internal } from "./_generated/api.js";
import type { Id } from "./_generated/dataModel.js";
import { internalMutation, mutation } from "./_generated/server.js";
import { changeRefcount } from "./files.js";
import { convexValueSize } from "./streams.js";

// What one batch reads: beta rows held a mutation's output and its step's
// content, up to 1 MiB each, and a transaction reads at most 16 MiB.
const BATCH_BYTES = 4 * 1024 * 1024;

/**
 * Deletes the rows 0.7.12-beta.0 left in its `records` table, a batch per
 * transaction. The table is no longer in the schema, so nothing else reads
 * or deletes these rows. Rows from the published beta.0 own no files. Rows
 * from builds of main after it can, and their files are released here: the
 * component vacuums a file only when no row owns it. Run it once after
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
    let bytes = 0;
    // One at a time: rows of one step share their files' refcounts.
    for await (const row of db.query("records")) {
      await changeRefcount(ctx, (row.fileIds ?? []) as Id<"files">[], []);
      await db.delete("records", row._id as never);
      bytes += convexValueSize(row);
      if (bytes < BATCH_BYTES) continue;
      await ctx.scheduler.runAfter(0, internal.migrations.dropBetaRecordsBatch);
      break;
    }
    return null;
  },
});
