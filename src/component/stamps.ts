import type { Doc, Id } from "./_generated/dataModel.js";
import type { MutationCtx, QueryCtx } from "./_generated/server.js";
import { getInScope } from "./streams.js";

// Turn reads the plain paths share. They read nothing for plain data: a stamp
// is a field of a doc the caller already read, and the index ranges they read
// are empty without turns.

/** A turn row's turn, read in the row's thread. A missing turn reads as null. */
export async function turnOfRow(ctx: QueryCtx, row: Doc<"messages">) {
  return row.turnId
    ? await getInScope(ctx, "turns", row.turnId, { threadId: row.threadId })
    : null;
}

/**
 * A plain begin, delete or restart never ends, by position, a row of a
 * turn that is not over. A missing turn reads as over.
 */
export async function heldFrom(ctx: MutationCtx, row: Doc<"messages">) {
  const turn = await turnOfRow(ctx, row);
  return turn?.state.kind !== "ended" ? turn : null;
}

/** The turns a message began, as their prompt or their continuation's anchor. */
export async function turnsAt(ctx: QueryCtx, messageId: Id<"messages">) {
  const prompted = await ctx.db
    .query("turns")
    .withIndex("promptMessageId_state", (q) =>
      q.eq("promptMessageId", messageId),
    )
    .collect();
  const anchored = await ctx.db
    .query("turns")
    .withIndex("anchorMessageId_state", (q) =>
      q.eq("anchorMessageId", messageId),
    )
    .collect();
  return [...prompted, ...anchored];
}

/** Cancels a turn's job if it is still queued. Returns the job. */
export async function cancelQueued(
  ctx: MutationCtx,
  jobId: Id<"_scheduled_functions"> | undefined,
) {
  const job = jobId
    ? await ctx.db.system.get("_scheduled_functions", jobId)
    : null;
  if (job?.state.kind === "pending") await ctx.scheduler.cancel(job._id);
  return job;
}
