import type { Doc, Id } from "./_generated/dataModel.js";
import type { MutationCtx } from "./_generated/server.js";
import { getInScope } from "./streams.js";

// The only durable code plain entry points load. It reads nothing for plain
// data: a stamp is a field of a doc the caller already read, and the index
// ranges it reads are empty without turns.

/**
 * A plain begin, delete or restart never ends, by position, a row of a
 * turn that is not over. A missing turn reads as over.
 */
export async function heldFrom(
  ctx: MutationCtx,
  row: Doc<"messages">,
): Promise<Doc<"turns"> | null> {
  if (!row.turnId) return null;
  const turn = await getInScope(ctx, "turns", row.turnId, {
    threadId: row.threadId,
  });
  return turn !== null && turn.status !== "ended" ? turn : null;
}

/**
 * The turns a delete may end, from what it read already: the turns of
 * the turn rows it deleted, and the turns whose prompt it deleted.
 */
export function turnsTouchedBy(
  deleted: Doc<"messages">[],
  open: Doc<"turns">[],
) {
  const ids = new Set(deleted.map((row) => row._id));
  const touched: {
    threadId: Id<"threads">;
    turnId: Id<"turns">;
    step?: number;
    pending?: boolean;
  }[] = [];
  for (const row of deleted) {
    if (row.turnId && row.step !== undefined) {
      touched.push({
        threadId: row.threadId,
        turnId: row.turnId,
        step: row.step,
        pending: row.status === "pending",
      });
    }
  }
  for (const turn of open) {
    if (ids.has(turn.promptMessageId)) {
      touched.push({ threadId: turn.threadId, turnId: turn._id });
    }
  }
  return touched;
}

/**
 * Where a turn row's ending is reported: the turn's hook, if it has one. And
 * the attempt whose generation had begun when it ended: a recovery after a
 * later attempt's begin, which reopens the row, skips it.
 */
export async function endingOf(ctx: MutationCtx, row: Doc<"messages">) {
  const turn = row.turnId
    ? await getInScope(ctx, "turns", row.turnId, { threadId: row.threadId })
    : null;
  return {
    hook: turn
      ? (turn.outcome?.onSaveMessages ?? turn.onSaveMessages)
      : undefined,
    begun: turn?.used,
  };
}

/** A later attempt's generation began on the row's turn, and reopened it. */
export async function reopenedSince(
  ctx: MutationCtx,
  row: Doc<"messages">,
  begun: number,
) {
  const turn = row.turnId
    ? await getInScope(ctx, "turns", row.turnId, { threadId: row.threadId })
    : null;
  return turn !== null && turn.used !== begun;
}
