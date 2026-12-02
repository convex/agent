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
 * the turn rows it deleted, and the turns whose prompt or anchor it deleted.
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
    messageId?: Id<"messages">;
  }[] = [];
  for (const row of deleted) {
    if (row.turnId && row.step !== undefined) {
      touched.push({
        threadId: row.threadId,
        turnId: row.turnId,
        step: row.step,
        pending: row.status === "pending",
        messageId: row._id,
      });
    }
  }
  for (const turn of open) {
    if (
      ids.has(turn.promptMessageId) ||
      (turn.anchorMessageId && ids.has(turn.anchorMessageId))
    ) {
      touched.push({ threadId: turn.threadId, turnId: turn._id });
    }
  }
  return touched;
}

/**
 * The saved message that asks for a tool approval, which its turn waits on.
 * A client tool's call asks for nothing: its step ends the turn. A
 * provider-executed call's approval is the provider's.
 */
export function approvalRequestOf(
  saved: { _id: string; message?: { content: unknown } }[],
) {
  type Part = { type: string; toolCallId?: string; providerExecuted?: boolean };
  return saved.find((m) => {
    const parts = Array.isArray(m.message?.content)
      ? (m.message.content as Part[])
      : [];
    const provider = new Set(
      parts
        .filter((p) => p.type === "tool-call" && p.providerExecuted)
        .map((p) => p.toolCallId),
    );
    return parts.some(
      (p) => p.type === "tool-approval-request" && !provider.has(p.toolCallId),
    );
  })?._id as Id<"messages"> | undefined;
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

type Message = { message: { role: string; content: unknown } };

/**
 * The row at a decision's or tool output's order that asked for those
 * approvals or made those calls, found as search.ts's approvalContinuation
 * finds it: the last assistant row before the prompt that has them. Its turn
 * and step are where the approved calls record, whether or not the decision
 * row carries them (respond saves a decision plain once its request's turn
 * no longer waits).
 */
export function requestOf(rows: Doc<"messages">[], prompt: Doc<"messages">) {
  type Part = {
    type: string;
    approvalId?: string;
    toolCallId?: string;
  };
  const partsOf = (row: Doc<"messages">) =>
    Array.isArray(row.message?.content) ? (row.message.content as Part[]) : [];
  if (prompt.message?.role !== "tool") return undefined;
  const answered = new Set(
    partsOf(prompt).flatMap((p) =>
      p.type === "tool-approval-response" ? [p.approvalId] : [],
    ),
  );
  const outputs = new Set(
    partsOf(prompt).flatMap((p) =>
      p.type === "tool-result" ? [p.toolCallId] : [],
    ),
  );
  return rows
    .filter(
      (row) =>
        row.stepOrder < prompt.stepOrder &&
        row.message?.role === "assistant" &&
        partsOf(row).some(
          (p) =>
            (p.type === "tool-approval-request" &&
              answered.has(p.approvalId)) ||
            (p.type === "tool-call" && outputs.has(p.toolCallId)),
        ),
    )
    .at(-1);
}

/**
 * A save's results of the calls a turn's request step recorded. A result
 * another row already saved is left out, and a row left with no content is
 * not saved. The rest claim their records once saved. A save left with
 * nothing saves nothing, unless it `ends` a pending row or a stream: then it
 * saves an empty step, as a generation's empty step does.
 */
export async function claimResults<M extends Message>(
  ctx: MutationCtx,
  requestStep: { turnId: Id<"turns">; step: number } | undefined,
  messages: M[],
  vectors: (number[] | null)[] | undefined,
  ends: boolean,
) {
  const records = requestStep
    ? await ctx.db
        .query("records")
        .withIndex("turnId_step", (q) =>
          q.eq("turnId", requestStep.turnId).eq("step", requestStep.step),
        )
        .collect()
    : [];
  if (records.length === 0) return { messages, vectors, claims: [] };
  const saved = new Set<string>();
  for (const r of records) {
    const row =
      r.resultMessageId && (await ctx.db.get("messages", r.resultMessageId));
    if (row && row.status === "success") saved.add(r.toolCallId);
  }
  type Part = { type: string; toolCallId?: string };
  const kept: { message: M; vector?: number[] | null }[] = [];
  const claims: { record: Id<"records">; index: number }[] = [];
  messages.forEach((m, i) => {
    const parts = m.message.content;
    if (m.message.role !== "tool" || !Array.isArray(parts)) {
      kept.push({ message: m, vector: vectors?.[i] });
      return;
    }
    const rest = (parts as Part[]).filter(
      (p) => p.type !== "tool-result" || !saved.has(p.toolCallId!),
    );
    if (rest.length === 0) return;
    for (const r of records) {
      if (rest.some((p) => p.toolCallId === r.toolCallId)) {
        claims.push({ record: r._id, index: kept.length });
      }
    }
    kept.push({
      message: { ...m, message: { ...m.message, content: rest } },
      vector: vectors?.[i],
    });
  });
  if (kept.length === 0) {
    const empty = {
      ...messages[0],
      message: { role: "assistant", content: [] },
    };
    return {
      messages: ends ? [empty] : [],
      vectors: vectors && (ends ? [null] : []),
      claims,
    };
  }
  return {
    messages: kept.map((k) => k.message),
    vectors: vectors && kept.map((k) => k.vector ?? null),
    claims,
  };
}
