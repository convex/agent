import { deleteTurnsOf, endTurnsOf } from "./generations.js";
import { assert, omit, pick } from "convex-helpers";
import { partial } from "convex-helpers/validators";
import { paginationOptsValidator } from "convex/server";
import type { ObjectType } from "convex/values";
import {
  type ThreadDoc,
  vPaginationResult,
  vThreadDoc,
} from "../validators.js";
import { internal } from "./_generated/api.js";
import type { Doc } from "./_generated/dataModel.js";
import {
  action,
  internalMutation,
  mutation,
  type MutationCtx,
  query,
} from "./_generated/server.js";
import {
  deleteMessage,
  deleteThreadOrder,
  reportSavedMessages,
  vOnSaveMessages,
} from "./messages.js";
import { schema, v } from "./schema.js";
import {
  deleteBudget,
  deleteStreamsPageForThreadId,
  MAX_DELTAS_PER_REQUEST,
  readWithin,
  repeatWhileHeadroom,
  spend,
  type DeleteBudget,
} from "./streams.js";

function publicThreadOrNull(thread: Doc<"threads"> | null): ThreadDoc | null {
  if (thread === null) {
    return null;
  }
  return publicThread(thread);
}

function publicThread(thread: Doc<"threads">): ThreadDoc {
  return omit(thread, ["defaultSystemPrompt", "parentThreadIds", "order"]);
}

export const getThread = query({
  args: { threadId: v.id("threads") },
  handler: async (ctx, args) => {
    return publicThreadOrNull(await ctx.db.get("threads", args.threadId));
  },
  returns: v.union(vThreadDoc, v.null()),
});

export const listThreadsByUserId = query({
  args: {
    userId: v.optional(v.string()),
    order: v.optional(v.union(v.literal("asc"), v.literal("desc"))),
    paginationOpts: v.optional(paginationOptsValidator),
  },
  handler: async (ctx, args) => {
    const threads = await ctx.db
      .query("threads")
      .withIndex("userId", (q) => q.eq("userId", args.userId))
      .order(args.order ?? "desc")
      .paginate(args.paginationOpts ?? { cursor: null, numItems: 100 });
    return {
      ...threads,
      page: threads.page.map(publicThread),
    };
  },
  returns: vPaginationResult(vThreadDoc),
});

const vThread = schema.tables.threads.validator;

export const createThread = mutation({
  args: omit(vThread.fields, ["order", "status"]),
  handler: async (ctx, args) => {
    const threadId = await ctx.db.insert("threads", {
      ...args,
      status: "active",
    });
    return publicThread((await ctx.db.get("threads", threadId))!);
  },
  returns: vThreadDoc,
});

export const threadFieldsSupportingPatch = [
  "title" as const,
  "summary" as const,
  "status" as const,
  "userId" as const,
];

export const updateThread = mutation({
  args: {
    threadId: v.id("threads"),
    patch: v.object(partial(pick(vThread.fields, threadFieldsSupportingPatch))),
  },
  handler: async (ctx, args) => {
    const thread = await ctx.db.get("threads", args.threadId);
    assert(thread, `Thread ${args.threadId} not found`);
    await ctx.db.patch("threads", args.threadId, args.patch);
    return publicThread((await ctx.db.get("threads", args.threadId))!);
  },
  returns: vThreadDoc,
});

export const searchThreadTitles = query({
  args: {
    query: v.string(),
    userId: v.optional(v.union(v.string(), v.null())),
    limit: v.number(),
  },
  handler: async (ctx, args) => {
    const threads = await ctx.db
      .query("threads")
      .withSearchIndex("title", (q) =>
        args.userId
          ? q.search("title", args.query).eq("userId", args.userId ?? undefined)
          : q.search("title", args.query),
      )
      .take(args.limit);
    return threads.map(publicThread);
  },
  returns: v.array(vThreadDoc),
});

// When we expose this, we need to also hide all the messages and steps
// export const archiveThread = mutation({
//   args: { threadId: v.id("threads") },
//   handler: async (ctx, args) => {
//     const thread = await ctx.db.get(args.threadId);
//     assert(thread, `Thread ${args.threadId} not found`);
//     await ctx.db.patch(args.threadId, { status: "archived" });
//     return publicThread((await ctx.db.get(args.threadId))!);
//   },
//   returns: vThreadDoc,
// });

// TODO: delete thread

/**
 * Use this to delete a thread and everything it contains.
 * It will try to delete all pages synchronously.
 * If it times out or fails, you'll have to run it again.
 */
export const deleteAllForThreadIdSync = action({
  args: {
    threadId: v.id("threads"),
    limit: v.optional(v.number()),
    onSaveMessages: vOnSaveMessages,
  },
  handler: async (ctx, args) => {
    let next: DeleteThreadArgs = args;
    while (true) {
      const result: DeleteThreadStep = await ctx.runMutation(
        internal.threads._deleteThreadStep,
        next,
      );
      if (result.isDone) break;
      next = result.next;
    }
  },
  returns: v.null(),
});

export const deleteThreadArgs = {
  threadId: v.id("threads"),
  cursor: v.optional(v.string()),
  messagesDone: v.optional(v.boolean()),
  streamsDone: v.optional(v.boolean()),
  streamOrder: v.optional(v.number()),
  deltaCursor: v.optional(v.string()),
  limit: v.optional(v.number()),
  onSaveMessages: vOnSaveMessages,
};
type DeleteThreadArgs = ObjectType<typeof deleteThreadArgs>;
const deleteThreadReturns = {
  cursor: v.optional(v.string()),
  isDone: v.boolean(),
};
type DeleteThreadReturns = ObjectType<typeof deleteThreadReturns>;

// Called by deleteAllForThreadIdSync actions started before it ran whole steps.
export const _deletePageForThreadId = internalMutation({
  args: deleteThreadArgs,
  handler: async (ctx, args): Promise<DeleteThreadReturns> => {
    const { isDone, next } = await deleteThreadStep(ctx, args);
    return { isDone, cursor: next.cursor };
  },
  returns: deleteThreadReturns,
});

/**
 * Use this to delete a thread and everything it contains.
 * It will continue deleting pages asynchronously.
 */
export const deleteAllForThreadIdAsync = mutation({
  args: deleteThreadArgs,
  handler: (ctx, args) => deleteAllForThreadIdBatch(ctx, args, false),
  returns: v.object({ isDone: v.boolean() }),
});

export const _deleteAllForThreadIdAsync = internalMutation({
  args: deleteThreadArgs,
  handler: (ctx, args) => deleteAllForThreadIdBatch(ctx, args, true),
  returns: v.object({ isDone: v.boolean() }),
});

const deleteThreadStepReturns = v.object({
  isDone: v.boolean(),
  next: v.object(deleteThreadArgs),
});
type DeleteThreadStep = { isDone: boolean; next: DeleteThreadArgs };

export const _deleteThreadStep = internalMutation({
  args: deleteThreadArgs,
  handler: deleteThreadStep,
  returns: deleteThreadStepReturns,
});

async function deleteAllForThreadIdBatch(
  ctx: MutationCtx,
  args: DeleteThreadArgs,
  repeat: boolean,
): Promise<{ isDone: boolean }> {
  let result = await deleteThreadStep(ctx, args);
  // An explicit limit bounds each transaction, not just each page.
  if (repeat && args.limit === undefined) {
    result = await repeatWhileHeadroom(
      ctx,
      result,
      1,
      (previous, transactionLimits): Promise<DeleteThreadStep> =>
        ctx.runMutation(internal.threads._deleteThreadStep, previous.next, {
          transactionLimits,
        }),
    );
  }
  if (!result.isDone) {
    await ctx.scheduler.runAfter(
      0,
      internal.threads._deleteAllForThreadIdAsync,
      result.next,
    );
  }
  return { isDone: result.isDone };
}

export async function deleteThreadStep(
  ctx: MutationCtx,
  args: DeleteThreadArgs,
): Promise<DeleteThreadStep> {
  // Turns end first: a queued job never starts, and a running one's handle
  // is refused. They go with their records after the messages and approval
  // claims, so a decision can't start a claim, nor a claim run its call, once
  // its record is gone. Streams come last, since a live one is aborted in the
  // transaction that deletes the thread row, unless more are live than the
  // budget reaches: no later step reads its deltas, and a stream started
  // during the deletion is still found. Each table is read only once the ones
  // before it were read to their end in this step, under one budget, so a
  // step that is done read all of them. Streams share only its bytes: their
  // deltas page as a stream's own deletion does.
  const budget = deleteBudget(args.limit ?? 100);
  const ended = await endTurnsOf(
    ctx,
    args.threadId,
    budget,
    args.onSaveMessages,
  );
  const messages = ended
    ? await deletePageForThreadIdHandler(ctx, args, budget)
    : { isDone: false, cursor: undefined };
  const claimsDone =
    messages.isDone && (await deleteClaimsOfThread(ctx, args, budget));
  const turnsDone =
    claimsDone && (await deleteTurnsOf(ctx, args.threadId, budget));
  const keysDone = turnsDone && (await deleteKeysOfThread(ctx, args, budget));
  const decisionsDone =
    keysDone && (await deleteDecisionsOfThread(ctx, args, budget));
  const streams = decisionsDone
    ? await deleteStreamsPageForThreadId(
        ctx,
        args,
        deleteBudget(MAX_DELTAS_PER_REQUEST, budget.bytes),
      )
    : {
        isDone: false,
        streamOrder: args.streamOrder,
        deltaCursor: args.deltaCursor,
      };
  const isDone = streams.isDone;
  if (isDone && (await ctx.db.get("threads", args.threadId))) {
    await ctx.db.delete("threads", args.threadId);
    await deleteThreadOrder(ctx, args.threadId);
  }
  return {
    isDone,
    next: {
      threadId: args.threadId,
      limit: args.limit,
      cursor: messages.cursor,
      streamOrder: streams.streamOrder,
      deltaCursor: streams.deltaCursor,
      onSaveMessages: args.onSaveMessages,
    },
  };
}

async function deleteKeysOfThread(
  ctx: MutationCtx,
  args: DeleteThreadArgs,
  budget: DeleteBudget,
): Promise<boolean> {
  const keys = await readWithin(
    budget,
    ctx.db
      .query("savedKeys")
      .withIndex("threadId_userId_key", (q) => q.eq("threadId", args.threadId)),
  );
  await Promise.all(
    keys.page.map((key) => ctx.db.delete("savedKeys", key._id)),
  );
  return keys.isDone;
}

async function deleteDecisionsOfThread(
  ctx: MutationCtx,
  args: DeleteThreadArgs,
  budget: DeleteBudget,
): Promise<boolean> {
  for await (const decision of ctx.db
    .query("decisions")
    .withIndex("threadId", (q) => q.eq("threadId", args.threadId))) {
    const left = spend(budget, decision);
    // A decision goes after the last of its answers, so none outlives it.
    // Each step deletes at least one answer, or the decision.
    for await (const answer of ctx.db
      .query("decisionAnswers")
      .withIndex("decisionId_questionId", (q) =>
        q.eq("decisionId", decision._id),
      )) {
      await ctx.db.delete("decisionAnswers", answer._id);
      if (!spend(budget, answer)) return false;
    }
    await ctx.db.delete("decisions", decision._id);
    if (!left) return false;
  }
  return true;
}

async function deleteClaimsOfThread(
  ctx: MutationCtx,
  args: DeleteThreadArgs,
  budget: DeleteBudget,
): Promise<boolean> {
  const claims = await readWithin(
    budget,
    ctx.db
      .query("approvalClaims")
      .withIndex("threadId_approvalId", (q) => q.eq("threadId", args.threadId)),
  );
  await Promise.all(
    claims.page.map((claim) => ctx.db.delete("approvalClaims", claim._id)),
  );
  return claims.isDone;
}

async function deletePageForThreadIdHandler(
  ctx: MutationCtx,
  args: DeleteThreadArgs,
  budget: DeleteBudget,
): Promise<DeleteThreadReturns> {
  // A page that reaches the end has read the whole thread, so a save racing
  // this delete conflicts with it.
  const messages = await readWithin(
    budget,
    ctx.db
      .query("messages")
      .withIndex("threadId_status_tool_order_stepOrder", (q) =>
        q.eq("threadId", args.threadId),
      ),
  );
  await Promise.all(messages.page.map((m) => deleteMessage(ctx, m)));
  await reportSavedMessages(
    ctx,
    args.onSaveMessages,
    messages.page.map((doc) => ({ kind: "delete", doc })),
  );
  return { cursor: undefined, isDone: messages.isDone };
}
