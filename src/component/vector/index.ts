import { mergedStream, stream } from "convex-helpers/server/stream";
import { v } from "convex/values";
import type { Id } from "../_generated/dataModel.js";
import {
  type ActionCtx,
  mutation,
  type MutationCtx,
  query,
} from "../_generated/server.js";
import schema from "../schema.js";
import {
  type EmbeddingsWithoutDenormalizedFields,
  getVectorIdInfo,
  getVectorTableName,
  type VectorDimension,
  type VectorTableId,
  vEmbeddingsWithoutDenormalizedFields,
  vVectorDimension,
  vVectorId,
} from "./tables.js";

export const paginate = query({
  args: {
    vectorDimension: vVectorDimension,
    targetModel: v.string(),
    table: v.optional(v.string()),
    cursor: v.optional(v.string()),
    limit: v.number(),
  },
  returns: v.object({
    ids: v.array(vVectorId),
    isDone: v.boolean(),
    continueCursor: v.string(),
  }),
  handler: async (ctx, args) => {
    const tableName = getVectorTableName(args.vectorDimension);
    const vectors = await ctx.db
      .query(tableName)
      .withIndex("model_table_threadId" as any, (q) =>
        args.table
          ? (q.eq("model", args.targetModel) as any).eq("table", args.table)
          : q.eq("model", args.targetModel),
      )
      .paginate({
        cursor: args.cursor ?? null,
        numItems: args.limit,
        maximumRowsRead: 300,
      });
    return {
      ids: vectors.page.map((v) => v._id),
      isDone: vectors.isDone,
      continueCursor: vectors.continueCursor,
    };
  },
});

export const deleteBatchForThread = mutation({
  args: {
    vectorDimension: vVectorDimension,
    model: v.string(),
    threadId: v.string(),
    cursor: v.optional(v.string()),
    limit: v.number(),
  },
  returns: v.object({
    isDone: v.boolean(),
    continueCursor: v.string(),
  }),
  handler: async (ctx, args) => {
    const tableName = getVectorTableName(args.vectorDimension);
    const vectors = await mergedStream(
      ["thread", "memory"].map((table) =>
        stream(ctx.db, schema)
          .query(tableName)
          .withIndex("model_table_threadId", (q) =>
            q
              .eq("model", args.model)
              .eq("table", table)
              .eq("threadId", args.threadId),
          ),
      ),
      ["threadId"],
    ).paginate({
      cursor: args.cursor ?? null,
      numItems: args.limit,
      maximumRowsRead: 300,
    });
    await Promise.all(vectors.page.map((v) => ctx.db.delete(tableName, v._id)));
    return {
      isDone: vectors.isDone,
      continueCursor: vectors.continueCursor,
    };
  },
});

export const insertBatch = mutation({
  args: {
    vectorDimension: vVectorDimension,
    vectors: v.array(
      v.object({
        ...vEmbeddingsWithoutDenormalizedFields.fields,
        messageId: v.optional(v.id("messages")),
      }),
    ),
  },
  returns: v.array(vVectorId),
  handler: async (ctx, args) => {
    const ids: VectorTableId[] = [];
    for (const { messageId, ...v } of args.vectors) {
      const embeddingId = await insertVector(ctx, args.vectorDimension, v);
      if (messageId) {
        const message = await ctx.db.get("messages", messageId);
        if (message?.embeddingId) {
          await deleteVector(ctx, message.embeddingId);
        }
        // Only the vector link, which an ended reply's fill drops with the
        // vector (addMessagesHandler), so the fill mark stays.
        // eslint-disable-next-line no-restricted-syntax
        await ctx.db.patch("messages", messageId, { embeddingId });
      }
      ids.push(embeddingId);
    }
    return ids;
  },
});

export async function insertVector(
  ctx: MutationCtx,
  dimension: VectorDimension,
  v: EmbeddingsWithoutDenormalizedFields,
) {
  return ctx.db.insert(getVectorTableName(dimension), {
    ...v,
    model_table_userId: v.userId ? [v.model, v.table, v.userId] : undefined,
    model_table_threadId: v.threadId
      ? [v.model, v.table, v.threadId]
      : undefined,
  });
}

/** A message can name a vector `deleteBatch` already removed. */
export async function deleteVector(ctx: MutationCtx, id: VectorTableId) {
  const { tableName } = getVectorIdInfo(ctx, id);
  try {
    await ctx.db.delete(tableName, id);
  } catch (error) {
    // Checking first would count the vector's size twice against the read limit.
    if (await ctx.db.get(tableName, id)) throw error;
  }
}

export function searchVectors(
  ctx: ActionCtx,
  vector: number[],
  args: {
    dimension: VectorDimension;
    model: string;
    table: string;
    userId?: string;
    threadId?: Id<"threads">;
    searchAllMessagesForUserId?: string;
    limit?: number;
  },
) {
  const tableName = getVectorTableName(args.dimension);
  return ctx.vectorSearch(tableName, "vector", {
    vector,
    // TODO: to support more tables, add more "OR" clauses for each.
    filter: (q) =>
      args.searchAllMessagesForUserId
        ? q.eq("model_table_userId", [
            args.model,
            args.table,
            args.searchAllMessagesForUserId,
          ])
        : q.eq("model_table_threadId", [
            args.model,
            args.table,
            args.threadId!,
          ]),
    limit: args.limit,
  });
}

export const updateBatch = mutation({
  args: {
    vectors: v.array(
      v.object({
        model: v.string(),
        id: vVectorId,
        vector: v.array(v.number()),
        // TODO: support changing the vector length by
        // deleting from one table and inserting into another.
        // However this requires updating all the messages that reference
        // the vector.
      }),
    ),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    await Promise.all(
      args.vectors.map((embedding) => {
        const { tableName } = getVectorIdInfo(ctx, embedding.id);
        return ctx.db.patch(tableName, embedding.id, {
          model: embedding.model,
          vector: embedding.vector,
        });
      }),
    );
  },
});

export const deleteBatch = mutation({
  args: {
    ids: v.array(vVectorId),
  },
  returns: v.null(),
  handler: async (ctx, args) => {
    for (const id of args.ids) {
      await deleteVector(ctx, id);
    }
  },
});
