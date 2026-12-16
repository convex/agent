/// <reference types="vite/client" />
import { expect, test } from "vitest";
import { api } from "../_generated/api.js";
import type { Id } from "../_generated/dataModel.js";
import { initConvexTest } from "../setup.test.js";

const vector = Array.from({ length: 128 }, (_, i) => i);

async function embeddedMessage() {
  const t = initConvexTest();
  const userId = "alice";
  const thread = await t.mutation(api.threads.createThread, { userId });
  const threadId = thread._id as Id<"threads">;
  const { messages } = await t.mutation(api.messages.addMessages, {
    threadId,
    userId,
    messages: [{ message: { role: "user", content: "hello" } }],
    embeddings: { dimension: 128, model: "m", vectors: [vector] },
  });
  const messageId = messages[0]._id as Id<"messages">;
  const stored = async () => ({
    vectors: (
      await t.run((ctx) => ctx.db.query("embeddings_128").collect())
    ).map((row) => row._id),
    named: (await t.run((ctx) => ctx.db.query("messages").collect())).map(
      (row) => row.embeddingId,
    ),
  });
  return { t, userId, threadId, messageId, stored };
}

test("a message embedded again keeps one vector, which is deleted with its user", async () => {
  const { t, userId, threadId, messageId, stored } = await embeddedMessage();
  const again = { model: "m", table: "messages", userId, threadId, vector };
  const ids = await t.mutation(api.vector.index.insertBatch, {
    vectorDimension: 128,
    vectors: [
      { ...again, messageId },
      { ...again, messageId },
    ],
  });
  expect(await stored()).toEqual({ vectors: [ids[1]], named: [ids[1]] });
  await t.action(api.users.deleteAllForUserId, { userId });
  expect(await stored()).toEqual({ vectors: [], named: [] });
});

test("a vector a message's new one replaced can be deleted too, as a migration does", async () => {
  const { t, messageId, stored } = await embeddedMessage();
  const { vectors: replaced } = await stored();
  await t.mutation(api.vector.index.insertBatch, {
    vectorDimension: 256,
    vectors: [
      {
        model: "new",
        table: "messages",
        vector: Array.from({ length: 256 }, () => 1),
        messageId,
      },
    ],
  });
  await t.mutation(api.vector.index.deleteBatch, { ids: replaced });
  expect((await stored()).vectors).toEqual([]);
});

test("a message whose vector was deleted can still be copied and erased", async () => {
  const { t, userId, threadId, stored } = await embeddedMessage();
  await t.mutation(api.vector.index.deleteBatch, {
    ids: (await stored()).vectors,
  });
  const copy = await t.mutation(api.threads.createThread, { userId });
  await t.action(api.messages.cloneThread, {
    sourceThreadId: threadId,
    targetThreadId: copy._id as Id<"threads">,
  });
  expect((await stored()).named).toHaveLength(2);
  await t.action(api.users.deleteAllForUserId, { userId });
  expect(await stored()).toEqual({ vectors: [], named: [] });
});
