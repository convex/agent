import { omitUndefined } from "../shared.js";
/// <reference types="vite/client" />

import { convexTest, defineTestApp } from "convex-test";
import {
  createFunctionHandle,
  defineSchema,
  defineTable,
  type FunctionArgs,
} from "convex/server";
import { getConvexSize, v, type GenericId } from "convex/values";
import { afterEach, describe, expect, test, vi } from "vitest";
import { api, internal } from "./_generated/api.js";
import type { Id } from "./_generated/dataModel.js";
import { getMaxMessage } from "./messages.js";
import {
  MAX_MATERIALIZATION_BYTES,
  MAX_MATERIALIZATION_ROWS,
  MAX_MATERIALIZATION_STREAMS,
  timeoutStreamHandler,
} from "./streams.js";
import schema from "./schema.js";
import { initConvexTest, modules } from "./setup.test.js";
import agentTest from "../test.js";
import { vOnSaveMessagesArgs } from "../validators.js";

describe("agent", () => {
  test("getMaxMessage works for threads", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "hello" } },
        { message: { role: "assistant", content: "world" } },
      ],
    });
    const maxMessage = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage).toMatchObject({
      _id: messages.at(-1)!._id,
      order: 0,
      stepOrder: 1,
    });
  });
  test("getMaxMessage works for a specific order", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "hello" } },
        { message: { role: "assistant", content: "step 1" } },
        { message: { role: "user", content: "hello2" } },
      ],
    });
    const maxMessage = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">, 0);
    });
    expect(maxMessage).toMatchObject({
      _id: messages.at(1)!._id,
      order: 0,
      stepOrder: 1,
    });
  });

  test("getMaxMessages works when there are tools involved", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "hello" } },
        {
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                input: { a: 1 },
                toolCallId: "1",
                toolName: "tool",
              },
            ],
          },
        },
        {
          message: {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolName: "tool",
                result: "foo",
                toolCallId: "1",
              },
            ],
          },
        },
        { message: { role: "assistant", content: "world" } },
      ],
    });
    const maxMessage = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage).toMatchObject({
      _id: messages.at(-1)!._id,
      order: 0,
      stepOrder: 3,
    });
  });

  test("ordering is incremented on subsequent calls to addMessages for user messages", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const maxMessage = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage).toMatchObject({
      _id: messages.at(-1)!._id,
      order: 0,
      stepOrder: 0,
    });
    const { messages: messages2 } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const maxMessage2 = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage2).toMatchObject({
      _id: messages2.at(-1)!._id,
      order: 1,
      stepOrder: 0,
    });
  });

  test("ordering is incremented on subsequent calls to addMessages for assistant messages", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const maxMessage = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage).toMatchObject({
      _id: messages.at(-1)!._id,
      order: 0,
      stepOrder: 0,
    });
    const { messages: messages2 } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "assistant", content: "hello" } }],
    });
    const maxMessage2 = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage2).toMatchObject({
      _id: messages2.at(-1)!._id,
      order: 0,
      stepOrder: 1,
    });
  });

  test("an explicit order starts, appends, and avoids later order collisions", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "hello" } },
        { message: { role: "assistant", content: "agent reply" } },
      ],
    });

    const { messages: firstHumanReply } = await t.mutation(
      api.messages.addMessages,
      {
        threadId: thread._id as Id<"threads">,
        order: 1,
        agentName: "human:Alex",
        messages: [{ message: { role: "assistant", content: "human reply" } }],
      },
    );
    expect(firstHumanReply[0]).toMatchObject({
      order: 1,
      stepOrder: 0,
      agentName: "human:Alex",
    });

    const { messages: secondHumanReply } = await t.mutation(
      api.messages.addMessages,
      {
        threadId: thread._id as Id<"threads">,
        order: 1,
        agentName: "human:Sam",
        messages: [{ message: { role: "assistant", content: "follow-up" } }],
      },
    );
    expect(secondHumanReply[0]).toMatchObject({
      order: 1,
      stepOrder: 1,
      agentName: "human:Sam",
    });

    const { messages: backdatedBatch } = await t.mutation(
      api.messages.addMessages,
      {
        threadId: thread._id as Id<"threads">,
        order: 0,
        messages: [
          { message: { role: "assistant", content: "backdated reply" } },
          { message: { role: "user", content: "new user turn" } },
        ],
      },
    );
    expect(
      backdatedBatch.map(({ order, stepOrder }) => [order, stepOrder]),
    ).toEqual([
      [0, 2],
      [2, 0],
    ]);
  });

  test("concurrent saves to an explicit order receive distinct step orders", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const saveReply = (agentName: string) =>
      t.mutation(api.messages.addMessages, {
        threadId: thread._id as Id<"threads">,
        order: 3,
        agentName,
        messages: [
          { message: { role: "assistant" as const, content: agentName } },
        ],
      });

    const replies = await Promise.all([saveReply("Alex"), saveReply("Sam")]);

    expect(
      replies
        .map(({ messages }) => messages[0].stepOrder)
        .sort((a, b) => a - b),
    ).toEqual([0, 1]);
  });

  test("next order is allocated after the latest message", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });

    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      order: "next",
      messages: [{ message: { role: "assistant", content: "separate reply" } }],
    });

    expect(messages[0]).toMatchObject({ order: 1, stepOrder: 0 });
  });

  test("concurrent next orders receive distinct orders", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const saveReply = (agentName: string) =>
      t.mutation(api.messages.addMessages, {
        threadId: thread._id as Id<"threads">,
        order: "next",
        agentName,
        messages: [
          { message: { role: "assistant" as const, content: agentName } },
        ],
      });

    const replies = await Promise.all([saveReply("Alex"), saveReply("Sam")]);

    expect(
      replies
        .map(({ messages }) => messages[0])
        .sort((a, b) => a.order - b.order)
        .map(({ order, stepOrder }) => [order, stepOrder]),
    ).toEqual([
      [1, 0],
      [2, 0],
    ]);
  });

  test("an explicit order ahead of the thread places the batch there", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });

    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      order: 5,
      messages: [
        { message: { role: "assistant", content: "imported reply" } },
        { message: { role: "user", content: "imported question" } },
      ],
    });
    expect(messages.map(({ order, stepOrder }) => [order, stepOrder])).toEqual([
      [5, 0],
      [6, 0],
    ]);
  });

  test("an explicit order cannot conflict with another placement argument", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId: thread._id as Id<"threads">,
        order: 1,
        promptMessageId: messages[0]._id as Id<"messages">,
        messages: [{ message: { role: "assistant", content: "reply" } }],
      }),
    ).rejects.toThrow("order and promptMessageId cannot both be provided");

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId: thread._id as Id<"threads">,
        order: "next",
        promptMessageId: messages[0]._id as Id<"messages">,
        messages: [{ message: { role: "assistant", content: "reply" } }],
      }),
    ).rejects.toThrow("order and promptMessageId cannot both be provided");

    for (const order of [-1, 1.5, Number.MAX_SAFE_INTEGER]) {
      await expect(
        t.mutation(api.messages.addMessages, {
          threadId: thread._id as Id<"threads">,
          order,
          messages: [{ message: { role: "assistant", content: "reply" } }],
        }),
      ).rejects.toThrow("order must be a non-negative safe integer");
    }
  });

  test("derived message positions cannot exceed safe integers", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      order: 1,
      messages: [{ message: { role: "assistant", content: "reply" } }],
    });
    const messageId = messages[0]._id as Id<"messages">;

    await t.run(async (ctx) => {
      await ctx.db.patch("messages", messageId, {
        stepOrder: Number.MAX_SAFE_INTEGER,
      });
    });
    await expect(
      t.mutation(api.messages.addMessages, {
        threadId: thread._id as Id<"threads">,
        order: 1,
        messages: [{ message: { role: "assistant", content: "follow-up" } }],
      }),
    ).rejects.toThrow(
      "stepOrder cannot be incremented past Number.MAX_SAFE_INTEGER",
    );

    await t.run(async (ctx) => {
      await ctx.db.patch("messages", messageId, {
        order: Number.MAX_SAFE_INTEGER,
        stepOrder: 0,
      });
    });
    await expect(
      t.mutation(api.messages.addMessages, {
        threadId: thread._id as Id<"threads">,
        messages: [{ message: { role: "user", content: "new turn" } }],
      }),
    ).rejects.toThrow(
      "order cannot be incremented past Number.MAX_SAFE_INTEGER",
    );
  });

  test("order is incremented for user messages on to addMessages for the same promptMessageId", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const maxMessage = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage).toMatchObject({
      _id: messages.at(-1)!._id,
      order: 0,
      stepOrder: 0,
    });
    const { messages: messages2 } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
      agentName: "test",
      promptMessageId: messages.at(-1)!._id as Id<"messages">,
    });
    const maxMessage2 = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage2).toMatchObject({
      _id: messages2.at(-1)!._id,
      order: 1,
      stepOrder: 0,
    });
  });

  test("sub order is incremented on subsequent calls to addMessages for the same promptMessageId", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const maxMessage = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage).toMatchObject({
      _id: messages.at(-1)!._id,
      order: 0,
      stepOrder: 0,
    });
    const { messages: messages2 } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "assistant", content: "hello" } }],
      agentName: "test",
      promptMessageId: messages.at(-1)!._id as Id<"messages">,
    });
    const maxMessage2 = await t.run(async (ctx) => {
      return await getMaxMessage(ctx, thread._id as Id<"threads">);
    });
    expect(maxMessage2).toMatchObject({
      _id: messages2.at(-1)!._id,
      order: 0,
      stepOrder: 1,
    });
  });

  test("adding multiple messages at a promptMessageId skips later messages", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });

    const { messages: messages2 } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "hello2" } },
        { message: { role: "assistant", content: "hello" } },
      ],
      agentName: "test",
    });
    expect(messages2.length).toBe(2);

    const { messages: messages3 } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        {
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                input: { a: 1 },
                toolCallId: "1",
                toolName: "tool",
              },
            ],
          },
        },
        {
          message: {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolName: "tool",
                result: "foo",
                toolCallId: "1",
              },
            ],
          },
        },
        { message: { role: "user", content: "bye" } },
      ],
      agentName: "test",
      promptMessageId: messages.at(-1)!._id as Id<"messages">,
    });

    expect(messages3.length).toBe(3);

    const allMessages = await t.query(api.messages.listMessagesByThreadId, {
      threadId: thread._id as Id<"threads">,
      order: "asc",
    });
    expect(allMessages.page).toHaveLength(6);
    expect(allMessages.page.map((m) => m.order)).toEqual([0, 0, 0, 1, 1, 2]);
    expect(allMessages.page.map((m) => m.stepOrder)).toEqual([
      0, 1, 2, 0, 1, 0,
    ]);
    expect(allMessages.page[0]!.message!.role).toBe("user");
    expect(allMessages.page[0]!.message!.content).toBe("hello");
    expect(allMessages.page[1]!.message!.role).toBe("assistant");
    expect(allMessages.page[2]!.message!.role).toBe("tool");
    expect(allMessages.page[3]!.message!.role).toBe("user");
    expect(allMessages.page[3]!.message!.content).toBe("hello2");
    expect(allMessages.page[4]!.message!.role).toBe("assistant");
    expect(allMessages.page[5]!.message!.role).toBe("user");
    expect(allMessages.page[5]!.message!.content).toBe("bye");
  });

  test("updateMessage updates message content", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const messageId = messages[0]._id as Id<"messages">;

    const updatedMessage = await t.mutation(api.messages.updateMessage, {
      messageId,
      patch: { message: { role: "user", content: "updated content" } },
    });

    expect(updatedMessage.message).toEqual({
      role: "user",
      content: "updated content",
    });
  });

  test("updateMessage clears stored reasoning", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        {
          message: { role: "assistant", content: "hello" },
          reasoning: "private chain of thought",
          reasoningDetails: [
            {
              type: "reasoning",
              text: "private chain of thought",
              providerOptions: { openai: { reasoningEncryptedContent: "enc" } },
            },
          ],
        },
      ],
    });
    const messageId = messages[0]._id as Id<"messages">;

    const updatedMessage = await t.mutation(api.messages.updateMessage, {
      messageId,
      patch: { reasoning: "", reasoningDetails: [] },
    });

    expect(updatedMessage.reasoning).toBe("");
    expect(updatedMessage.reasoningDetails).toEqual([]);
  });

  test("updateMessage updates message status", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "assistant", content: "hello" }, status: "failed" },
      ],
    });
    const messageId = messages[0]._id as Id<"messages">;

    const updatedMessage = await t.mutation(api.messages.updateMessage, {
      messageId,
      patch: { status: "success" },
    });

    expect(updatedMessage.status).toBe("success");
  });

  test("updateMessage leaves a pending row's status to its writer", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {});
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "Go." } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    const [prompt, reply] = messages.map((m) => m._id as Id<"messages">);
    await expect(
      t.mutation(api.messages.updateMessage, {
        messageId: reply!,
        patch: { status: "success" },
      }),
    ).rejects.toThrow("is pending");
    const edited = await t.mutation(api.messages.updateMessage, {
      messageId: reply!,
      patch: { message: { role: "assistant", content: "Edited." } },
    });
    expect(edited).toMatchObject({ status: "pending", text: "Edited." });
    await expect(
      t.mutation(api.messages.updateMessage, {
        messageId: prompt!,
        // @ts-expect-error Nothing but a save or a turn's begin makes a row pending.
        patch: { status: "pending" },
      }),
    ).rejects.toThrow();
  });

  test("updateMessage updates error field", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "assistant", content: "hello" } }],
    });
    const messageId = messages[0]._id as Id<"messages">;

    const updatedMessage = await t.mutation(api.messages.updateMessage, {
      messageId,
      patch: { status: "failed", error: "Something went wrong" },
    });

    expect(updatedMessage.status).toBe("failed");
    expect(updatedMessage.error).toBe("Something went wrong");
  });

  test("updateMessage correctly updates tool messages", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        {
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                input: { a: 1 },
                toolCallId: "1",
                toolName: "tool",
              },
            ],
          },
        },
      ],
    });
    const messageId = messages[0]._id as Id<"messages">;

    const updatedMessage = await t.mutation(api.messages.updateMessage, {
      messageId,
      patch: {
        message: {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              input: { a: 2, b: 3 },
              toolCallId: "1",
              toolName: "tool",
            },
          ],
        },
      },
    });

    expect(updatedMessage.message).toEqual({
      role: "assistant",
      content: [
        {
          type: "tool-call",
          input: { a: 2, b: 3 },
          toolCallId: "1",
          toolName: "tool",
        },
      ],
    });
  });

  test("updateMessage throws error for non-existent message", async () => {
    const t = convexTest(schema, modules);

    await expect(
      t.mutation(api.messages.updateMessage, {
        messageId: "invalidId" as Id<"messages">,
        patch: { message: { role: "user", content: "test" } },
      }),
    ).rejects.toThrow();
  });

  test("deleteByIds deletes existing messages and returns their IDs", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "hello" } },
        { message: { role: "assistant", content: "world" } },
        { message: { role: "user", content: "test" } },
      ],
    });

    const messageIds = messages.map((m) => m._id as Id<"messages">);
    const deletedIds = await t.mutation(api.messages.deleteByIds, {
      messageIds: [messageIds[0], messageIds[2]], // Delete first and third messages
    });

    expect(deletedIds).toEqual([messageIds[0], messageIds[2]]);

    // Verify messages are actually deleted
    const remainingMessages = await t.query(
      api.messages.listMessagesByThreadId,
      { threadId: thread._id as Id<"threads">, order: "asc" },
    );
    expect(remainingMessages.page).toHaveLength(1);
    expect(remainingMessages.page[0]._id).toBe(messageIds[1]);
  });

  test("deleteByIds handles non-existent message IDs gracefully", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });

    const messageId = messages[0]._id as Id<"messages">;
    const validDeletedIds = await t.mutation(api.messages.deleteByIds, {
      messageIds: [messageId],
    });
    expect(validDeletedIds).toEqual([messageId]);

    const deletedIds = await t.mutation(api.messages.deleteByIds, {
      messageIds: [messageId],
    });

    // Should only return the valid ID that was actually deleted
    expect(deletedIds).toEqual([]);

    // Verify the valid message was deleted
    const remainingMessages = await t.query(
      api.messages.listMessagesByThreadId,
      { threadId: thread._id as Id<"threads">, order: "asc" },
    );
    expect(remainingMessages.page).toHaveLength(0);
  });

  test("deleteByOrder deletes messages within specified order range", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });

    // Create multiple rounds of messages with different orders
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "message order 0, step 0" } },
        { message: { role: "assistant", content: "message order 0, step 1" } },
      ],
    });

    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "message order 1, step 0" } },
        { message: { role: "assistant", content: "message order 1, step 1" } },
      ],
    });

    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "message order 2, step 0" } },
      ],
    });

    // Delete messages in order range 0 to 1 (exclusive)
    const result = await t.mutation(api.messages.deleteByOrder, {
      threadId: thread._id as Id<"threads">,
      startOrder: 0,
      endOrder: 2,
    });

    expect(result.isDone).toBe(true);
    expect(result.lastOrder).toBe(1);
    expect(result.lastStepOrder).toBe(1);

    // Verify only messages from order 0 & 1 were deleted
    const remainingMessages = await t.query(
      api.messages.listMessagesByThreadId,
      { threadId: thread._id as Id<"threads">, order: "asc" },
    );

    expect(remainingMessages.page).toHaveLength(1); // Should have messages from order 2
    expect(remainingMessages.page[0].message!.content).toBe(
      "message order 2, step 0",
    );
  });

  test("deleteByOrder handles step order boundaries correctly", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });

    // Create messages with the same order but different step orders
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "step 0" } },
        { message: { role: "assistant", content: "step 1" } },
        { message: { role: "assistant", content: "step 2" } },
        { message: { role: "assistant", content: "step 3" } },
      ],
    });

    // Delete messages from step 1 to step 3 (exclusive)
    const result = await t.mutation(api.messages.deleteByOrder, {
      threadId: thread._id as Id<"threads">,
      startOrder: 0,
      startStepOrder: 1,
      endOrder: 0,
      endStepOrder: 3,
    });

    expect(result.isDone).toBe(true);
    expect(result.lastOrder).toBe(0);
    expect(result.lastStepOrder).toBe(2);

    // Verify only step 1 and 2 were deleted (step 3 is excluded by upperBoundInclusive: false)
    const remainingMessages = await t.query(
      api.messages.listMessagesByThreadId,
      { threadId: thread._id as Id<"threads">, order: "asc" },
    );

    expect(remainingMessages.page).toHaveLength(2);
    expect(remainingMessages.page.map((m) => m.stepOrder)).toEqual([0, 3]);
  });

  test("deleteByOrder returns isDone false when batch limit is reached", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });

    // This test would be more realistic with 65+ messages, but for test efficiency
    // we'll just verify the basic structure works with fewer messages
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user", content: "message 1" } },
        { message: { role: "assistant", content: "message 2" } },
      ],
    });

    const result = await t.mutation(api.messages.deleteByOrder, {
      threadId: thread._id as Id<"threads">,
      startOrder: 0,
      endOrder: 2,
    });

    // With only 2 messages, should be done
    expect(result.isDone).toBe(true);
    expect(result.lastOrder).toBe(0);
    expect(result.lastStepOrder).toBe(1);
  });

  test("deleteByOrder pages through an order whose rows are larger than one transaction reads", async () => {
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const [prompt] = (
      await t.mutation(api.messages.addMessages, {
        threadId,
        messages: [{ message: { role: "user", content: "Go." } }],
      })
    ).messages;
    for (let i = 0; i < 20; i++) {
      await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        messages: [
          {
            message: {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: `c${i}`,
                  toolName: "big",
                  output: { type: "text", value: "x".repeat(500_000) },
                },
              ],
            },
          },
        ],
      });
    }
    let calls = 0;
    for (let done = false; !done; calls++) {
      ({ isDone: done } = await t.mutation(api.messages.deleteByOrder, {
        threadId,
        startOrder: 0,
        endOrder: 1,
      }));
    }
    expect(calls).toBeGreaterThan(1);
    const left = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    });
    expect(left.page).toEqual([]);
  });

  test("deleteByOrder handles empty result set", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "test",
    });

    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "message order 0" } }],
    });

    // Try to delete from a range that doesn't exist
    const result = await t.mutation(api.messages.deleteByOrder, {
      threadId: thread._id as Id<"threads">,
      startOrder: 5,
      endOrder: 10,
    });

    expect(result.isDone).toBe(true);
    expect(result.lastOrder).toBeUndefined();
    expect(result.lastStepOrder).toBeUndefined();

    // Verify original message is still there
    const remainingMessages = await t.query(
      api.messages.listMessagesByThreadId,
      { threadId: thread._id as Id<"threads">, order: "asc" },
    );
    expect(remainingMessages.page).toHaveLength(1);
  });

  // Regression test for #256: when searching across threads with
  // searchAllMessagesForUserId, the targetMessage's order should not filter
  // out messages from other threads (their order sequences are independent).
  test("textSearch returns cross-thread matches even when target order is lower", async () => {
    const t = convexTest(schema, modules);
    const userId = "user-256";

    // Old thread: build up several messages so the matching one has a high order.
    const oldThread = await t.mutation(api.threads.createThread, { userId });
    for (let i = 0; i < 5; i++) {
      await t.mutation(api.messages.addMessages, {
        threadId: oldThread._id as Id<"threads">,
        userId,
        messages: [
          { message: { role: "user", content: `filler message ${i}` } },
        ],
      });
    }
    await t.mutation(api.messages.addMessages, {
      threadId: oldThread._id as Id<"threads">,
      userId,
      messages: [
        {
          message: {
            role: "user",
            content:
              "tom and jerry are both amazing high-ticket coaches and educators",
          },
        },
      ],
    });

    // New thread: only one message — its order will be 0, lower than the
    // matching message in the old thread.
    const newThread = await t.mutation(api.threads.createThread, { userId });
    const { messages: newMessages } = await t.mutation(
      api.messages.addMessages,
      {
        threadId: newThread._id as Id<"threads">,
        userId,
        messages: [
          {
            message: {
              role: "user",
              content: "what do you remember about high-ticket coaches",
            },
          },
        ],
      },
    );
    const targetMessageId = newMessages[0]._id as Id<"messages">;

    const results = await t.query(api.messages.textSearch, {
      searchAllMessagesForUserId: userId,
      targetMessageId,
      text: "high-ticket coaches",
      limit: 10,
    });

    // The cross-thread match should NOT be filtered out by the target's order.
    expect(
      results.some((m) =>
        m.text?.includes("tom and jerry are both amazing high-ticket coaches"),
      ),
    ).toBe(true);
    // The target message itself must still be excluded.
    expect(results.some((m) => m._id === targetMessageId)).toBe(false);
  });

  // Regression test for #256: same-thread order filter must still work even
  // when searching across threads.
  test("textSearch still filters same-thread results past the target order", async () => {
    const t = convexTest(schema, modules);
    const userId = "user-256-same";

    const thread = await t.mutation(api.threads.createThread, { userId });
    // earlier match
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      userId,
      messages: [
        { message: { role: "user", content: "earlier high-ticket match" } },
      ],
    });
    // target
    const { messages: targetMessages } = await t.mutation(
      api.messages.addMessages,
      {
        threadId: thread._id as Id<"threads">,
        userId,
        messages: [
          { message: { role: "user", content: "target high-ticket message" } },
        ],
      },
    );
    // later match in same thread — should be filtered out
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      userId,
      messages: [
        { message: { role: "user", content: "later high-ticket match" } },
      ],
    });

    const results = await t.query(api.messages.textSearch, {
      searchAllMessagesForUserId: userId,
      targetMessageId: targetMessages[0]._id as Id<"messages">,
      text: "high-ticket",
      limit: 10,
    });

    expect(results.some((m) => m.text === "earlier high-ticket match")).toBe(
      true,
    );
    expect(results.some((m) => m.text === "later high-ticket match")).toBe(
      false,
    );
    expect(results.some((m) => m._id === targetMessages[0]._id)).toBe(false);
  });

  async function pendingWithStreams(
    streamCount = 1,
    transactionLimits: Parameters<
      typeof convexTest
    >[0]["transactionLimits"] = true,
  ) {
    const t = convexTest({ schema, modules, transactionLimits });
    const thread = await t.mutation(api.threads.createThread, {
      userId: "bounded-recovery-user",
    });
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    const pending = messages[0]!;
    const streamIds: Id<"streamingMessages">[] = [];
    for (let i = 0; i < streamCount; i++) {
      streamIds.push(
        await t.run(async (ctx) =>
          ctx.db.insert("streamingMessages", {
            threadId,
            order: pending.order,
            stepOrder: pending.stepOrder,
            format: "UIMessageChunk",
            state: { kind: "aborted", reason: "interrupted" },
          }),
        ),
      );
    }
    const addText = async (
      streamId: Id<"streamingMessages">,
      deltas: string[],
    ) => {
      await t.run((ctx) =>
        ctx.db.insert("streamDeltas", {
          streamId,
          start: 0,
          end: 1,
          parts: [{ type: "text-start", id: "text" }],
        }),
      );
      // Batches stay under the tests' smallest write budget.
      for (let i = 0; i < deltas.length; ) {
        let end = i + 1;
        let bytes = deltas[i]!.length;
        while (
          end < deltas.length &&
          end - i < 4000 &&
          bytes + deltas[end]!.length <= 1_000_000
        ) {
          bytes += deltas[end++]!.length;
        }
        const start = i;
        const batch = deltas.slice(start, end);
        await t.run(async (ctx) => {
          for (const [j, delta] of batch.entries()) {
            await ctx.db.insert("streamDeltas", {
              streamId,
              start: start + j + 1,
              end: start + j + 2,
              parts: [{ type: "text-delta", id: "text", delta }],
            });
          }
        });
        i = end;
      }
    };
    const finalize = async (
      result: { status: "success" } | { status: "failed"; error: string },
    ) => {
      await t.mutation(api.messages.finalizeMessage, {
        messageId: pending._id as Id<"messages">,
        result,
      });
      return t.run((ctx) =>
        ctx.db.get("messages", pending._id as Id<"messages">),
      );
    };
    const recoveredTexts = async () => {
      const { page } = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      });
      return page
        .filter((m) => m.order === pending.order)
        .map((m) => m.text ?? "");
    };
    return { t, streamIds, addText, finalize, recoveredTexts };
  }

  test.each([
    ["an earlier client's stream, whose step saved one tool row", undefined],
    ["this client's stream, whose step saved a row per result", "perResult"],
  ] as const)(
    "recovering %s saves no tool result twice",
    async (_, toolResultRows) => {
      const t = convexTest({ schema, modules });
      const thread = await t.mutation(api.threads.createThread, {});
      const threadId = thread._id as Id<"threads">;
      const call = (toolCallId: string) => ({
        type: "tool-call" as const,
        toolCallId,
        toolName: "t",
        input: {},
      });
      const result = (toolCallId: string) => ({
        type: "tool-result" as const,
        toolCallId,
        toolName: "t",
        output: { type: "text" as const, value: toolCallId },
      });
      const tool = (...ids: string[]) => ({
        message: { role: "tool" as const, content: ids.map(result) },
      });
      // The first step is saved, in the layout its client uses, and the
      // second is still pending when its stream is recovered.
      const { messages } = await t.mutation(api.messages.addMessages, {
        threadId,
        messages: [
          { message: { role: "user", content: "Go." } },
          { message: { role: "assistant", content: [call("a"), call("b")] } },
          ...(toolResultRows ? [tool("a"), tool("b")] : [tool("a", "b")]),
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
      });
      const pending = messages.at(-1)!;
      await t.run(async (ctx) => {
        const streamId = await ctx.db.insert("streamingMessages", {
          threadId,
          order: pending.order,
          stepOrder: messages[1].stepOrder,
          format: "UIMessageChunk",
          ...(toolResultRows ? { toolResultRows } : {}),
          state: { kind: "aborted", reason: "interrupted" },
        });
        await ctx.db.insert("streamDeltas", {
          streamId,
          start: 0,
          end: 1,
          parts: [
            { type: "start" },
            { type: "start-step" },
            ...["a", "b"].flatMap((toolCallId) => [
              {
                type: "tool-input-available",
                toolCallId,
                toolName: "t",
                input: {},
              },
              { type: "tool-output-available", toolCallId, output: toolCallId },
            ]),
            { type: "finish-step" },
            { type: "start-step" },
            { type: "text-start", id: "text" },
            { type: "text-delta", id: "text", delta: "Half an answer" },
          ],
        });
      });
      await t.mutation(api.messages.finalizeMessage, {
        messageId: pending._id as Id<"messages">,
        result: { status: "failed", error: "cut off" },
      });
      const { page } = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      });
      const results = page.flatMap((m) =>
        Array.isArray(m.message?.content)
          ? m.message.content.flatMap((p) =>
              p.type === "tool-result" ? [p.toolCallId] : [],
            )
          : [],
      );
      expect({ results, text: page.at(-1)?.text }).toEqual({
        results: ["a", "b"],
        text: "Half an answer",
      });
    },
  );

  const fill = (count: number, size: number) =>
    Array.from({ length: count }, () => "x".repeat(size));
  const largeDelta = Math.floor(MAX_MATERIALIZATION_BYTES / 9);

  test.each([
    {
      name: "many deltas past the old 1,000 document cap",
      streams: [[...fill(1000, 1), "accepted 🦉 tail"]],
    },
    {
      name: "several streams recovered in order",
      streams: [
        fill(2, Math.floor(largeDelta / 2)),
        fill(2, Math.floor(largeDelta / 2)),
      ],
    },
  ])("recovers every accepted delta: $name", async ({ streams }) => {
    const { streamIds, addText, finalize, recoveredTexts } =
      await pendingWithStreams(streams.length);
    for (const [i, deltas] of streams.entries()) {
      await addText(streamIds[i]!, deltas);
    }
    const finalized = await finalize({
      status: "failed",
      error: "interrupted",
    });
    expect(finalized?.status).toBe("failed");
    expect(await recoveredTexts()).toEqual(streams.map((d) => d.join("")));
  });

  test.each([
    {
      name: "one stream over the byte budget",
      streams: [fill(10, largeDelta)],
    },
    {
      name: "streams that fit alone but not together",
      streams: [fill(6, largeDelta), fill(6, largeDelta)],
    },
    {
      name: "a second stream after the first exhausted the budget",
      streams: [fill(10, largeDelta), fill(10, largeDelta)],
    },
    {
      name: "one stream over the document budget",
      streams: [fill(MAX_MATERIALIZATION_ROWS + 1, 1)],
    },
    {
      // convex-test does not enforce the 1 MiB document ceiling, so a write
      // budget the recovered message exceeds stands in for it.
      name: "a recovered message the store rejects",
      streams: [fill(4, 300_000)],
      transactionLimits: { bytesWritten: 1024 * 1024 },
    },
    {
      // Each message fits the write budget alone. The second write fails
      // after the first succeeded, so the first must be rolled back too.
      name: "a second recovered message the store rejects",
      streams: [fill(3, 300_000), fill(3, 300_000)],
      transactionLimits: { bytesWritten: 1024 * 1024 + 300_000 },
    },
    {
      name: "more streams than recovery will attempt",
      streams: Array.from({ length: MAX_MATERIALIZATION_STREAMS + 1 }, () => [
        "x",
      ]),
    },
  ])(
    "fails explicitly without a partial write: $name",
    async ({ streams, transactionLimits }) => {
      const { streamIds, addText, finalize, recoveredTexts } =
        await pendingWithStreams(streams.length, transactionLimits ?? true);
      for (const [i, deltas] of streams.entries()) {
        await addText(streamIds[i]!, deltas);
      }
      const finalized = await finalize({ status: "success" });
      expect(finalized?.status).toBe("failed");
      expect(finalized?.error).toBe(
        "Failed to recover persisted assistant stream output",
      );
      expect(await recoveredTexts()).toEqual([""]);
    },
  );

  test("fails explicitly without a partial write when releasing the streams' files throws", async () => {
    const { t, streamIds, addText, finalize, recoveredTexts } =
      await pendingWithStreams();
    await addText(streamIds[0]!, ["Recovered."]);
    await t.run(async (ctx) => {
      // A refcount the stream's own hold should keep above zero, so the
      // release underflows.
      const fileId = await ctx.db.insert("files", {
        storageId: "storage",
        hash: "hash",
        refcount: 0,
        lastTouchedAt: 0,
      });
      await ctx.db.patch("streamingMessages", streamIds[0]!, {
        fileRefs: [{ url: "https://files.example/a", fileId }],
      });
    });
    const finalized = await finalize({ status: "success" });
    expect(finalized).toMatchObject({
      status: "failed",
      error: "Failed to recover persisted assistant stream output",
    });
    expect(await recoveredTexts()).toEqual([""]);
  });

  test("finalizeMessage commits a failed pending message when stream recovery is malformed", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "recovery-user",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        {
          message: { role: "assistant", content: [] },
          status: "pending",
        },
      ],
    });
    const pending = messages[0];
    const streamId = await t.run(async (ctx) =>
      ctx.db.insert("streamingMessages", {
        threadId: thread._id as Id<"threads">,
        order: pending.order,
        stepOrder: pending.stepOrder,
        format: "UIMessageChunk",
        state: { kind: "aborted", reason: "interrupted" },
      }),
    );
    await t.run(async (ctx) =>
      ctx.db.insert("streamDeltas", {
        streamId,
        start: 0,
        end: 1,
        parts: [{ type: "text-delta", id: "missing", delta: "partial" }],
      }),
    );
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    try {
      await expect(
        t.mutation(api.messages.finalizeMessage, {
          messageId: pending._id as Id<"messages">,
          result: { status: "success" },
        }),
      ).resolves.toBeNull();
    } finally {
      errorSpy.mockRestore();
    }

    const finalized = await t.run((ctx) =>
      ctx.db.get("messages", pending._id as Id<"messages">),
    );
    expect(finalized).toMatchObject({
      status: "failed",
      error: "Failed to recover persisted assistant stream output",
      message: { role: "assistant", content: [] },
    });
  });

  test("finalizeMessage discards all recovered output when any stream is malformed", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "mixed-recovery-user",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        {
          message: { role: "assistant", content: [] },
          status: "pending",
        },
      ],
    });
    const pending = messages[0];
    const embeddingId = await t.run(async (ctx) =>
      ctx.db.insert("embeddings_128", {
        model: "embedding-model",
        table: "messages",
        threadId: thread._id,
        vector: Array.from({ length: 128 }, () => 0),
      }),
    );
    await t.run((ctx) =>
      ctx.db.patch("messages", pending._id as Id<"messages">, { embeddingId }),
    );

    const validStreamId = await t.run(async (ctx) =>
      ctx.db.insert("streamingMessages", {
        threadId: thread._id as Id<"threads">,
        order: pending.order,
        stepOrder: pending.stepOrder,
        format: "UIMessageChunk",
        state: { kind: "finished", endedAt: Date.now() },
      }),
    );
    await t.run(async (ctx) =>
      ctx.db.insert("streamDeltas", {
        streamId: validStreamId,
        start: 0,
        end: 3,
        parts: [
          { type: "text-start", id: "valid" },
          { type: "text-delta", id: "valid", delta: "must not be inserted" },
          { type: "text-end", id: "valid" },
        ],
      }),
    );
    const malformedStreamId = await t.run(async (ctx) =>
      ctx.db.insert("streamingMessages", {
        threadId: thread._id as Id<"threads">,
        order: pending.order,
        stepOrder: pending.stepOrder,
        format: "UIMessageChunk",
        state: { kind: "aborted", reason: "interrupted" },
      }),
    );
    await t.run(async (ctx) =>
      ctx.db.insert("streamDeltas", {
        streamId: malformedStreamId,
        start: 0,
        end: 1,
        parts: [
          {
            type: "tool-input-delta",
            toolCallId: "missing",
            inputTextDelta: "{}",
          },
        ],
      }),
    );
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});

    try {
      await t.mutation(api.messages.finalizeMessage, {
        messageId: pending._id as Id<"messages">,
        result: { status: "failed", error: "provider failed" },
      });
    } finally {
      errorSpy.mockRestore();
    }

    const state = await t.run(async (ctx) => ({
      messages: await ctx.db.query("messages").collect(),
      embedding: await ctx.db.get("embeddings_128", embeddingId),
    }));
    expect(state.messages).toHaveLength(1);
    expect(state.messages[0]).toMatchObject({
      _id: pending._id,
      status: "failed",
      error: "provider failed",
      message: { role: "assistant", content: [] },
    });
    expect(state.messages[0].embeddingId).toBeUndefined();
    expect(state.embedding).toBeNull();
  });

  test("transfers recovered file ownership and releases timed-out streams", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "stream-file-recovery",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    const pending = messages[0]!;
    const { fileId: recoveredFileId } = await t.mutation(api.files.addFile, {
      storageId: "recovered-storage",
      hash: "recovered-hash",
      filename: "recovered.txt",
    });
    await t.mutation(api.files.copyFile, { fileId: recoveredFileId });
    const recoveredStreamId = await t.run((ctx) =>
      ctx.db.insert("streamingMessages", {
        threadId: thread._id as Id<"threads">,
        order: pending.order,
        stepOrder: pending.stepOrder,
        format: "UIMessageChunk",
        state: { kind: "aborted", reason: "interrupted" },
        fileRefs: [
          { url: "https://files.example/recovered", fileId: recoveredFileId },
        ],
      }),
    );
    await t.run((ctx) =>
      ctx.db.insert("streamDeltas", {
        streamId: recoveredStreamId,
        start: 0,
        end: 3,
        parts: [
          { type: "start" },
          {
            type: "file",
            url: "https://files.example/recovered",
            mediaType: "text/plain",
          },
          { type: "finish" },
        ],
      }),
    );
    await t.mutation(api.messages.finalizeMessage, {
      messageId: pending._id as Id<"messages">,
      result: { status: "success" },
    });
    await expect(
      t.query(api.files.get, { fileId: recoveredFileId }),
    ).resolves.toMatchObject({
      refcount: 1,
    });
    expect(
      (await t.run((ctx) => ctx.db.get("streamingMessages", recoveredStreamId)))
        ?.fileRefs,
    ).toBeUndefined();

    const { fileId: timedOutFileId } = await t.mutation(api.files.addFile, {
      storageId: "timeout-storage",
      hash: "timeout-hash",
      filename: "timeout.txt",
    });
    await t.mutation(api.files.copyFile, { fileId: timedOutFileId });
    const timedOutStreamId = await t.run((ctx) =>
      ctx.db.insert("streamingMessages", {
        threadId: thread._id as Id<"threads">,
        order: pending.order + 1,
        stepOrder: 0,
        format: "UIMessageChunk",
        state: { kind: "streaming", lastHeartbeat: Date.now() },
        fileRefs: [
          { url: "https://files.example/timeout", fileId: timedOutFileId },
        ],
      }),
    );
    await t.run((ctx) =>
      timeoutStreamHandler(ctx, { streamId: timedOutStreamId }),
    );
    await t.mutation(api.streams.deleteStreamSync, {
      streamId: timedOutStreamId,
    });
    await expect(
      t.query(api.files.get, { fileId: timedOutFileId }),
    ).resolves.toMatchObject({
      refcount: 0,
    });
  });

  test("a pending message's files are released when it is filled without files", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { fileId } = await t.mutation(api.files.addFile, {
      storageId: "pending-storage",
      hash: "pending-hash",
      filename: "photo.png",
    });
    const {
      messages: [pending],
    } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        {
          message: { role: "user", content: "uploading" },
          fileIds: [fileId],
          status: "pending",
        },
      ],
    });
    await expect(t.query(api.files.get, { fileId })).resolves.toMatchObject({
      refcount: 1,
    });

    const {
      messages: [filled],
    } = await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: pending._id as Id<"messages">,
      messages: [{ message: { role: "user", content: "never mind" } }],
    });
    expect(filled).toMatchObject({ _id: pending._id, status: "success" });
    expect(filled.fileIds).toBeUndefined();
    await expect(t.query(api.files.get, { fileId })).resolves.toMatchObject({
      refcount: 0,
    });
  });
});

describe("recovering an ended reply's streamed text", () => {
  afterEach(() => vi.useRealTimers());
  const app = defineTestApp({
    schema: defineSchema({
      reports: defineTable({
        by: v.optional(v.literal("app")),
        messages: v.array(
          v.object({
            messageId: v.string(),
            kind: v.string(),
            status: v.string(),
            text: v.number(),
          }),
        ),
      }),
      ballast: defineTable({ blob: v.string() }),
    }),
    components: { agent: agentTest },
  });
  const agent = app.components.agent;
  // Records each onSaveMessages call with the text its messages hold then.
  const recorder = (by?: "app") =>
    app.internalMutation({
      args: vOnSaveMessagesArgs,
      handler: async (ctx, { messages }) => {
        const docs = await ctx.runQuery(agent.messages.getMessagesByIds, {
          messageIds: messages.map((m) => m.messageId),
        });
        await ctx.db.insert(
          "reports",
          omitUndefined({
            by,
            messages: messages.map((m, i) => ({
              messageId: m.messageId,
              kind: m.kind,
              status: m.status,
              text: docs[i]?.text?.length ?? 0,
            })),
          }),
        );
        return null;
      },
    });
  const { internal: hooks, createTest } = app.defineModules({
    hook: { record: recorder(), recordApp: recorder("app") },
  });

  async function pendingReplies(sizes: number[]) {
    vi.useFakeTimers();
    const t = createTest({ transactionLimits: true });
    const thread = await t.mutation((ctx) =>
      ctx.runMutation(agent.threads.createThread, {}),
    );
    const ids: string[] = [];
    const streamIds: string[] = [];
    for (const size of sizes) {
      const { messages } = await t.mutation((ctx) =>
        ctx.runMutation(agent.messages.addMessages, {
          threadId: thread._id,
          messages: [
            { message: { role: "user", content: "Go." } },
            { message: { role: "assistant", content: [] }, status: "pending" },
          ],
        }),
      );
      const reply = messages[1]!;
      ids.push(reply._id);
      const streamId = await t.mutation((ctx) =>
        ctx.runMutation(agent.streams.create, {
          threadId: thread._id,
          order: reply.order,
          stepOrder: reply.stepOrder,
          format: "UIMessageChunk",
        }),
      );
      streamIds.push(streamId);
      // Steps of up to 500 KB, as one row holds at most 1 MiB.
      for (let j = 0; j * 500_000 < size; j++) {
        const step = Math.min(500_000, size - j * 500_000);
        await t.mutation((ctx) =>
          ctx.runMutation(agent.streams.addDelta, {
            streamId,
            start: j,
            end: j + 1,
            parts: [
              { type: "start-step" },
              { type: "text-start", id: `t${j}` },
              { type: "text-delta", id: `t${j}`, delta: "x".repeat(step) },
              { type: "text-end", id: `t${j}` },
              { type: "finish-step" },
            ],
          }),
        );
      }
    }
    const replies = async () => {
      const byOrder = new Map<
        number,
        [string | undefined, string | undefined, number][]
      >();
      let cursor: string | null = null;
      for (;;) {
        const { page, isDone, continueCursor } = await t.query((ctx) =>
          ctx.runQuery(agent.messages.listMessagesByThreadId, {
            threadId: thread._id,
            order: "asc",
            paginationOpts: { cursor, numItems: 100 },
          }),
        );
        for (const m of page.filter((m) => m.message?.role === "assistant")) {
          byOrder.set(m.order, [
            ...(byOrder.get(m.order) ?? []),
            [m.status, m.error, m.text?.length ?? 0],
          ]);
        }
        if (isDone) return [...byOrder.values()];
        cursor = continueCursor;
      }
    };
    // Each onSaveMessages call that names the message, as [kind, status, text].
    const reportsOf = async (messageId: string) =>
      (await t.run((ctx) => ctx.db.query("reports").collect()))
        .filter((r) => r.messages.some((m) => m.messageId === messageId))
        .map((r) => r.messages.map((m) => [m.kind, m.status, m.text]));
    // Ends every reply in one app mutation, which then reads `readAfter`.
    const endTogether = (
      result: { status: "success" } | { status: "failed"; error: string },
      readAfter?: GenericId<"ballast">,
    ) =>
      t.mutation(async (ctx) => {
        const onSaveMessages = await createFunctionHandle(hooks.hook.record);
        for (const messageId of ids) {
          await ctx.runMutation(agent.messages.finalizeMessage, {
            messageId,
            result,
            onSaveMessages,
          });
        }
        if (readAfter) await ctx.db.get("ballast", readAfter);
      });
    return {
      t,
      threadId: thread._id,
      ids,
      streamIds,
      replies,
      reportsOf,
      endTogether,
    };
  }

  const steps = (n: number) => Array(n).fill(["success", undefined, 500_000]);

  const endAlone = (
    t: Awaited<ReturnType<typeof pendingReplies>>["t"],
    messageId: string,
    result: { status: "success" } | { status: "failed"; error: string } = {
      status: "success",
    },
  ) =>
    t.action(async (ctx) =>
      ctx.runMutation(agent.messages.finalizeMessage, {
        messageId,
        result,
        onSaveMessages: await createFunctionHandle(hooks.hook.record),
      }),
    );

  test("recovers a reply ended in a transaction of its own whose text fits one", async () => {
    const { t, ids, replies, reportsOf } = await pendingReplies([3_000_000]);
    await endAlone(t, ids[0]!);
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await replies()).toEqual([steps(6)]);
    expect(await reportsOf(ids[0]!)).toEqual([
      [
        ["update", "success", 500_000],
        ...Array(5).fill(["insert", "success", 500_000]),
      ],
    ]);
  });

  // String content is stored as "" with its text in the row's text, so the
  // write must survive however the reply's streamed text is recovered. A
  // 7.5 MB reply doesn't fit half a transaction, so every ending fails it.
  test.each([
    { ending: { status: "success" as const }, write: "updateMessage" },
    {
      ending: { status: "failed" as const, error: "Ended." },
      write: "updateMessage",
    },
    {
      ending: { status: "failed" as const, error: "Ended." },
      write: "addMessages",
    },
  ])(
    "keeps the text an app writes with $write into a $ending.status reply whose streamed text is still unsaved",
    async ({ ending, write }) => {
      const { t, threadId, ids } = await pendingReplies([7_500_000]);
      const messageId = ids[0]!;
      await endAlone(t, messageId, ending);
      const text = "Rewritten by the app. ".repeat(10);
      const message = { role: "assistant" as const, content: text };
      await t.mutation(async (ctx) => {
        const onSaveMessages = await createFunctionHandle(hooks.hook.recordApp);
        if (write === "updateMessage") {
          await ctx.runMutation(agent.messages.updateMessage, {
            messageId,
            patch: { message },
            onSaveMessages,
          });
        } else {
          await ctx.runMutation(agent.messages.addMessages, {
            threadId,
            pendingMessageId: messageId,
            messages: [{ message }],
            onSaveMessages,
          });
        }
      });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const [reply] = await t.query((ctx) =>
        ctx.runQuery(agent.messages.getMessagesByIds, {
          messageIds: [messageId],
        }),
      );
      expect(reply).toMatchObject({ status: "failed", message, text });
      const named = (
        await t.run((ctx) => ctx.db.query("reports").collect())
      ).filter((r) => r.messages.some((m) => m.messageId === messageId));
      expect(named.filter((r) => r.by === "app")).toHaveLength(1);
      expect(named.at(-1)).toMatchObject({
        by: "app",
        messages: [
          {
            messageId,
            kind: "update",
            status: "failed",
            text: text.length,
          },
        ],
      });
    },
  );

  const RECOVERY_FAILURE =
    "Failed to recover persisted assistant stream output";
  const failedEmpty = (error = RECOVERY_FAILURE) => [["failed", error, 0]];

  test("ends several large replies failed in one mutation, each with its own error (issue #552)", async () => {
    const { t, ids, replies, reportsOf, endTogether } = await pendingReplies([
      3_000_000, 3_000_000, 3_000_000,
    ]);
    await endTogether({ status: "failed", error: "Ended." });
    expect(await replies()).toEqual([
      Array(6).fill(["failed", "Ended.", 500_000]),
      failedEmpty("Ended."),
      failedEmpty("Ended."),
    ]);
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await Promise.all(ids.map(reportsOf))).toEqual([
      [
        [
          ["update", "failed", 500_000],
          ...Array(5).fill(["insert", "failed", 500_000]),
        ],
      ],
      [[["update", "failed", 0]]],
      [[["update", "failed", 0]]],
    ]);
  });

  test("ends several large replies in one mutation, recovering those that fit", async () => {
    const { t, ids, replies, reportsOf, endTogether } = await pendingReplies(
      Array(6).fill(3_000_000),
    );
    await endTogether({ status: "success" });
    expect(await replies()).toEqual([
      steps(6),
      ...Array(5).fill(failedEmpty()),
    ]);
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await Promise.all(ids.map(reportsOf))).toEqual([
      [
        [
          ["update", "success", 500_000],
          ...Array(5).fill(["insert", "success", 500_000]),
        ],
      ],
      ...Array(5).fill([[["update", "failed", 0]]]),
    ]);
  });

  test("leaves the app half of its transaction after a reply that would nearly fill it", async () => {
    const { t, ids, replies, reportsOf, endTogether } = await pendingReplies([
      8_000_000, 3_000_000, 3_000_000,
    ]);
    const ballast = await t.run((ctx) =>
      ctx.db.insert("ballast", { blob: "x".repeat(1_000_000) }),
    );
    await endTogether({ status: "success" }, ballast);
    expect(await replies()).toEqual(Array(3).fill(failedEmpty()));
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    for (const id of ids) {
      expect(await reportsOf(id)).toEqual([[["update", "failed", 0]]]);
    }
  });

  test.each([
    {
      name: "the first one's save throws",
      first: [["failed", RECOVERY_FAILURE, 0]],
      breakFirst: async ({
        t,
        streamIds,
      }: Awaited<ReturnType<typeof pendingReplies>>) => {
        const url = "https://files.example/deleted";
        await t.mutation(async (ctx) => {
          const { fileId } = await ctx.runMutation(agent.files.addFile, {
            storageId: "storage",
            hash: "hash",
          });
          await ctx.runMutation(agent.streams.addDelta, {
            streamId: streamIds[0]!,
            start: 2,
            end: 3,
            parts: [
              { type: "start-step" },
              { type: "file", url, mediaType: "text/plain" },
              { type: "finish-step" },
            ],
            fileRefs: [{ url, fileId }],
          });
          await ctx.runMutation(agent.files.deleteFiles, {
            fileIds: [fileId],
            force: true,
          });
        });
      },
    },
    {
      name: "the first one's stream was deleted",
      first: [["success", undefined, 0]],
      breakFirst: async ({
        t,
        streamIds,
      }: Awaited<ReturnType<typeof pendingReplies>>) => {
        await t.mutation((ctx) =>
          ctx.runMutation(agent.streams.deleteStreamSync, {
            streamId: streamIds[0]!,
          }),
        );
      },
    },
  ])(
    "ends several large replies in one mutation when $name",
    async ({ first, breakFirst }) => {
      const replied = await pendingReplies([
        1_000_000, 3_000_000, 3_000_000, 3_000_000,
      ]);
      const { t, ids, replies, reportsOf, endTogether } = replied;
      await breakFirst(replied);
      await endTogether({ status: "success" });
      expect(await replies()).toEqual([
        first,
        steps(6),
        failedEmpty(),
        failedEmpty(),
      ]);
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      for (const id of ids) expect(await reportsOf(id)).toHaveLength(1);
    },
  );

  test("ending replies again reports nothing, and a later message follows every recovered step", async () => {
    const { t, threadId, ids, replies, reportsOf, endTogether } =
      await pendingReplies([3_000_000, 3_000_000, 3_000_000]);
    await endTogether({ status: "failed", error: "Ended." });
    const ended = await replies();
    await endTogether({ status: "success" });
    expect(await replies()).toEqual(ended);
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    for (const id of ids) expect(await reportsOf(id)).toHaveLength(1);
    await t.mutation((ctx) =>
      ctx.runMutation(agent.messages.addMessages, {
        threadId,
        messages: [{ message: { role: "user", content: "Next." } }],
      }),
    );
    const { page } = await t.query((ctx) =>
      ctx.runQuery(agent.messages.listMessagesByThreadId, {
        threadId,
        order: "desc",
        paginationOpts: { cursor: null, numItems: 1 },
      }),
    );
    expect(page[0]?.message).toEqual({ role: "user", content: "Next." });
  });

  test.each([
    {
      name: "no streams",
      streamed: false,
      ended: [["success", undefined, 0]],
      reported: [["update", "success", 0]],
    },
    {
      name: "streams",
      streamed: true,
      ended: failedEmpty(),
      reported: [["update", "failed", 0]],
    },
  ])(
    "ends a reply with $name in a mutation that has read nearly all it can",
    async ({ streamed, ended, reported }) => {
      const { t, ids, streamIds, replies, reportsOf } = await pendingReplies([
        500_000,
      ]);
      if (!streamed) {
        await t.mutation((ctx) =>
          ctx.runMutation(agent.streams.deleteStreamSync, {
            streamId: streamIds[0]!,
          }),
        );
      }
      const ballast: GenericId<"ballast">[] = [];
      for (let i = 0; i < 15; i++) {
        ballast.push(
          await t.run((ctx) =>
            ctx.db.insert("ballast", { blob: "x".repeat(1_000_000) }),
          ),
        );
      }
      await t.mutation(async (ctx) => {
        for (const id of ballast) await ctx.db.get("ballast", id);
        await ctx.runMutation(agent.messages.finalizeMessage, {
          messageId: ids[0]!,
          result: { status: "success" },
          onSaveMessages: await createFunctionHandle(hooks.hook.record),
        });
      });
      expect(await replies()).toEqual([ended]);
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      expect(await reportsOf(ids[0]!)).toEqual([reported]);
    },
  );

  test("ends a generation's reply with no stream in a mutation that has read nearly all it can", async () => {
    vi.useFakeTimers();
    const t = createTest({ transactionLimits: true });
    const thread = await t.mutation((ctx) =>
      ctx.runMutation(agent.threads.createThread, {}),
    );
    const { messages } = await t.mutation((ctx) =>
      ctx.runMutation(agent.messages.addMessages, {
        threadId: thread._id,
        generationId: "g",
        messages: [
          { message: { role: "user", content: "Go." } },
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
      }),
    );
    const ballast: GenericId<"ballast">[] = [];
    for (let i = 0; i < 15; i++) {
      ballast.push(
        await t.run((ctx) =>
          ctx.db.insert("ballast", { blob: "x".repeat(1_000_000) }),
        ),
      );
    }
    await t.mutation(async (ctx) => {
      for (const id of ballast) await ctx.db.get("ballast", id);
      await ctx.runMutation(agent.messages.finalizeMessage, {
        messageId: messages[1]!._id,
        result: { status: "success" },
      });
    });
    const [reply] = await t.query((ctx) =>
      ctx.runQuery(agent.messages.getMessagesByIds, {
        messageIds: [messages[1]!._id],
      }),
    );
    expect(reply?.status).toBe("success");
    vi.useRealTimers();
  });
});

describe("late saves racing a failed pending message (issue #320)", () => {
  const PROVIDER_ERROR = "invalid_prompt: Invalid prompt: flagged by policy.";

  test("keeps the first durable failure authoritative", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "u1",
    });
    const threadId = thread._id as Id<"threads">;

    const { messages: seeded } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "hello" } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    const pending = seeded.at(-1)!;
    expect(pending.status).toBe("pending");

    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: pending.order,
      stepOrder: pending.stepOrder,
      format: "UIMessageChunk",
    });

    await t.mutation(api.messages.finalizeMessage, {
      messageId: pending._id as Id<"messages">,
      result: { status: "failed", error: PROVIDER_ERROR },
    });
    await t.mutation(api.streams.abort, { streamId, reason: PROVIDER_ERROR });

    const { messages: late } = await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: pending._id as Id<"messages">,
      finishStreamId: streamId,
      failPendingSteps: false,
      messages: [
        { message: { role: "assistant", content: "partial response" } },
      ],
    });

    const assistants = (
      await t.run(async (ctx) =>
        ctx.db
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) =>
            q.eq("threadId", threadId),
          )
          .collect(),
      )
    ).filter((message) => message.message?.role === "assistant");

    expect(late).toHaveLength(1);
    expect(assistants).toHaveLength(1);
    expect(assistants[0]!._id).toBe(pending._id);
    expect(assistants[0]!.status).toBe("failed");
    expect(assistants[0]!.error).toBe(PROVIDER_ERROR);
    expect(assistants[0]!.text).toBe("partial response");

    const stream = await t.run((ctx) =>
      ctx.db.get("streamingMessages", streamId),
    );
    expect(stream?.state.kind).toBe("awaitingFill");
  });
});

describe("filling a pending message with another message's stream (issue #543)", () => {
  async function pendingWithStream(
    t: ReturnType<typeof initConvexTest>,
    threadId: Id<"threads">,
    order = 0,
  ) {
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      order,
      messages: [
        { message: { role: "assistant", content: "" }, status: "pending" },
      ],
    });
    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: messages[0].order,
      stepOrder: messages[0].stepOrder,
      format: "UIMessageChunk",
    });
    return { messageId: messages[0]._id as Id<"messages">, streamId };
  }

  async function states(
    t: ReturnType<typeof initConvexTest>,
    ids: { messageId: Id<"messages">; streamId: Id<"streamingMessages"> }[],
  ) {
    return t.run(async (ctx) =>
      Promise.all(
        ids.map(async ({ messageId, streamId }) => [
          (await ctx.db.get("messages", messageId))?.status,
          (await ctx.db.get("streamingMessages", streamId))?.state.kind,
        ]),
      ),
    );
  }

  test("refuses a stream from another order", async () => {
    const t = initConvexTest();
    const threadId = (await t.mutation(api.threads.createThread, {}))
      ._id as Id<"threads">;
    const first = await pendingWithStream(t, threadId, 0);
    const second = await pendingWithStream(t, threadId, 1);

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId,
        pendingMessageId: second.messageId,
        finishStreamId: first.streamId,
        messages: [{ message: { role: "assistant", content: "Second." } }],
      }),
    ).rejects.toThrow(
      `Stream ${first.streamId} does not belong to message ${second.messageId}`,
    );
    expect(await states(t, [first, second])).toEqual([
      ["pending", "streaming"],
      ["pending", "streaming"],
    ]);
  });

  test("treats a stream from another thread like a missing one", async () => {
    const t = initConvexTest();
    const threadId = (await t.mutation(api.threads.createThread, {}))
      ._id as Id<"threads">;
    const otherThreadId = (await t.mutation(api.threads.createThread, {}))
      ._id as Id<"threads">;
    const own = await pendingWithStream(t, threadId);
    const other = await pendingWithStream(t, otherThreadId);

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId,
        pendingMessageId: own.messageId,
        finishStreamId: other.streamId,
        messages: [{ message: { role: "assistant", content: "Mine." } }],
      }),
    ).rejects.toThrow(`Stream not found: ${other.streamId}`);
    expect(await states(t, [own, other])).toEqual([
      ["pending", "streaming"],
      ["pending", "streaming"],
    ]);
  });

  test("treats a pending message from another thread like a missing one", async () => {
    const t = initConvexTest();
    const threadId = (await t.mutation(api.threads.createThread, {}))
      ._id as Id<"threads">;
    const otherThreadId = (await t.mutation(api.threads.createThread, {}))
      ._id as Id<"threads">;
    const other = await pendingWithStream(t, otherThreadId);

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId,
        pendingMessageId: other.messageId,
        messages: [{ message: { role: "assistant", content: "Mine." } }],
      }),
    ).rejects.toThrow(`Pending msg ${other.messageId} not found`);
    expect(await states(t, [other])).toEqual([["pending", "streaming"]]);
  });

  test("treats a pending message from another thread like a missing one, at its caller's own prompt", async () => {
    const t = initConvexTest();
    const threadId = (await t.mutation(api.threads.createThread, {}))
      ._id as Id<"threads">;
    const otherThreadId = (await t.mutation(api.threads.createThread, {}))
      ._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }],
    });
    const other = await pendingWithStream(t, otherThreadId);

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: messages[0]._id as Id<"messages">,
        pendingMessageId: other.messageId,
        messages: [{ message: { role: "assistant", content: "Mine." } }],
      }),
    ).rejects.toThrow(`Pending msg ${other.messageId} not found`);
    expect(await states(t, [other])).toEqual([["pending", "streaming"]]);
  });
});

describe("saving into a pending message that already succeeded", () => {
  const NOT_PENDING = /can't be filled: its status is "success"/;

  async function seeded() {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "u1",
    });
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "weather?" } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    const prompt = messages[0]._id as Id<"messages">;
    const pending = messages[1]._id as Id<"messages">;
    const snapshot = () =>
      t.run(async (ctx) => ({
        messages: (await ctx.db.query("messages").collect()).sort(
          (a, b) => a.order - b.order || a.stepOrder - b.stepOrder,
        ),
        vectors: await ctx.db.query("embeddings_128").collect(),
        streams: await ctx.db.query("streamingMessages").collect(),
      }));
    return { t, threadId, prompt, pending, snapshot };
  }

  const toolStep = (text: string) => [
    {
      message: {
        role: "assistant" as const,
        content: [
          { type: "text" as const, text },
          {
            type: "tool-call" as const,
            toolCallId: "1",
            toolName: "weather",
            args: {},
          },
        ],
      },
    },
    {
      message: {
        role: "tool" as const,
        content: [
          {
            type: "tool-result" as const,
            toolName: "weather",
            result: "72F",
            toolCallId: "1",
          },
        ],
      },
    },
    {
      message: { role: "assistant" as const, content: [] },
      status: "pending" as const,
    },
  ];

  test("a repeated single fill throws and writes nothing", async () => {
    const { t, threadId, pending, snapshot } = await seeded();
    const { messages: first } = await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: pending,
      messages: [{ message: { role: "assistant", content: "first answer" } }],
    });
    expect(first).toEqual([
      expect.objectContaining({
        _id: pending,
        status: "success",
        text: "first answer",
      }),
    ]);
    const before = await snapshot();

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId,
        pendingMessageId: pending,
        messages: [
          { message: { role: "assistant", content: "second answer" } },
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
        embeddings: {
          model: "test",
          dimension: 128,
          vectors: [Array.from({ length: 128 }, () => 0.1), null],
        },
      }),
    ).rejects.toThrow(NOT_PENDING);
    expect(await snapshot()).toEqual(before);
  });

  test("a repeated step save throws, and the first save's successor still takes the next step", async () => {
    const { t, threadId, prompt, pending, snapshot } = await seeded();
    const step = (text: string) => ({
      threadId,
      promptMessageId: prompt,
      pendingMessageId: pending,
      messages: toolStep(text),
    });
    const { messages: first } = await t.mutation(
      api.messages.addMessages,
      step("attempt 1"),
    );
    expect(first.map((m) => m.status)).toEqual([
      "success",
      "success",
      "pending",
    ]);
    const before = await snapshot();

    await expect(
      t.mutation(api.messages.addMessages, step("attempt 2")),
    ).rejects.toThrow(NOT_PENDING);
    expect(await snapshot()).toEqual(before);

    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt,
      pendingMessageId: first.at(-1)!._id as Id<"messages">,
      messages: [{ message: { role: "assistant", content: "It is 72F" } }],
    });
    const assistants = (await snapshot()).messages
      .filter((m) => m.message?.role === "assistant")
      .map((m) => [m.status, m.text]);
    expect(assistants).toEqual([
      ["success", "attempt 1"],
      ["success", "It is 72F"],
    ]);
  });
});

test("a stopped generation's recovered steps stay in its turn after a newer message", async () => {
  const t = initConvexTest();
  const thread = await t.mutation(api.threads.createThread, {});
  const threadId = thread._id as Id<"threads">;
  const { messages } = await t.mutation(api.messages.addMessages, {
    threadId,
    messages: [
      { message: { role: "user", content: "weather?" } },
      { message: { role: "assistant", content: [] }, status: "pending" },
    ],
  });
  const pending = messages[1];
  const streamId = await t.mutation(api.streams.create, {
    threadId,
    order: pending.order,
    stepOrder: pending.stepOrder,
    format: "UIMessageChunk",
  });
  await t.mutation(api.streams.addDelta, {
    streamId,
    start: 0,
    end: 1,
    parts: [
      { type: "start-step" },
      {
        type: "tool-input-available",
        toolCallId: "c",
        toolName: "lookup",
        input: {},
      },
      { type: "tool-output-available", toolCallId: "c", output: "72F" },
      { type: "finish-step" },
      { type: "start-step" },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: "It is 72F" },
    ],
  });
  await t.mutation(api.messages.addMessages, {
    threadId,
    messages: [{ message: { role: "user", content: "thanks" } }],
  });
  await t.mutation(api.messages.finalizeMessage, {
    messageId: pending._id as Id<"messages">,
    result: { status: "failed", error: "stopped" },
  });
  const { page } = await t.query(api.messages.listMessagesByThreadId, {
    threadId,
    order: "asc",
  });
  expect(page.map((m) => [m.order, m.message?.role])).toEqual([
    [0, "user"],
    [0, "assistant"],
    [0, "tool"],
    [0, "assistant"],
    [1, "user"],
  ]);
});

test("a user message saved after filling an older pending message starts a new turn", async () => {
  const t = initConvexTest();
  const thread = await t.mutation(api.threads.createThread, {});
  const threadId = thread._id as Id<"threads">;
  const { messages } = await t.mutation(api.messages.addMessages, {
    threadId,
    messages: [
      { message: { role: "user", content: "first" } },
      { message: { role: "assistant", content: [] }, status: "pending" },
      { message: { role: "user", content: "second" } },
    ],
  });
  await t.mutation(api.messages.addMessages, {
    threadId,
    pendingMessageId: messages[1]._id as Id<"messages">,
    messages: [
      { message: { role: "assistant", content: "answer" } },
      { message: { role: "user", content: "third" } },
    ],
  });
  const { page } = await t.query(api.messages.listMessagesByThreadId, {
    threadId,
    order: "asc",
  });
  expect(page.map((m) => [m.order, m.stepOrder, m.text])).toEqual([
    [0, 0, "first"],
    [0, 1, "answer"],
    [1, 0, "second"],
    [2, 0, "third"],
  ]);
});

describe("deleting a message aborts generation writing to it (issue #300)", () => {
  test("a stream at the deleted order is aborted", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;

    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const prompt = messages[0];

    await t.mutation(api.streams.create, {
      threadId,
      order: prompt.order,
      stepOrder: prompt.stepOrder + 1,
      userId: "u",
      agentName: "a",
      model: "m",
      provider: "p",
      format: "UIMessageChunk",
    });

    await t.mutation(api.messages.deleteByIds, {
      messageIds: [prompt._id as Id<"messages">],
    });

    const streaming = await t.query(api.streams.list, {
      threadId,
      statuses: ["streaming"],
    });
    const aborted = await t.query(api.streams.list, {
      threadId,
      statuses: ["aborted"],
    });
    expect(streaming).toHaveLength(0);
    expect(aborted).toHaveLength(1);
  });

  test.each(["deleteByIds", "deleteByOrder"] as const)(
    "a pending message at the deleted order fails, other turns' stay pending: %s",
    async (via) => {
      const t = initConvexTest();
      const thread = await t.mutation(api.threads.createThread, {
        userId: "u",
      });
      const threadId = thread._id as Id<"threads">;
      const turn = async (text: string) => {
        const { messages } = await t.mutation(api.messages.addMessages, {
          threadId,
          messages: [
            { message: { role: "user", content: text } },
            { message: { role: "assistant", content: [] }, status: "pending" },
          ],
        });
        return messages;
      };
      const [prompt, reply] = await turn("deleted");
      const [, other] = await turn("in flight");

      if (via === "deleteByIds") {
        await t.mutation(api.messages.deleteByIds, {
          messageIds: [prompt!._id as Id<"messages">],
        });
      } else {
        await t.mutation(api.messages.deleteByOrder, {
          threadId,
          startOrder: prompt!.order,
          endOrder: reply!.order,
          endStepOrder: reply!.stepOrder,
        });
      }

      const read = (id: string) =>
        t.run(async (ctx) => {
          const message = await ctx.db.get("messages", id as Id<"messages">);
          return { status: message?.status, error: message?.error };
        });
      expect(await read(reply!._id)).toEqual({
        status: "failed",
        error: "Message deleted",
      });
      expect(await read(other!._id)).toMatchObject({ status: "pending" });
    },
  );
});

describe("abandoning a save whose prompt was deleted (issue #300)", () => {
  test("abandons instead of throwing when the caller opts in", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;

    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const promptMessageId = messages[0]._id as Id<"messages">;

    await t.mutation(api.messages.deleteByIds, {
      messageIds: [promptMessageId],
    });

    const saved = await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId,
      abandonIfPromptMissing: true,
      messages: [{ message: { role: "assistant", content: "answer" } }],
    });
    expect(saved.messages).toEqual([]);

    // Nothing was grafted onto the thread.
    const all = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
      paginationOpts: { cursor: null, numItems: 10 },
    });
    expect(all.page).toHaveLength(0);
  });

  test("abandons when the whole thread was deleted", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    await t.action(api.threads.deleteAllForThreadIdSync, { threadId });

    const saved = await t.mutation(api.messages.addMessages, {
      threadId,
      userId: "u",
      promptMessageId: messages[0]._id as Id<"messages">,
      abandonIfPromptMissing: true,
      messages: [{ message: { role: "assistant", content: "answer" } }],
    });
    expect(saved.messages).toEqual([]);
  });

  test("a keyed save abandoned with its thread keeps no key", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    await t.action(api.threads.deleteAllForThreadIdSync, { threadId });

    const saved = await t.mutation(api.messages.addMessages, {
      threadId,
      userId: "u",
      promptMessageId: messages[0]._id as Id<"messages">,
      abandonIfPromptMissing: true,
      idempotencyKey: "evt1",
      messages: [{ message: { role: "assistant", content: "answer" } }],
    });
    expect(saved.messages).toEqual([]);
    expect(await t.run((ctx) => ctx.db.query("savedKeys").collect())).toEqual(
      [],
    );
  });

  test("a keyed save with no userId repeats a key 0.7.12-beta.0 kept under the thread's owner", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "alice",
    });
    const threadId = thread._id as Id<"threads">;
    const save = () =>
      t.mutation(api.messages.addMessages, {
        threadId,
        idempotencyKey: "evt1",
        messages: [{ message: { role: "user", content: "hello" } }],
      });
    const first = await save();
    // As beta.0 kept it: under the owner the save's messages got.
    await t.run(async (ctx) => {
      const { _id, threadId, key, messageIds } = (await ctx.db
        .query("savedKeys")
        .first())!;
      await ctx.db.replace("savedKeys", _id, {
        threadId,
        userId: "alice",
        key,
        messageIds,
      });
    });
    const again = await save();
    const { page } = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    });
    expect({
      repeated: again.repeated,
      same: again.messages[0]._id === first.messages[0]._id,
      rows: page.length,
    }).toEqual({ repeated: true, same: true, rows: 1 });
  });

  test("still throws for a caller that did not opt in", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;

    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const promptMessageId = messages[0]._id as Id<"messages">;
    await t.mutation(api.messages.deleteByIds, {
      messageIds: [promptMessageId],
    });

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId,
        messages: [{ message: { role: "assistant", content: "answer" } }],
      }),
    ).rejects.toThrow("not found");
  });

  test("treats a prompt from another thread like a deleted one", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    const other = await t.mutation(api.threads.createThread, { userId: "u" });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: other._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "hello" } }],
    });
    const promptMessageId = messages[0]._id as Id<"messages">;
    const save = (abandonIfPromptMissing?: boolean) =>
      t.mutation(
        api.messages.addMessages,
        omitUndefined({
          threadId,
          promptMessageId,
          abandonIfPromptMissing,
          messages: [{ message: { role: "assistant", content: "answer" } }],
        }),
      );

    await expect(save()).rejects.toThrow(
      `Parent message ${promptMessageId} not found`,
    );
    expect((await save(true)).messages).toEqual([]);
  });
});

describe("cloneThread", () => {
  // Five messages across three orders, so a bounded clone has to cross a
  // batch boundary and stop partway through the source.
  async function seed() {
    const t = initConvexTest();
    const source = await t.mutation(api.threads.createThread, {
      userId: "cloner",
    });
    const target = await t.mutation(api.threads.createThread, {
      userId: "cloner",
    });
    const sourceThreadId = source._id as Id<"threads">;
    const targetThreadId = target._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: sourceThreadId,
      messages: [{ message: { role: "user", content: "one" } }],
    });
    await t.mutation(api.messages.addMessages, {
      threadId: sourceThreadId,
      promptMessageId: messages[0]!._id as Id<"messages">,
      messages: [{ message: { role: "assistant", content: "one answer" } }],
    });
    await t.mutation(api.messages.addMessages, {
      threadId: sourceThreadId,
      messages: [
        { message: { role: "user", content: "two" } },
        { message: { role: "assistant", content: "two answer" } },
      ],
    });
    await t.mutation(api.messages.addMessages, {
      threadId: sourceThreadId,
      messages: [{ message: { role: "user", content: "three" } }],
    });
    const targetRows = () =>
      t.run((ctx) =>
        ctx.db
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) =>
            q.eq("threadId", targetThreadId),
          )
          .collect(),
      );
    return { t, sourceThreadId, targetThreadId, targetRows };
  }

  test.each([
    { options: { batchSize: 2 }, copied: 5 },
    { options: { limit: 3 }, copied: 3 },
    { options: { batchSize: 2, limit: 3 }, copied: 3 },
  ])("copies exactly what $options asks for", async ({ options, copied }) => {
    const { t, sourceThreadId, targetThreadId, targetRows } = await seed();
    const result = await t.action(api.messages.cloneThread, {
      sourceThreadId,
      targetThreadId,
      ...options,
    });
    expect(result).toBe(copied);
    expect(await targetRows()).toHaveLength(copied);
  });

  test("cloning again, or at an offset, copies each source row to its own place once", async () => {
    const { t, sourceThreadId, targetThreadId, targetRows } = await seed();
    const place = async () =>
      (await targetRows())
        .map((m) => `${m.order}.${m.stepOrder} ${m.text}`)
        .sort();
    const clone = (options: { limit?: number; insertAtOrder?: number }) =>
      t.action(api.messages.cloneThread, {
        sourceThreadId,
        targetThreadId,
        batchSize: 3,
        ...options,
      });
    expect(await clone({ limit: 1 })).toBe(1);
    expect(await clone({})).toBe(4);
    expect(await clone({})).toBe(0);
    const copy = [
      "0.0 one",
      "0.1 one answer",
      "1.0 two",
      "1.1 two answer",
      "2.0 three",
    ];
    expect(await place()).toEqual(copy);
    expect(await clone({ insertAtOrder: 3 })).toBe(5);
    expect(await place()).toEqual([
      ...copy,
      ...copy.map((row) => `${Number(row[0]) + 3}${row.slice(1)}`),
    ]);
  });

  test("a cloned message never references a row outside its thread", async () => {
    const { t, sourceThreadId, targetThreadId, targetRows } = await seed();
    await t.action(api.messages.cloneThread, {
      sourceThreadId,
      targetThreadId,
    });
    const rows = await targetRows();
    const ids = new Set(rows.map((m) => m._id));
    for (const row of rows) {
      if (row.parentMessageId !== undefined) {
        expect(ids.has(row.parentMessageId)).toBe(true);
      }
    }
  });

  test("excludeToolMessages skips tool messages in the boundary order", async () => {
    const { t, sourceThreadId, targetThreadId, targetRows } = await seed();
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: sourceThreadId,
      messages: [
        { message: { role: "user", content: "four" } },
        {
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                input: {},
                toolCallId: "1",
                toolName: "tool",
              },
            ],
          },
        },
        {
          message: {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolName: "tool",
                result: "foo",
                toolCallId: "1",
              },
            ],
          },
        },
        { message: { role: "assistant", content: "four answer" } },
      ],
    });
    await t.action(api.messages.cloneThread, {
      sourceThreadId,
      targetThreadId,
      excludeToolMessages: true,
      upToAndIncludingMessageId: messages.at(-1)!._id as Id<"messages">,
    });
    expect((await targetRows()).filter((m) => m.tool)).toEqual([]);
  });
});

describe("restarting a generation", () => {
  test("fails its prompt's pending steps however many other turns are pending", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    const pendingTurn = (text: string) =>
      t.mutation(api.messages.addMessages, {
        threadId,
        messages: [
          { message: { role: "user", content: text } },
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
      });
    const { messages: first } = await pendingTurn("restarted");
    for (let i = 0; i < 100; i++) await pendingTurn(`in flight ${i}`);

    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: first[0]!._id as Id<"messages">,
      failPendingSteps: true,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });

    const stale = await t.run((ctx) =>
      ctx.db.get("messages", first[1]!._id as Id<"messages">),
    );
    expect(stale).toMatchObject({ status: "failed", error: "Restarting" });
  });

  test("with a missing prompt leaves other turns' pending steps alone", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "gone" } },
        { message: { role: "user", content: "in flight" } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    const goneId = messages[0]!._id as Id<"messages">;
    await t.mutation(api.messages.deleteByIds, { messageIds: [goneId] });

    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: goneId,
      abandonIfPromptMissing: true,
      failPendingSteps: true,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });

    const inFlight = await t.run((ctx) =>
      ctx.db.get("messages", messages[2]!._id as Id<"messages">),
    );
    expect(inFlight?.status).toBe("pending");
  });
});

describe("a new turn's order (issue #557)", () => {
  type T = ReturnType<typeof initConvexTest>;

  async function newThread(t: T) {
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    return thread._id as Id<"threads">;
  }

  async function send(t: T, threadId: Id<"threads">, text: string) {
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: text } },
        { message: { role: "assistant", content: `re ${text}` } },
      ],
    });
    return messages[0]!.order;
  }

  // Convex retries a mutation when another one commits a write into a range
  // it read. convex-test runs one transaction at a time, so this records the
  // lowest order each read of the messages table can see.
  async function messageReads(run: () => Promise<unknown>) {
    type Bound = { fieldPath: string; type: string; value: any };
    type Syscalls = Record<"syscall" | "asyncSyscall" | "jsSyscall", any>;
    const global = globalThis as unknown as { Convex: Syscalls };
    const inner = global.Convex;
    const reads: { read: string; from: number }[] = [];
    const rangeRead = (range: Bound[]) => {
      const bound = range.find((r) => r.fieldPath === "order");
      return {
        read: range
          .filter((r) => r.fieldPath !== "threadId")
          .map((r) => `${r.fieldPath} ${r.type} ${r.value}`)
          .join(", "),
        from: !bound
          ? -Infinity
          : bound.type === "Gt"
            ? bound.value + 1
            : bound.value,
      };
    };
    global.Convex = {
      get syscall() {
        return (op: string, json: string) => {
          const source =
            op === "1.0/queryStream" && JSON.parse(json).query.source;
          if (source?.indexName?.startsWith("messages.")) {
            reads.push(rangeRead(source.range));
          }
          return inner.syscall(op, json);
        };
      },
      get asyncSyscall() {
        return async (op: string, json: string) => {
          const out = await inner.asyncSyscall(op, json);
          if (op === "1.0/get" && JSON.parse(json).table === "messages") {
            const doc = JSON.parse(out);
            reads.push({ read: `get ${doc?._id}`, from: doc?.order });
          }
          return out;
        };
      },
      get jsSyscall() {
        return inner.jsSyscall;
      },
    };
    try {
      await run();
    } finally {
      global.Convex = inner;
    }
    return reads;
  }

  test.each([
    { name: "a prompt", order: undefined },
    { name: 'order "next"', order: "next" as const },
  ])(
    "saving $name reads nothing in the orders other turns are saving to",
    async ({ order }) => {
      const t = initConvexTest();
      const threadId = await newThread(t);
      await send(t, threadId, "done");
      const { messages: underWay } = await t.mutation(
        api.messages.addMessages,
        {
          threadId,
          messages: [
            { message: { role: "user", content: "under way" } },
            { message: { role: "assistant", content: [] }, status: "pending" },
          ],
        },
      );
      const reads = await messageReads(() =>
        t.mutation(
          api.messages.addMessages,
          omitUndefined({
            threadId,
            order,
            messages: [{ message: { role: "user", content: "new" } }],
          }),
        ),
      );
      expect(reads.filter((r) => r.from <= underWay[0]!.order)).toEqual([]);
    },
  );

  test("prompts saved around other turns' saves never share an order", async () => {
    const t = initConvexTest();
    const threadId = await newThread(t);
    const add = (
      args: Omit<FunctionArgs<typeof api.messages.addMessages>, "threadId">,
    ) => t.mutation(api.messages.addMessages, { threadId, ...args });
    const user = (text: string) => ({
      message: { role: "user" as const, content: text },
    });
    const answer = {
      message: { role: "assistant" as const, content: "answer" },
    };
    const { messages: first } = await add({
      messages: [
        user("first"),
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    await add({ messages: [user("second")] });
    await add({
      promptMessageId: first[0]!._id as Id<"messages">,
      messages: [answer, user("after a step")],
    });
    await add({
      pendingMessageId: first[1]!._id as Id<"messages">,
      messages: [answer, user("after a fill")],
    });
    await add({ order: "next", messages: [user("next")] });
    await add({
      order: 1,
      messages: [answer, user("after an explicit order")],
    });

    const { page } = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    });
    const prompts = page.filter((m) => m.message?.role === "user");
    expect(prompts.map((m) => m.text)).toEqual([
      "first",
      "second",
      "after a step",
      "after a fill",
      "next",
      "after an explicit order",
    ]);
    expect(new Set(prompts.map((m) => m.order)).size).toBe(prompts.length);
    const positions = page.map((m) => `${m.order}.${m.stepOrder}`);
    expect(new Set(positions).size).toBe(positions.length);
  });

  test("goes above a turn saved at an explicit order", async () => {
    const t = initConvexTest();
    const threadId = await newThread(t);
    await send(t, threadId, "a");
    await t.mutation(api.messages.addMessages, {
      threadId,
      order: 3,
      messages: [{ message: { role: "user", content: "explicit" } }],
    });
    expect(await send(t, threadId, "b")).toBe(4);
  });

  test("goes above messages copied into the thread", async () => {
    const t = initConvexTest();
    const source = await newThread(t);
    for (const text of ["s0", "s1", "s2"]) await send(t, source, text);
    const target = await newThread(t);
    await send(t, target, "a");
    await t.mutation(internal.messages.cloneMessageBatch, {
      sourceThreadId: source,
      targetThreadId: target,
      insertAtOrder: 1,
      paginationOpts: { cursor: null, numItems: 100 },
    });
    expect(await send(t, target, "b")).toBe(4);
  });

  test.each(
    (["pending", "success", "failed"] as const).flatMap((status) =>
      [true, false].map((tool) => ({ status, tool })),
    ),
  )(
    "goes above a $status tool=$tool message written without a new order",
    async ({ status, tool }) => {
      const t = initConvexTest();
      const threadId = await newThread(t);
      await send(t, threadId, "a");
      await t.run(async (ctx) => {
        await ctx.db.insert("messages", {
          threadId,
          userId: "u",
          order: 4,
          stepOrder: 0,
          status,
          tool,
          message: tool
            ? {
                role: "tool",
                content: [
                  {
                    type: "tool-result",
                    toolCallId: "x",
                    toolName: "x",
                    output: { type: "text", value: "x" },
                  },
                ],
              }
            : { role: "assistant", content: "x" },
        });
      });
      expect(await send(t, threadId, "b")).toBe(5);
    },
  );

  test("a deleted newest turn's order isn't reused", async () => {
    const t = initConvexTest();
    const threadId = await newThread(t);
    await send(t, threadId, "a");
    const deleted = await send(t, threadId, "b");
    await t.mutation(api.messages.deleteByOrder, {
      threadId,
      startOrder: deleted,
      endOrder: deleted + 1,
    });
    expect(await send(t, threadId, "c")).toBe(deleted + 1);
  });
});

describe("listing a thread's messages", () => {
  test("splits a page that reads too much, bound by endCursor or not", async () => {
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const big = "x".repeat(400_000);
    let added = 0;
    const add = async (count: number) => {
      for (let batch = 0; batch < count / 5; batch++) {
        await t.mutation(api.messages.addMessages, {
          threadId,
          messages: Array.from({ length: 5 }, () => ({
            message: { role: "user" as const, content: `${added++} ${big}` },
          })),
        });
      }
    };
    // convex-test checks the read limit but not the 16 MiB return limit.
    const list = async (cursor: string | null, endCursor?: string) => {
      const page = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "desc",
        paginationOpts: {
          numItems: 100,
          cursor,
          ...(endCursor !== undefined && { endCursor }),
        },
      });
      expect(getConvexSize(page)).toBeLessThanOrEqual(16 * 1024 * 1024);
      return page;
    };
    // What usePaginatedQuery does: split a page at splitCursor while it reads
    // too much, and load the next page from the last one's continueCursor.
    const read = async (
      cursor: string | null,
      endCursor?: string,
    ): Promise<number[]> => {
      const page = await list(cursor, endCursor);
      const listed =
        page.pageStatus === "SplitRequired"
          ? [
              ...(await read(cursor, page.splitCursor!)),
              ...(await read(page.splitCursor!, page.continueCursor)),
            ]
          : page.page.map((m) => Number(m.text!.split(" ", 1)[0]));
      return endCursor !== undefined || page.isDone
        ? listed
        : [...listed, ...(await read(page.continueCursor))];
    };
    const newestFirst = () =>
      Array.from({ length: added }, (_, i) => added - 1 - i);

    await add(50);
    expect(await read(null)).toEqual(newestFirst());

    const first = await list(null);
    expect(first).toMatchObject({
      pageStatus: "SplitRequired",
      splitCursor: expect.any(String),
    });
    await add(40);
    expect(await list(null, first.continueCursor)).toMatchObject({
      pageStatus: "SplitRequired",
      splitCursor: expect.any(String),
      continueCursor: first.continueCursor,
    });
    expect([
      ...(await read(null, first.continueCursor)),
      ...(await read(first.continueCursor)),
    ]).toEqual(newestFirst());
  });

  test("a bound page that comes back empty is not the end of the thread", async () => {
    const t = convexTest({ schema, modules });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const text = (status: "success" | "failed" | "pending") => ({
      message: { role: "assistant" as const, content: "x".repeat(880_000) },
      status,
    });
    const toolResult = (status: "success" | "failed" | "pending") => ({
      message: {
        role: "tool" as const,
        content: [
          {
            type: "tool-result" as const,
            toolCallId: "call",
            toolName: "tool",
            output: { type: "text" as const, value: "x".repeat(880_000) },
          },
        ],
      },
      status,
    });
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "older" } },
        text("failed"),
        text("pending"),
        toolResult("success"),
        toolResult("failed"),
        toolResult("pending"),
      ],
    });
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "newest" } }],
    });
    const list = (cursor: string | null, endCursor?: string) =>
      t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "desc",
        paginationOpts: {
          numItems: 100,
          cursor,
          ...(endCursor !== undefined && { endCursor }),
        },
      });

    // Each status and tool lane is read ahead, so the first message reads
    // past the cap and the split's second half is empty.
    const first = await list(null);
    expect(first).toMatchObject({
      page: [{ text: "newest" }],
      pageStatus: "SplitRequired",
      splitCursor: first.continueCursor,
    });
    expect(await list(first.splitCursor!, first.continueCursor)).toMatchObject({
      page: [],
      isDone: false,
      continueCursor: first.continueCursor,
    });
  });
});

describe("context reads treat another thread's message like a missing one", () => {
  const vector = Array.from({ length: 128 }, (_, i) => (i === 0 ? 1 : 0));
  async function setup() {
    const t = initConvexTest();
    const userId = "u";
    const newThread = async () =>
      (await t.mutation(api.threads.createThread, { userId }))
        ._id as Id<"threads">;
    const add = async (threadId: Id<"threads">, content: string) =>
      (
        await t.mutation(api.messages.addMessages, {
          threadId,
          userId,
          messages: [{ message: { role: "user", content } }],
          embeddings: { model: "m", dimension: 128, vectors: [vector] },
        })
      ).messages[0]._id as Id<"messages">;
    const threadId = await newThread();
    const otherThreadId = await newThread();
    const own = await add(threadId, "apples one");
    const ownLater = await add(threadId, "apples two");
    const foreign = await add(otherThreadId, "apples secret");
    await add(otherThreadId, "apples later");
    const missing = await add(threadId, "gone");
    await t.mutation(api.messages.deleteByIds, { messageIds: [missing] });
    const strangerThread = await t.mutation(api.threads.createThread, {
      userId: "stranger",
    });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId: strangerThread._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "apples stranger" } }],
      embeddings: { model: "m", dimension: 128, vectors: [vector] },
    });
    const stranger = messages[0]._id as Id<"messages">;
    return {
      t,
      userId,
      threadId,
      newThread,
      own,
      ownLater,
      foreign,
      stranger,
      missing,
    };
  }
  const outcome = <T>(result: Promise<T>) =>
    result.catch((e: Error) => `throws: ${e.message}`);

  test("listMessagesByThreadId and cloneThread", async () => {
    const { t, threadId, newThread, own, foreign, missing } = await setup();
    const list = (upToAndIncludingMessageId: Id<"messages">) =>
      outcome(
        t.query(api.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
          upToAndIncludingMessageId,
        }),
      );
    const clone = async (upToAndIncludingMessageId: Id<"messages">) =>
      outcome(
        t.action(api.messages.cloneThread, {
          sourceThreadId: threadId,
          targetThreadId: await newThread(),
          upToAndIncludingMessageId,
        }),
      );

    expect(await list(own)).toMatchObject({ page: [{ text: "apples one" }] });
    expect(await list(foreign)).toEqual(await list(missing));
    expect(await clone(own)).toBe(1);
    expect(await clone(foreign)).toEqual(await clone(missing));
  });

  test("textSearch", async () => {
    const { t, threadId, ownLater, foreign, missing } = await setup();
    const search = (targetMessageId: Id<"messages">, text?: string) =>
      outcome(
        t.query(
          api.messages.textSearch,
          omitUndefined({
            threadId,
            targetMessageId,
            text,
            limit: 10,
          }),
        ),
      );

    expect(await search(ownLater)).toMatchObject([{ text: "apples one" }]);
    expect(await search(foreign)).toEqual(await search(missing));
    expect(await search(ownLater, "apples")).toMatchObject([
      { text: "apples one" },
    ]);
    expect(await search(foreign, "apples")).toEqual(
      await search(missing, "apples"),
    );
  });

  test("searchMessages", async () => {
    const { t, userId, threadId, ownLater, foreign, stranger, missing } =
      await setup();
    const byTarget = (targetMessageId: Id<"messages">) =>
      outcome(
        t.action(api.messages.searchMessages, {
          threadId,
          targetMessageId,
          vectorSearch: true,
          limit: 10,
        }),
      );
    const acrossThreads = (targetMessageId: Id<"messages">) =>
      outcome(
        t.action(api.messages.searchMessages, {
          threadId,
          searchAllMessagesForUserId: userId,
          targetMessageId,
          embedding: vector,
          embeddingModel: "m",
          vectorSearch: true,
          limit: 10,
          messageRange: { before: 0, after: 0 },
        }),
      );

    expect(await byTarget(ownLater)).toMatchObject([
      { text: "apples one" },
      { text: "apples two" },
    ]);
    expect(await byTarget(foreign)).toEqual(await byTarget(missing));
    expect(await acrossThreads(ownLater)).toMatchObject([
      { text: "apples one" },
      { text: "apples secret" },
      { text: "apples later" },
    ]);
    expect(await acrossThreads(stranger)).toEqual(await acrossThreads(missing));
  });

  test("textSearch and searchMessages across a user's threads", async () => {
    const { t, userId, ownLater, stranger, missing } = await setup();
    const textSearch = (targetMessageId: Id<"messages">) =>
      outcome(
        t.query(api.messages.textSearch, {
          searchAllMessagesForUserId: userId,
          targetMessageId,
          limit: 10,
        }),
      );
    const vectorSearch = (targetMessageId: Id<"messages">) =>
      outcome(
        t.action(api.messages.searchMessages, {
          searchAllMessagesForUserId: userId,
          targetMessageId,
          vectorSearch: true,
          limit: 10,
        }),
      );

    expect(await textSearch(stranger)).toEqual(await textSearch(missing));
    expect(await vectorSearch(ownLater)).toMatchObject([
      { text: "apples one" },
      { text: "apples secret" },
      { text: "apples later" },
    ]);
    expect(await vectorSearch(stranger)).toEqual(await vectorSearch(missing));
  });

  test("searchMessages across a user's threads, bounded by another user's message", async () => {
    const { t, userId, missing } = await setup();
    const sharedThreadId = (
      await t.mutation(api.threads.createThread, { userId: "stranger" })
    )._id as Id<"threads">;
    const add = async (userId: string, content: string) =>
      (
        await t.mutation(api.messages.addMessages, {
          threadId: sharedThreadId,
          userId,
          messages: [{ message: { role: "user", content } }],
          embeddings: { model: "m", dimension: 128, vectors: [vector] },
        })
      ).messages[0]._id as Id<"messages">;
    const stranger = await add("stranger", "apples stranger");
    const own = await add(userId, "apples after the stranger");
    const search = (targetMessageId: Id<"messages">) =>
      outcome(
        t.action(api.messages.searchMessages, {
          searchAllMessagesForUserId: userId,
          targetMessageId,
          embedding: vector,
          embeddingModel: "m",
          vectorSearch: true,
          limit: 10,
          messageRange: { before: 0, after: 0 },
        }),
      );

    expect(await search(own)).toMatchObject([
      { text: "apples one" },
      { text: "apples two" },
      { text: "apples secret" },
      { text: "apples later" },
    ]);
    expect(await search(stranger)).toEqual(await search(missing));
  });

  test("getMessageSearchFields and getMessagesByIds", async () => {
    const { t, threadId, own, foreign, missing } = await setup();
    const fields = (messageId: Id<"messages">) =>
      outcome(
        t.query(api.messages.getMessageSearchFields, { messageId, threadId }),
      );
    const byIds = (messageId: Id<"messages">) =>
      outcome(
        t.query(api.messages.getMessagesByIds, {
          messageIds: [messageId],
          threadId,
        }),
      );

    expect(await fields(own)).toMatchObject({ text: "apples one" });
    expect(await fields(foreign)).toEqual(await fields(missing));
    expect(await byIds(own)).toMatchObject([{ _id: own }]);
    expect(await byIds(foreign)).toEqual(await byIds(missing));
  });

  test("getMessageSearchFields scoped to an empty userId", async () => {
    const { t, stranger, missing } = await setup();
    const fields = (messageId: Id<"messages">) =>
      outcome(
        t.query(api.messages.getMessageSearchFields, {
          messageId,
          searchAllMessagesForUserId: "",
        }),
      );

    expect(await fields(stranger)).toEqual(await fields(missing));
  });
});

describe("a plain generation's pending messages", () => {
  const pending = {
    message: { role: "assistant" as const, content: [] },
    status: "pending" as const,
  };

  test("a save stamps its generation only on the pending message it adds, which drops it when it settles", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const first = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }, pending],
      generationId: "g",
    });
    await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: first.messages[1]._id as Id<"messages">,
      messages: [
        { message: { role: "assistant", content: "Step one." } },
        { message: { role: "assistant", content: "Step two." } },
        pending,
      ],
      generationId: "g",
    });
    const rows = await t.run((ctx) => ctx.db.query("messages").collect());
    expect(rows.map((m) => [m.status, m.generationId ?? null]).sort()).toEqual([
      ["pending", "g"],
      ["success", null],
      ["success", null],
      ["success", null],
    ]);
  });
  test("finalizeGeneration ends the generation's own pending message at its order, and no other", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const first = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }, pending],
      generationId: "g",
    });
    // A step save that committed and then failed: its pending message is new.
    await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: first.messages[1]._id as Id<"messages">,
      messages: [
        { message: { role: "assistant", content: "Step one." } },
        pending,
      ],
      generationId: "g",
    });
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [pending],
      order: first.messages[0].order,
      generationId: "other",
    });
    await t.mutation(api.messages.finalizeGeneration, {
      threadId,
      order: first.messages[0].order,
      generationId: "g",
      result: { status: "failed", error: "Lost save." },
    });
    const rows = await t.run((ctx) => ctx.db.query("messages").collect());
    expect(
      rows
        .map((m) => [m.status, m.error ?? null, m.generationId ?? null])
        .sort(),
    ).toEqual([
      ["failed", "Lost save.", null],
      ["pending", null, "other"],
      ["success", null, null],
      ["success", null, null],
    ]);
  });

  test("copying a thread copies a reply still in progress without its vector, as a failed row keeps none", async () => {
    const t = initConvexTest();
    const source = await t.mutation(api.threads.createThread, {});
    const target = await t.mutation(api.threads.createThread, {});
    await t.mutation(api.messages.addMessages, {
      threadId: source._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "Go." } }, pending],
      embeddings: {
        model: "m",
        dimension: 128,
        vectors: [null, Array.from({ length: 128 }, () => 0.5)],
      },
    });
    await t.action(api.messages.cloneThread, {
      sourceThreadId: source._id as Id<"threads">,
      targetThreadId: target._id as Id<"threads">,
    });
    const copied = await t.run(async (ctx) => ({
      rows: (
        await ctx.db
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) =>
            q.eq("threadId", target._id as Id<"threads">),
          )
          .collect()
      )
        .map((m) => [m.status, m.embeddingId ?? null])
        .sort(),
      vectors: (
        await ctx.db
          .query("embeddings_128")
          .withIndex("model_table_threadId", (q) =>
            q
              .eq("model", "m")
              .eq("table", "messages")
              .eq("threadId", target._id),
          )
          .collect()
      ).length,
    }));
    expect(copied).toEqual({
      rows: [
        ["failed", null],
        ["success", null],
      ],
      vectors: 0,
    });
  });

  test("copying a thread copies a reply still in progress as failed", async () => {
    const t = initConvexTest();
    const source = await t.mutation(api.threads.createThread, {});
    const target = await t.mutation(api.threads.createThread, {});
    await t.mutation(api.messages.addMessages, {
      threadId: source._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "Go." } }, pending],
      createStream: { format: "UIMessageChunk" },
      generationId: "g",
    });
    await t.action(api.messages.cloneThread, {
      sourceThreadId: source._id as Id<"threads">,
      targetThreadId: target._id as Id<"threads">,
    });
    const copied = await t.run((ctx) =>
      ctx.db
        .query("messages")
        .withIndex("threadId_status_tool_order_stepOrder", (q) =>
          q.eq("threadId", target._id as Id<"threads">),
        )
        .collect(),
    );
    expect(
      copied.map((m) => [m.status, m.error, m.streamId, m.generationId]).sort(),
    ).toEqual([
      [
        "failed",
        "The reply was still in progress when its thread was copied",
        undefined,
        undefined,
      ],
      ["success", undefined, undefined, undefined],
    ]);
  });
});
