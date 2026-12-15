import { omitUndefined } from "../shared.js";
/// <reference types="vite/client" />

import { convexTest } from "convex-test";
import { describe, expect, test, vi } from "vitest";
import { api, internal } from "./_generated/api.js";
import type { Id } from "./_generated/dataModel.js";
import schema from "./schema.js";
import { modules } from "./setup.test.js";

describe("threads", () => {
  test("createThread creates a thread with correct data", async () => {
    const t = convexTest(schema, modules);

    const thread = await t.mutation(api.threads.createThread, {
      userId: "testUser",
      title: "Test Thread",
      summary: "A test thread",
    });

    expect(thread.userId).toBe("testUser");
    expect(thread.title).toBe("Test Thread");
    expect(thread.summary).toBe("A test thread");
    expect(thread.status).toBe("active");
    expect(thread._id).toBeTruthy();
    expect(thread._creationTime).toBeTruthy();
  });

  test("getThread returns thread data", async () => {
    const t = convexTest(schema, modules);

    const created = await t.mutation(api.threads.createThread, {
      userId: "getUser",
      title: "Get Thread",
    });

    const fetched = await t.query(api.threads.getThread, {
      threadId: created._id as Id<"threads">,
    });

    expect(fetched).not.toBeNull();
    expect(fetched!._id).toBe(created._id);
    expect(fetched!.userId).toBe("getUser");
    expect(fetched!.title).toBe("Get Thread");
  });

  test("getThread returns null for non-existent thread", async () => {
    const t = convexTest(schema, modules);

    // Create a thread, then delete it to get a valid but non-existent ID
    const thread = await t.mutation(api.threads.createThread, {
      userId: "tempUser",
      title: "Temp Thread",
    });

    // Delete the thread so it no longer exists
    await t.action(api.threads.deleteAllForThreadIdSync, {
      threadId: thread._id as Id<"threads">,
    });

    // Now test with the deleted thread's ID
    const result = await t.query(api.threads.getThread, {
      threadId: thread._id as Id<"threads">,
    });

    expect(result).toBeNull();
  });

  test("listThreadsByUserId returns threads for user", async () => {
    const t = convexTest(schema, modules);

    // Create threads for different users
    const thread1 = await t.mutation(api.threads.createThread, {
      userId: "listUser",
      title: "Thread 1",
    });
    const thread2 = await t.mutation(api.threads.createThread, {
      userId: "listUser",
      title: "Thread 2",
    });
    const thread3 = await t.mutation(api.threads.createThread, {
      userId: "otherUser",
      title: "Other Thread",
    });

    const result = await t.query(api.threads.listThreadsByUserId, {
      userId: "listUser",
    });

    expect(result.page).toHaveLength(2);
    expect(result.page.map((t) => t._id)).toContain(thread1._id);
    expect(result.page.map((t) => t._id)).toContain(thread2._id);
    expect(result.page.map((t) => t._id)).not.toContain(thread3._id);
  });

  test("listThreadsByUserId pagination works", async () => {
    const t = convexTest(schema, modules);

    // Create multiple threads
    const threads = [];
    for (let i = 0; i < 5; i++) {
      const thread = await t.mutation(api.threads.createThread, {
        userId: "paginationUser",
        title: `Thread ${i}`,
      });
      threads.push(thread);
    }

    const firstPage = await t.query(api.threads.listThreadsByUserId, {
      userId: "paginationUser",
      paginationOpts: { cursor: null, numItems: 2 },
    });

    expect(firstPage.page).toHaveLength(2);
    expect(firstPage.isDone).toBe(false);

    const secondPage = await t.query(api.threads.listThreadsByUserId, {
      userId: "paginationUser",
      paginationOpts: { cursor: firstPage.continueCursor, numItems: 2 },
    });

    expect(secondPage.page).toHaveLength(2);
    // Should not have duplicate threads
    const firstPageIds = firstPage.page.map((t) => t._id);
    const secondPageIds = secondPage.page.map((t) => t._id);
    expect(firstPageIds.every((id) => !secondPageIds.includes(id))).toBe(true);
  });

  test("listThreadsByUserId ordering works", async () => {
    const t = convexTest(schema, modules);

    // Create threads with slight delays to ensure different creation times
    const thread1 = await t.mutation(api.threads.createThread, {
      userId: "orderUser",
      title: "First Thread",
    });

    // Small delay to ensure different creation times
    await new Promise((resolve) => setTimeout(resolve, 1));

    const thread2 = await t.mutation(api.threads.createThread, {
      userId: "orderUser",
      title: "Second Thread",
    });

    // Test descending order (default)
    const descResult = await t.query(api.threads.listThreadsByUserId, {
      userId: "orderUser",
      order: "desc",
    });

    expect(descResult.page[0]._id).toBe(thread2._id);
    expect(descResult.page[1]._id).toBe(thread1._id);

    // Test ascending order
    const ascResult = await t.query(api.threads.listThreadsByUserId, {
      userId: "orderUser",
      order: "asc",
    });

    expect(ascResult.page[0]._id).toBe(thread1._id);
    expect(ascResult.page[1]._id).toBe(thread2._id);
  });

  test("updateThread updates thread fields", async () => {
    const t = convexTest(schema, modules);

    const thread = await t.mutation(api.threads.createThread, {
      userId: "updateUser",
      title: "Original Title",
      summary: "Original Summary",
    });

    const updated = await t.mutation(api.threads.updateThread, {
      threadId: thread._id as Id<"threads">,
      patch: {
        title: "Updated Title",
        summary: "Updated Summary",
        status: "archived",
      },
    });

    expect(updated.title).toBe("Updated Title");
    expect(updated.summary).toBe("Updated Summary");
    expect(updated.status).toBe("archived");
    expect(updated._id).toBe(thread._id);
  });

  test("updateThread with partial patch works", async () => {
    const t = convexTest(schema, modules);

    const thread = await t.mutation(api.threads.createThread, {
      userId: "partialUser",
      title: "Original Title",
      summary: "Original Summary",
    });

    const updated = await t.mutation(api.threads.updateThread, {
      threadId: thread._id as Id<"threads">,
      patch: {
        title: "New Title Only",
      },
    });

    expect(updated.title).toBe("New Title Only");
    expect(updated.summary).toBe("Original Summary"); // Unchanged
    expect(updated.status).toBe("active"); // Unchanged
  });

  test("updateThread throws error for non-existent thread", async () => {
    const t = convexTest(schema, modules);

    // Create a thread, then delete it to get a valid but non-existent ID
    const thread = await t.mutation(api.threads.createThread, {
      userId: "tempUser",
      title: "Temp Thread",
    });

    // Delete the thread so it no longer exists
    await t.action(api.threads.deleteAllForThreadIdSync, {
      threadId: thread._id as Id<"threads">,
    });

    // Now test updating the deleted thread
    await expect(
      t.mutation(api.threads.updateThread, {
        threadId: thread._id as Id<"threads">,
        patch: { title: "New Title" },
      }),
    ).rejects.toThrow();
  });

  test("deleteAllForThreadIdSync deletes thread and all related data", async () => {
    const t = convexTest(schema, modules);

    // Create a thread with messages
    const thread = await t.mutation(api.threads.createThread, {
      userId: "deleteUser",
      title: "Thread to Delete",
    });

    // Add messages to the thread
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: [
        { message: { role: "user" as const, content: "Hello" } },
        { message: { role: "assistant" as const, content: "Hi there" } },
        { message: { role: "user" as const, content: "How are you?" } },
      ],
    });

    // Verify data exists before deletion
    const beforeMessages = await t.query(api.messages.listMessagesByThreadId, {
      threadId: thread._id as Id<"threads">,
      order: "desc",
      paginationOpts: { cursor: null, numItems: 10 },
    });
    expect(beforeMessages.page).toHaveLength(3);

    const beforeThread = await t.query(api.threads.getThread, {
      threadId: thread._id as Id<"threads">,
    });
    expect(beforeThread).not.toBeNull();

    // Delete the thread synchronously
    await t.action(api.threads.deleteAllForThreadIdSync, {
      threadId: thread._id as Id<"threads">,
    });

    // Verify thread is deleted
    const afterThread = await t.query(api.threads.getThread, {
      threadId: thread._id as Id<"threads">,
    });
    expect(afterThread).toBeNull();

    // Verify messages are deleted (this will return empty page since thread is gone)
    const afterMessages = await t.query(api.messages.listMessagesByThreadId, {
      threadId: thread._id as Id<"threads">,
      order: "desc",
      paginationOpts: { cursor: null, numItems: 10 },
    });
    expect(afterMessages.page).toHaveLength(0);
  });

  test("deleteAllForThreadIdAsync deletes thread asynchronously", async () => {
    // Enable fake timers for scheduled function testing
    vi.useFakeTimers();

    const t = convexTest(schema, modules);

    // Create a thread with messages
    const thread = await t.mutation(api.threads.createThread, {
      userId: "asyncDeleteUser",
      title: "Async Thread to Delete",
    });

    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages: Array.from({ length: 100 }, (_, i) => ({
        message: { role: "user" as const, content: `Message ${i}` },
      })),
    });

    // Start async deletion
    const result = await t.mutation(api.threads.deleteAllForThreadIdAsync, {
      threadId: thread._id as Id<"threads">,
    });

    // If there's more work to do, advance timers and wait for scheduled functions
    if (!result.isDone) {
      // Run all pending timers to trigger scheduled functions
      vi.runAllTimers();

      // Wait for all scheduled functions to complete
      await t.finishInProgressScheduledFunctions();
    }

    // Verify thread is deleted
    const afterThread = await t.query(api.threads.getThread, {
      threadId: thread._id as Id<"threads">,
    });
    expect(afterThread).toBeNull();

    // Verify streams are deleted
    const afterStreams = await t.query(api.streams.list, {
      threadId: thread._id as Id<"threads">,
    });
    expect(afterStreams).toHaveLength(0);

    // Reset to normal timers
    vi.useRealTimers();
  });

  test("deletePageForThreadId handles pagination correctly", async () => {
    const t = convexTest(schema, modules);

    // Create a thread with many messages to test pagination
    const thread = await t.mutation(api.threads.createThread, {
      userId: "paginationDeleteUser",
      title: "Pagination Delete Thread",
    });

    // Add many messages to force pagination
    const messages = [];
    for (let i = 0; i < 150; i++) {
      messages.push({
        message: { role: "user" as const, content: `Message ${i}` },
      });
    }
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages,
    });

    // Delete first page
    const result1 = await t.mutation(internal.threads._deletePageForThreadId, {
      threadId: thread._id as Id<"threads">,
    });

    expect(result1.isDone).toBe(false);

    // Continue deleting pages until done
    let currentResult = result1;
    let iterations = 0;
    while (!currentResult.isDone && iterations < 10) {
      currentResult = await t.mutation(
        internal.threads._deletePageForThreadId,
        omitUndefined({
          threadId: thread._id as Id<"threads">,
          cursor: currentResult.cursor,
        }),
      );
      iterations++;
    }

    // Thread should be deleted when done
    expect(currentResult.isDone).toBe(true);
    const afterThread = await t.query(api.threads.getThread, {
      threadId: thread._id as Id<"threads">,
    });
    expect(afterThread).toBeNull();
  });

  test("deletePageForThreadId with custom limit works", async () => {
    const t = convexTest(schema, modules);

    // Create a thread with messages
    const thread = await t.mutation(api.threads.createThread, {
      userId: "limitUser",
      title: "Limit Test Thread",
    });

    // Add messages
    const messages = [];
    for (let i = 0; i < 50; i++) {
      messages.push({
        message: { role: "user" as const, content: `Message ${i}` },
      });
    }
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages,
    });

    // Delete with custom limit
    const result = await t.mutation(internal.threads._deletePageForThreadId, {
      threadId: thread._id as Id<"threads">,
      limit: 25,
    });

    // Should still have messages left with this limit
    expect(result.isDone).toBe(false);
  });

  test("deleting a thread drops its turns' records within each transaction's limit", async () => {
    vi.useFakeTimers();
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }],
    });
    await t.run(async (ctx) => {
      const turnId = await ctx.db.insert("turns", {
        threadId,
        order: 0,
        promptMessageId: messages[0]._id as Id<"messages">,
        action: "generate",
        retries: 0,
        status: "ended",
        outcome: { kind: "answered", reason: "Answered" },
        attempt: 1,
        job: {},
        generations: 0,
        nextStep: 0,
        firstStep: 0,
      });
      for (let i = 0; i < 30; i++) {
        await ctx.db.insert("records", {
          key: `${turnId}:0:${i}`,
          turnId,
          step: 0,
          output: i,
          contentParts: 0,
        });
      }
    });
    const left = () =>
      t.run(async (ctx) => ({
        records: (await ctx.db.query("records").collect()).length,
        turns: (await ctx.db.query("turns").collect()).length,
      }));
    await t.mutation(api.threads.deleteAllForThreadIdAsync, {
      threadId,
      limit: 10,
    });
    const first = await left();
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    expect({ first, last: await left() }).toEqual({
      first: { records: 22, turns: 1 },
      last: { records: 0, turns: 0 },
    });
    vi.useRealTimers();
  });

  test("deleting a thread deletes the file a record keeps its output in", async () => {
    vi.useFakeTimers();
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }],
    });
    await t.run(async (ctx) => {
      const turnId = await ctx.db.insert("turns", {
        threadId,
        order: 0,
        promptMessageId: messages[0]._id as Id<"messages">,
        action: "generate",
        retries: 0,
        status: "ended",
        outcome: { kind: "answered", reason: "Answered" },
        attempt: 1,
        job: {},
        generations: 0,
        nextStep: 0,
        firstStep: 0,
      });
      // A record whose output is over MAX_RECORD_INLINE_BYTES.
      await ctx.db.insert("records", {
        key: `${turnId}:0:c0`,
        turnId,
        step: 0,
        output: null,
        storedOutput: {
          storageId: await ctx.storage.store(new Blob(["stored"])),
          encoding: "text",
        },
        contentParts: 0,
      });
    });
    const left = () =>
      t.run(async (ctx) => ({
        records: (await ctx.db.query("records").collect()).length,
        files: (await ctx.db.system.query("_storage").collect()).length,
      }));
    const before = await left();
    await t.mutation(api.threads.deleteAllForThreadIdAsync, { threadId });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    expect({ before, after: await left() }).toEqual({
      before: { records: 1, files: 1 },
      after: { records: 0, files: 0 },
    });
    vi.useRealTimers();
  });

  test("deleting a thread a row at a time still makes progress through its turns' records", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }],
    });
    const messageId = messages[0]._id as Id<"messages">;
    await t.run(async (ctx) => {
      const turnId = await ctx.db.insert("turns", {
        threadId,
        order: 0,
        promptMessageId: messageId,
        action: "generate",
        retries: 0,
        status: "ended",
        outcome: { kind: "answered", reason: "Answered" },
        attempt: 1,
        job: {},
        generations: 0,
        nextStep: 0,
        firstStep: 0,
      });
      for (const n of [0, 1]) {
        await ctx.db.insert("records", {
          key: `${turnId}:0:call-${n}:0`,
          turnId,
          step: 0,
          output: n,
          contentParts: 0,
        });
      }
      await ctx.db.insert("approvalClaims", {
        threadId,
        approvalId: "a0",
        messageId,
        generationId: "g",
      });
    });
    let next: { threadId: Id<"threads">; limit?: number } = {
      threadId,
      limit: 1,
    };
    let calls = 0;
    for (; calls < 20; calls++) {
      const step = await t.mutation(internal.threads._deleteThreadStep, next);
      if (step.isDone) break;
      next = step.next;
    }
    expect({
      finished: calls < 20,
      left: await t.run(async (ctx) => ({
        thread: await ctx.db.get("threads", threadId),
        turns: (await ctx.db.query("turns").collect()).length,
        records: (await ctx.db.query("records").collect()).length,
        claims: (await ctx.db.query("approvalClaims").collect()).length,
      })),
    }).toEqual({
      finished: true,
      left: { thread: null, turns: 0, records: 0, claims: 0 },
    });
  });

  test("deleting a thread whose turn's records are more than a transaction can read drops them all", async () => {
    vi.useFakeTimers();
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }],
    });
    const turnId = await t.run((ctx) =>
      ctx.db.insert("turns", {
        threadId,
        order: 0,
        promptMessageId: messages[0]._id as Id<"messages">,
        action: "generate",
        retries: 0,
        status: "ended",
        outcome: { kind: "answered", reason: "Answered" },
        attempt: 1,
        job: {},
        generations: 0,
        nextStep: 0,
        firstStep: 0,
      }),
    );
    const output = "x".repeat(800_000);
    for (let batch = 0; batch < 5; batch++) {
      await t.run(async (ctx) => {
        for (let i = 0; i < 5; i++) {
          const n = batch * 5 + i;
          await ctx.db.insert("records", {
            key: `${turnId}:0:call-${n}:0`,
            turnId,
            step: 0,
            output,
            contentParts: 0,
          });
        }
      });
    }

    await t.mutation(api.threads.deleteAllForThreadIdAsync, { threadId });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    vi.useRealTimers();

    expect(
      await t.run(async (ctx) => ({
        thread: await ctx.db.get("threads", threadId),
        turns: (await ctx.db.query("turns").collect()).length,
        records: (await ctx.db.query("records").take(1)).length,
      })),
    ).toEqual({ thread: null, turns: 0, records: 0 });
  });

  test("deleting a thread whose live streams are more than a transaction can read ends and drops them all", async () => {
    vi.useFakeTimers();
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const providerOptions = { p: { blob: "x".repeat(900_000) } };
    for (let batch = 0; batch < 5; batch++) {
      await t.run(async (ctx) => {
        for (let i = 0; i < 4; i++) {
          const streamId = await ctx.db.insert("streamingMessages", {
            threadId,
            order: batch * 4 + i,
            stepOrder: 0,
            providerOptions,
            state: { kind: "streaming", lastHeartbeat: Date.now() },
          });
          await ctx.db.insert("streamDeltas", {
            streamId,
            start: 0,
            end: 1,
            parts: [{ type: "text-delta", id: "t", delta: "x" }],
          });
        }
      });
    }

    await t.mutation(api.threads.deleteAllForThreadIdAsync, { threadId });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    vi.useRealTimers();

    expect(
      await t.run(async (ctx) => ({
        thread: await ctx.db.get("threads", threadId),
        streams: (await ctx.db.query("streamingMessages").take(1)).length,
        deltas: (await ctx.db.query("streamDeltas").take(1)).length,
      })),
    ).toEqual({ thread: null, streams: 0, deltas: 0 });
  });

  test("deleteAllForThreadIdAsync with multiple scheduled iterations", async () => {
    // Enable fake timers for scheduled function testing
    vi.useFakeTimers();

    const t = convexTest(schema, modules);

    // Create a thread with many messages to force multiple scheduling iterations
    const thread = await t.mutation(api.threads.createThread, {
      userId: "multiIterDeleteUser",
      title: "Multi Iter Delete Thread",
    });

    // Add many messages to force pagination and multiple scheduled iterations
    const messages = [];
    for (let i = 0; i < 300; i++) {
      messages.push({
        message: { role: "user" as const, content: `Message ${i}` },
      });
    }
    await t.mutation(api.messages.addMessages, {
      threadId: thread._id as Id<"threads">,
      messages,
    });

    // Start async deletion
    const result = await t.mutation(api.threads.deleteAllForThreadIdAsync, {
      threadId: thread._id as Id<"threads">,
    });

    // Should not be done immediately with this many messages
    expect(result.isDone).toBe(false);

    // Use finishAllScheduledFunctions to handle recursive scheduling
    await t.finishAllScheduledFunctions(vi.runAllTimers);

    // Verify thread is deleted
    const afterThread = await t.query(api.threads.getThread, {
      threadId: thread._id as Id<"threads">,
    });
    expect(afterThread).toBeNull();

    // Reset to normal timers
    vi.useRealTimers();
  });

  test("deleteAllForThreadIdAsync continues within a transaction while it fits", async () => {
    vi.useFakeTimers();
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {
      userId: "batchedDeleteUser",
    });
    const threadId = thread._id as Id<"threads">;
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: Array.from({ length: 300 }, (_, i) => ({
        message: { role: "user" as const, content: `Message ${i}` },
      })),
    });
    await t.run(async (ctx) => {
      const streamId = await ctx.db.insert("streamingMessages", {
        threadId,
        order: 0,
        stepOrder: 0,
        format: "UIMessageChunk",
        state: { kind: "finished", endedAt: Date.now() },
      });
      for (let i = 0; i < 2000; i++) {
        await ctx.db.insert("streamDeltas", {
          streamId,
          start: i,
          end: i + 1,
          parts: [{ type: "text-delta", id: "t", delta: "x" }],
        });
      }
    });

    await t.mutation(api.threads.deleteAllForThreadIdAsync, { threadId });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    vi.useRealTimers();

    expect(await t.query(api.threads.getThread, { threadId })).toBeNull();
    expect(
      await t.run(async (ctx) => ({
        messages: (await ctx.db.query("messages").collect()).length,
        streams: (await ctx.db.query("streamingMessages").collect()).length,
        deltas: (await ctx.db.query("streamDeltas").collect()).length,
        scheduled: (
          await ctx.db.system.query("_scheduled_functions").collect()
        ).filter((fn) => fn.name.includes("delete")).length,
      })),
    ).toEqual({ messages: 0, streams: 0, deltas: 0, scheduled: 1 });
  });

  test("deleteAllForThreadIdAsync preserves its limit across continuations", async () => {
    vi.useFakeTimers();

    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "boundedDeleteUser",
      title: "Bounded Delete Thread",
    });
    const threadId = thread._id as Id<"threads">;
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: Array.from({ length: 4 }, (_, i) => ({
        message: { role: "user" as const, content: `Message ${i}` },
      })),
    });

    await t.mutation(api.threads.deleteAllForThreadIdAsync, {
      threadId,
      limit: 1,
    });

    vi.runOnlyPendingTimers();
    await t.finishInProgressScheduledFunctions();
    const afterOneContinuation = await t.query(
      api.messages.listMessagesByThreadId,
      {
        threadId,
        order: "asc",
        paginationOpts: { cursor: null, numItems: 10 },
      },
    );

    await t.finishAllScheduledFunctions(vi.runAllTimers);
    vi.useRealTimers();

    expect(afterOneContinuation.page).toHaveLength(2);
    expect(await t.query(api.threads.getThread, { threadId })).toBeNull();
  });

  test("deleteAllForThreadIdSync's steps take a stream's deltas a thousand at a time, past the message page size", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Hi" } }],
    });
    await t.run(async (ctx) => {
      const streamId = await ctx.db.insert("streamingMessages", {
        threadId,
        order: 0,
        stepOrder: 0,
        format: "UIMessageChunk",
        state: { kind: "finished", endedAt: Date.now() },
      });
      for (let i = 0; i < 1000; i++) {
        await ctx.db.insert("streamDeltas", {
          streamId,
          start: i,
          end: i + 1,
          parts: [{ type: "text-delta", id: "t", delta: "x" }],
        });
      }
    });

    let next = { threadId } as Parameters<
      typeof t.mutation<typeof internal.threads._deleteThreadStep>
    >[1];
    let steps = 0;
    for (let isDone = false; !isDone; steps++) {
      ({ isDone, next } = await t.mutation(
        internal.threads._deleteThreadStep,
        next,
      ));
    }

    expect(steps).toBe(3);
    expect(await t.query(api.threads.getThread, { threadId })).toBeNull();
  });

  test("deleteAllForThreadIdAsync deletes a message saved behind its cursor", async () => {
    vi.useFakeTimers();

    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: Array.from({ length: 4 }, (_, i) => ({
        message: { role: "user" as const, content: `Message ${i}` },
      })),
    });

    await t.mutation(api.threads.deleteAllForThreadIdAsync, {
      threadId,
      limit: 2,
    });
    // The index sorts "pending" before "success", behind the cursor.
    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    vi.useRealTimers();

    expect(await t.query(api.threads.getThread, { threadId })).toBeNull();
    expect(await t.run((ctx) => ctx.db.query("messages").collect())).toEqual(
      [],
    );
  });

  test("a deleted thread refuses new messages", async () => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, { userId: "u" });
    const threadId = thread._id as Id<"threads">;
    const source = await t.mutation(api.threads.createThread, { userId: "u" });
    await t.mutation(api.messages.addMessages, {
      threadId: source._id as Id<"threads">,
      messages: [{ message: { role: "user", content: "to clone" } }],
    });
    await t.action(api.threads.deleteAllForThreadIdSync, { threadId });

    await expect(
      t.mutation(api.messages.addMessages, {
        threadId,
        userId: "u",
        messages: [{ message: { role: "user", content: "late" } }],
      }),
    ).rejects.toThrow("not found");
    await expect(
      t.action(api.messages.cloneThread, {
        sourceThreadId: source._id as Id<"threads">,
        targetThreadId: threadId,
      }),
    ).rejects.toThrow("not found");
    expect(
      await t.run((ctx) =>
        ctx.db
          .query("messages")
          .withIndex("threadId_status_tool_order_stepOrder", (q) =>
            q.eq("threadId", threadId),
          )
          .collect(),
      ),
    ).toEqual([]);
  });

  test("deleteAllForThreadIdSync handles thread with no messages", async () => {
    const t = convexTest(schema, modules);

    // Create a thread with no messages
    const thread = await t.mutation(api.threads.createThread, {
      userId: "emptyUser",
      title: "Empty Thread",
    });

    // Delete should work without errors
    await expect(
      t.action(api.threads.deleteAllForThreadIdSync, {
        threadId: thread._id as Id<"threads">,
      }),
    ).resolves.not.toThrow();

    // Thread should be deleted
    const afterThread = await t.query(api.threads.getThread, {
      threadId: thread._id as Id<"threads">,
    });
    expect(afterThread).toBeNull();
  });

  test("deleteAllForThreadIdSync handles non-existent thread", async () => {
    const t = convexTest(schema, modules);

    // Create a thread, then delete it to get a valid but non-existent ID
    const thread = await t.mutation(api.threads.createThread, {
      userId: "tempUser",
      title: "Temp Thread",
    });

    // Delete the thread so it no longer exists
    await t.action(api.threads.deleteAllForThreadIdSync, {
      threadId: thread._id as Id<"threads">,
    });

    // Try to delete the already-deleted thread - should not throw
    await expect(
      t.action(api.threads.deleteAllForThreadIdSync, {
        threadId: thread._id as Id<"threads">,
      }),
    ).resolves.not.toThrow();
  });

  test("thread creation sets status to active by default", async () => {
    const t = convexTest(schema, modules);

    const thread = await t.mutation(api.threads.createThread, {
      userId: "statusUser",
      title: "Status Test Thread",
    });

    expect(thread.status).toBe("active");
  });

  test("multiple threads for same user work correctly", async () => {
    const t = convexTest(schema, modules);

    const threads = [];
    for (let i = 0; i < 3; i++) {
      const thread = await t.mutation(api.threads.createThread, {
        userId: "multiThreadUser",
        title: `Thread ${i + 1}`,
      });
      threads.push(thread);
    }

    const result = await t.query(api.threads.listThreadsByUserId, {
      userId: "multiThreadUser",
    });

    expect(result.page).toHaveLength(3);
    expect(result.page.map((t) => t.title)).toContain("Thread 1");
    expect(result.page.map((t) => t.title)).toContain("Thread 2");
    expect(result.page.map((t) => t.title)).toContain("Thread 3");
  });

  test("threads with different users are isolated", async () => {
    const t = convexTest(schema, modules);

    const thread1 = await t.mutation(api.threads.createThread, {
      userId: "user1",
      title: "User 1 Thread",
    });

    const thread2 = await t.mutation(api.threads.createThread, {
      userId: "user2",
      title: "User 2 Thread",
    });

    const user1Threads = await t.query(api.threads.listThreadsByUserId, {
      userId: "user1",
    });

    const user2Threads = await t.query(api.threads.listThreadsByUserId, {
      userId: "user2",
    });

    expect(user1Threads.page).toHaveLength(1);
    expect(user1Threads.page[0]._id).toBe(thread1._id);

    expect(user2Threads.page).toHaveLength(1);
    expect(user2Threads.page[0]._id).toBe(thread2._id);
  });

  test.each([
    {
      name: "deleteAllForThreadIdSync",
      remove: (t: ReturnType<typeof convexTest>, threadId: Id<"threads">) =>
        t.action(api.threads.deleteAllForThreadIdSync, { threadId }),
    },
    {
      name: "deleteAllForUserId",
      remove: (t: ReturnType<typeof convexTest>) =>
        t.action(api.users.deleteAllForUserId, { userId: "u" }),
    },
  ])("$name deletes the thread's counter and keys", async ({ remove }) => {
    const t = convexTest(schema, modules);
    const thread = await t.mutation(api.threads.createThread, {
      userId: "u",
    });
    const threadId = thread._id as Id<"threads">;
    await t.mutation(api.messages.addMessages, {
      threadId,
      idempotencyKey: "evt1",
      messages: [{ message: { role: "user", content: "hi" } }],
    });
    const before = await t.run((ctx) => ctx.db.query("threadOrders").collect());
    expect(before.map((row) => row.threadId)).toEqual([threadId]);
    const keysBefore = await t.run((ctx) =>
      ctx.db.query("savedKeys").collect(),
    );
    expect(keysBefore.map((row) => [row.threadId, row.key])).toEqual([
      [threadId, "evt1"],
    ]);
    await remove(t, threadId);
    const counters = await t.run((ctx) =>
      ctx.db.query("threadOrders").collect(),
    );
    expect(counters).toEqual([]);
    const keys = await t.run((ctx) => ctx.db.query("savedKeys").collect());
    expect(keys).toEqual([]);
  });
});
