import { omitUndefined } from "../shared.js";
/// <reference types="vite/client" />

import { convexTest } from "convex-test";
import { afterEach, describe, expect, test, vi } from "vitest";
import { createFunctionHandle, type FunctionArgs } from "convex/server";
import { getConvexSize } from "convex/values";
import { defineSchema, defineTable } from "convex/server";
import { omit } from "convex-helpers";
import { convexValueSize } from "../streaming/valueSize.js";
import { api, internal } from "./_generated/api.js";
import type { Id } from "./_generated/dataModel.js";
import schema from "./schema.js";
import { initConvexTest, modules } from "./setup.test.js";

afterEach(() => vi.useRealTimers());

async function seedStream(t: ReturnType<typeof initConvexTest>) {
  const thread = await t.mutation(api.threads.createThread, {
    userId: "stream-files",
  });
  const threadId = thread._id as Id<"threads">;
  const streamId = await t.mutation(api.streams.create, {
    threadId,
    order: 0,
    stepOrder: 0,
    format: "UIMessageChunk",
  });
  const { fileId } = await t.mutation(api.files.addFile, {
    storageId: "stream-storage",
    hash: "stream-hash",
    filename: "stream.txt",
  });
  return { threadId, streamId, fileId };
}

async function insertDeltas(
  t: ReturnType<typeof initConvexTest>,
  streamId: Id<"streamingMessages">,
  start: number,
  count: number,
  size: number,
) {
  await t.run(async (ctx) => {
    for (let i = start; i < start + count; i++) {
      await ctx.db.insert("streamDeltas", {
        streamId,
        start: i,
        end: i + 1,
        parts: [{ type: "text-delta", id: "t", delta: "x".repeat(size) }],
      });
    }
  });
}

async function countDeltas(
  t: ReturnType<typeof initConvexTest>,
  streamId: Id<"streamingMessages">,
) {
  return t.run(
    async (ctx) =>
      (
        await ctx.db
          .query("streamDeltas")
          .withIndex("streamId_start_end", (q) => q.eq("streamId", streamId))
          .collect()
      ).length,
  );
}

async function scheduledRuns(t: ReturnType<typeof initConvexTest>) {
  return t.run(
    async (ctx) =>
      (await ctx.db.system.query("_scheduled_functions").collect()).filter(
        (fn) => fn.name.includes("delete"),
      ).length,
  );
}

describe("streams", () => {
  test("listDeltas returns nothing from another thread's stream", async () => {
    const t = initConvexTest();
    const { streamId } = await seedStream(t);
    const otherThread = await t.mutation(api.threads.createThread, {});
    await t.mutation(api.streams.addDelta, {
      streamId,
      start: 0,
      end: 1,
      parts: ["private delta"],
    });

    await expect(
      t.query(api.streams.listDeltas, {
        threadId: otherThread._id as Id<"threads">,
        cursors: [{ streamId, cursor: 0 }],
      }),
    ).resolves.toEqual([]);
  });

  test("listDeltas never reads another thread's stream's deltas", async () => {
    const t = convexTest({
      schema,
      modules,
      transactionLimits: { bytesRead: 256 * 1024 },
    });
    const { streamId } = await seedStream(t);
    const otherThread = await t.mutation(api.threads.createThread, {});
    // Its deltas alone are past the read limit.
    await insertDeltas(t, streamId, 0, 10, 40_000);

    await expect(
      t.query(api.streams.listDeltas, {
        threadId: otherThread._id as Id<"threads">,
        cursors: [{ streamId, cursor: 0 }],
      }),
    ).resolves.toEqual([]);
  });

  test("listDeltas skips deleted streams even if deltas remain", async () => {
    const t = initConvexTest();
    const { threadId, streamId } = await seedStream(t);
    await t.mutation(api.streams.addDelta, {
      streamId,
      start: 0,
      end: 1,
      parts: ["orphaned delta"],
    });
    await t.run((ctx) => ctx.db.delete("streamingMessages", streamId));

    await expect(
      t.query(api.streams.listDeltas, {
        threadId,
        cursors: [{ streamId, cursor: 0 }],
      }),
    ).resolves.toEqual([]);
  });

  test("finish and abort refuse a finalDelta for another stream (issue #541)", async () => {
    const t = initConvexTest();
    const { streamId } = await seedStream(t);
    const { streamId: other } = await seedStream(t);
    const finalDelta = { streamId: other, start: 0, end: 1, parts: ["x"] };

    await expect(
      t.mutation(api.streams.finish, { streamId, finalDelta }),
    ).rejects.toThrow(`Final delta is for stream ${other}`);
    await expect(
      t.mutation(api.streams.abort, { streamId, reason: "r", finalDelta }),
    ).rejects.toThrow(`Final delta is for stream ${other}`);

    expect(await countDeltas(t, other)).toBe(0);
    const stream = await t.run((ctx) =>
      ctx.db.get("streamingMessages", streamId),
    );
    expect(stream?.state.kind).toBe("streaming");
  });

  test("a finish or abort after the stream ended writes no finalDelta (issue #541)", async () => {
    const t = initConvexTest();
    const { streamId } = await seedStream(t);
    const finalDelta = { streamId, start: 0, end: 1, parts: ["late"] };
    await t.mutation(api.streams.finish, { streamId });

    await t.mutation(api.streams.finish, { streamId, finalDelta });
    await expect(
      t.mutation(api.streams.abort, { streamId, reason: "r", finalDelta }),
    ).resolves.toBe(false);

    expect(await countDeltas(t, streamId)).toBe(0);
  });

  test("stream file ownership flows from addDelta to the final message", async () => {
    const t = initConvexTest();
    const { threadId, streamId, fileId } = await seedStream(t);
    const url = "https://files.example/stream";

    await t.mutation(api.streams.addDelta, {
      streamId,
      start: 0,
      end: 1,
      parts: [{ type: "start" }],
      fileRefs: [{ url, fileId }],
    });
    await expect(t.query(api.files.get, { fileId })).resolves.toMatchObject({
      refcount: 1,
    });

    // Repeating the same URL/file pair keeps a single reference.
    await t.mutation(api.streams.addDelta, {
      streamId,
      start: 1,
      end: 2,
      parts: [{ type: "text-delta", id: "text-1", delta: "hi" }],
      fileRefs: [{ url, fileId }],
    });
    await expect(t.query(api.files.get, { fileId })).resolves.toMatchObject({
      refcount: 1,
    });

    // A durable file can be referenced by more than one persisted URL.
    await t.mutation(api.streams.addDelta, {
      streamId,
      start: 2,
      end: 3,
      parts: [{ type: "text-delta", id: "text-1", delta: "there" }],
      fileRefs: [{ url: `${url}-alternate`, fileId }],
    });
    await expect(t.query(api.files.get, { fileId })).resolves.toMatchObject({
      refcount: 1,
    });

    const { fileId: otherFileId } = await t.mutation(api.files.addFile, {
      storageId: "other-storage",
      hash: "other-hash",
      filename: "other.txt",
    });
    await expect(
      t.mutation(api.streams.addDelta, {
        streamId,
        start: 3,
        end: 4,
        parts: [{ type: "finish" }],
        fileRefs: [{ url, fileId: otherFileId }],
      }),
    ).rejects.toThrow("Stream file URL maps to multiple files");
    await expect(
      t.query(api.files.get, { fileId: otherFileId }),
    ).resolves.toMatchObject({ refcount: 0 });
    expect(
      (await t.run((ctx) => ctx.db.get("streamingMessages", streamId)))
        ?.fileRefs,
    ).toEqual([
      { url, fileId },
      { url: `${url}-alternate`, fileId },
    ]);

    await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        {
          message: { role: "assistant", content: "done" },
          fileIds: [fileId],
        },
      ],
      finishStreamId: streamId,
    });
    await expect(t.query(api.files.get, { fileId })).resolves.toMatchObject({
      refcount: 1,
    });
    const stream = await t.run((ctx) =>
      ctx.db.get("streamingMessages", streamId),
    );
    expect(stream?.state.kind).toBe("finished");
    expect(stream?.fileRefs).toBeUndefined();
  });

  test("bulk deletion preserves global stream order across status lanes", async () => {
    vi.useFakeTimers();

    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "stream-cleanup",
    });
    const threadId = thread._id as Id<"threads">;
    const earlyStreamId = await t.run(async (ctx) => {
      const streamId = await ctx.db.insert("streamingMessages", {
        threadId,
        order: 1,
        stepOrder: 0,
        format: "UIMessageChunk",
        state: { kind: "streaming", lastHeartbeat: Date.now() },
      });
      await ctx.db.insert("streamingMessages", {
        threadId,
        order: 9,
        stepOrder: 0,
        format: "UIMessageChunk",
        state: { kind: "aborted", reason: "retained regeneration" },
      });
      await ctx.db.insert("streamDeltas", {
        streamId,
        start: 0,
        end: 1,
        parts: [{ type: "text-start", id: "text" }],
      });
      return streamId;
    });

    await t.mutation(api.streams.deleteAllStreamsForThreadIdAsync, {
      threadId,
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);

    expect(
      await t.query(api.streams.list, {
        threadId,
        statuses: ["streaming", "finished", "aborted"],
      }),
    ).toEqual([]);
    expect(
      await t.query(api.streams.listDeltas, {
        threadId,
        cursors: [{ streamId: earlyStreamId, cursor: 0 }],
      }),
    ).toEqual([]);
  });

  test.each([
    ["a stream", 1],
    ["no streams", 0],
  ])(
    "deleting a thread's streams keeps the thread and its messages with %s",
    async (_, streamCount) => {
      vi.useFakeTimers();

      const t = initConvexTest();
      const thread = await t.mutation(api.threads.createThread, {
        userId: "stream-delete",
      });
      const threadId = thread._id as Id<"threads">;
      await t.mutation(api.messages.addMessages, {
        threadId,
        messages: [{ message: { role: "user", content: "keep me" } }],
      });
      // Inserted directly so no stream timeout is scheduled: the only
      // scheduled work is the bulk delete's own continuation.
      await t.run(async (ctx) => {
        for (let i = 0; i < streamCount; i++) {
          const streamId = await ctx.db.insert("streamingMessages", {
            threadId,
            order: i,
            stepOrder: 0,
            format: "UIMessageChunk",
            state: { kind: "streaming", lastHeartbeat: Date.now() },
          });
          await ctx.db.insert("streamDeltas", {
            streamId,
            start: 0,
            end: 1,
            parts: [{ type: "text-start", id: "text" }],
          });
        }
      });

      await t.mutation(api.streams.deleteAllStreamsForThreadIdAsync, {
        threadId,
      });
      await t.finishAllScheduledFunctions(vi.runAllTimers);

      expect(await t.query(api.threads.getThread, { threadId })).not.toBeNull();
      const messages = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
        paginationOpts: { cursor: null, numItems: 10 },
      });
      expect(messages.page).toHaveLength(1);
      expect(
        await t.run(async (ctx) => ({
          streams: (await ctx.db.query("streamingMessages").collect()).length,
          deltas: (await ctx.db.query("streamDeltas").collect()).length,
        })),
      ).toEqual({ streams: 0, deltas: 0 });
    },
  );

  const liveStreamDeletions: [
    string,
    (
      t: ReturnType<typeof initConvexTest>,
      threadId: Id<"threads">,
    ) => Promise<unknown>,
  ][] = [
    [
      "deleteAllForThreadIdAsync",
      (t, threadId) =>
        t.mutation(api.threads.deleteAllForThreadIdAsync, { threadId }),
    ],
    [
      "deleteAllForThreadIdSync",
      (t, threadId) =>
        t.action(api.threads.deleteAllForThreadIdSync, { threadId }),
    ],
    [
      "deleteAllForUserIdAsync",
      (t) => t.mutation(api.users.deleteAllForUserIdAsync, { userId: "live" }),
    ],
    [
      "deleteAllStreamsForThreadIdAsync",
      (t, threadId) =>
        t.mutation(api.streams.deleteAllStreamsForThreadIdAsync, { threadId }),
    ],
  ];

  test.each(liveStreamDeletions)(
    "%s aborts a live stream and leaves its deltas to the stream's cleanup",
    async (_, deleteAll) => {
      vi.useFakeTimers();

      const t = initConvexTest();
      const thread = await t.mutation(api.threads.createThread, {
        userId: "live",
      });
      const threadId = thread._id as Id<"threads">;
      const streamId = await t.mutation(api.streams.create, {
        threadId,
        order: 0,
        stepOrder: 0,
        format: "UIMessageChunk",
      });
      const delta = (start: number) => ({
        streamId,
        start,
        end: start + 1,
        parts: [{ type: "text-delta", id: "t", delta: "word " }],
      });
      expect(await t.mutation(api.streams.addDelta, delta(0))).toBe(true);

      await deleteAll(t, threadId);
      for (let i = 0; i < 5; i++) {
        vi.advanceTimersByTime(1000);
        await t.finishInProgressScheduledFunctions();
      }

      // Deleting a live stream's deltas conflicts with each of its writes.
      expect(
        await t.run((ctx) => ctx.db.get("streamingMessages", streamId)),
      ).toMatchObject({ state: { kind: "aborted", reason: "Thread deleted" } });
      expect(await countDeltas(t, streamId)).toBe(1);
      expect(await t.mutation(api.streams.addDelta, delta(1))).toBe(false);

      await t.finishAllScheduledFunctions(vi.runAllTimers);
      expect(
        await t.run(async (ctx) => ({
          streams: (await ctx.db.query("streamingMessages").collect()).length,
          deltas: (await ctx.db.query("streamDeltas").collect()).length,
        })),
      ).toEqual({ streams: 0, deltas: 0 });
    },
  );

  test("a deleted thread refuses a new stream", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {
      userId: "late",
    });
    const threadId = thread._id as Id<"threads">;
    await t.action(api.threads.deleteAllForThreadIdSync, { threadId });

    await expect(
      t.mutation(api.streams.create, {
        threadId,
        order: 0,
        stepOrder: 0,
        format: "UIMessageChunk",
      }),
    ).rejects.toThrow(`Thread ${threadId} not found`);
    expect(
      await t.run((ctx) => ctx.db.query("streamingMessages").collect()),
    ).toEqual([]);
  });

  test.each(liveStreamDeletions)(
    "%s aborts every live stream, past one query's 100",
    async (_, deleteAll) => {
      vi.useFakeTimers();

      const t = initConvexTest();
      const thread = await t.mutation(api.threads.createThread, {
        userId: "live",
      });
      const threadId = thread._id as Id<"threads">;
      await t.run(async (ctx) => {
        for (let i = 0; i < 101; i++) {
          await ctx.db.insert("streamingMessages", {
            threadId,
            order: i,
            stepOrder: 0,
            format: "UIMessageChunk",
            state: { kind: "streaming", lastHeartbeat: Date.now() },
          });
        }
      });

      await deleteAll(t, threadId);
      for (let i = 0; i < 5; i++) {
        vi.advanceTimersByTime(1000);
        await t.finishInProgressScheduledFunctions();
      }

      const states = await t.run(async (ctx) =>
        (await ctx.db.query("streamingMessages").collect()).map(
          (s) => s.state.kind,
        ),
      );
      expect(states.filter((kind) => kind === "streaming")).toEqual([]);
    },
  );

  test.each<
    [
      string,
      (
        t: ReturnType<typeof initConvexTest>,
        threadId: Id<"threads">,
      ) => () => Promise<boolean>,
    ]
  >([
    [
      "thread",
      (t, threadId) => {
        let next: FunctionArgs<typeof internal.threads._deleteThreadStep> = {
          threadId,
        };
        return async () => {
          const result = await t.mutation(
            internal.threads._deleteThreadStep,
            next,
          );
          next = result.next;
          return result.isDone;
        };
      },
    ],
    [
      "user",
      (t) => {
        let next: FunctionArgs<typeof internal.users._deletePageForUserId> = {
          userId: "late",
        };
        return async () => {
          const result = await t.mutation(
            internal.users._deletePageForUserId,
            next,
          );
          next = result.next;
          return result.isDone;
        };
      },
    ],
  ])(
    "%s deletion aborts a stream started after its first step before deleting the thread",
    async (_, stepper) => {
      vi.useFakeTimers();

      const t = initConvexTest();
      const thread = await t.mutation(api.threads.createThread, {
        userId: "late",
      });
      const threadId = thread._id as Id<"threads">;
      // More than one step's page of messages.
      await t.mutation(api.messages.addMessages, {
        threadId,
        messages: Array.from({ length: 150 }, (_, i) => ({
          message: { role: "user" as const, content: `Message ${i}` },
        })),
      });

      const step = stepper(t, threadId);
      let isDone = await step();
      const streamId = await t.mutation(api.streams.create, {
        threadId,
        order: 1,
        stepOrder: 0,
        format: "UIMessageChunk",
      });
      while (!isDone) {
        isDone = await step();
        const [threadDoc, stream] = await t.run(async (ctx) => [
          await ctx.db.get("threads", threadId),
          await ctx.db.get("streamingMessages", streamId),
        ]);
        if (!threadDoc) {
          expect(stream?.state).toMatchObject({
            kind: "aborted",
            reason: "Thread deleted",
          });
        }
      }
      expect(await t.run((ctx) => ctx.db.get("threads", threadId))).toBeNull();
    },
  );

  test.each([
    ["numbers", { parts: [{ type: "data", data: Array(1000).fill(0) }] }],
    [
      "text",
      { parts: [{ type: "text-delta", id: "t", delta: "x".repeat(1000) }] },
    ],
    [
      "unicode",
      { parts: [{ type: "text-delta", id: "t", delta: "🦉".repeat(250) }] },
    ],
    [
      "nested",
      {
        parts: [{ type: "data", data: { a: [1, "b", null, true, { c: [] }] } }],
      },
    ],
    ["bytes", { parts: [{ type: "file", data: new ArrayBuffer(777) }] }],
  ])("delta sizing matches Convex accounting for %s", (_name, doc) => {
    expect(convexValueSize(doc)).toBe(getConvexSize(doc));
  });

  test("sync deletion refuses a stream it cannot delete in one transaction", async () => {
    const t = convexTest({
      schema,
      modules,
      transactionLimits: true,
    });
    const thread = await t.mutation(api.threads.createThread, {
      userId: "bounded-stream-cleanup",
    });
    const threadId = thread._id as Id<"threads">;
    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: 0,
      stepOrder: 0,
      format: "UIMessageChunk",
    });
    for (let i = 0; i < 28; i++) {
      await t.mutation(api.streams.addDelta, {
        streamId,
        start: i,
        end: i + 1,
        parts: [
          { type: "text-delta", id: "large-delta", delta: "x".repeat(600_000) },
        ],
      });
    }

    await expect(
      t.mutation(api.streams.deleteStreamSync, { streamId }),
    ).rejects.toThrow(/deleteStreamAsync/);

    expect(
      await t.query(api.streams.list, {
        threadId,
        statuses: ["streaming", "finished", "aborted"],
      }),
    ).toHaveLength(1);
    expect(
      await t.run((ctx) =>
        ctx.db
          .query("streamDeltas")
          .withIndex("streamId_start_end", (q) => q.eq("streamId", streamId))
          .first(),
      ),
    ).not.toBeNull();
  });

  test("sync deletion finishes a stream that fits in one transaction", async () => {
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: 0,
      stepOrder: 0,
      format: "UIMessageChunk",
    });
    for (let i = 0; i < 18; i++) {
      await t.mutation(api.streams.addDelta, {
        streamId,
        start: i,
        end: i + 1,
        parts: [{ type: "text-delta", id: "t", delta: "x".repeat(300_000) }],
      });
    }

    await t.mutation(api.streams.deleteStreamSync, { streamId });

    expect(await countDeltas(t, streamId)).toBe(0);
    expect(
      await t.run((ctx) => ctx.db.get("streamingMessages", streamId)),
    ).toBeNull();
  });

  test("async deletion continues within a transaction while it fits", async () => {
    vi.useFakeTimers();
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: 0,
      stepOrder: 0,
      format: "UIMessageChunk",
    });
    await insertDeltas(t, streamId, 0, 5000, 10);

    await t.mutation(api.streams.deleteStreamAsync, { streamId });
    await t.finishAllScheduledFunctions(vi.runAllTimers);

    expect(await countDeltas(t, streamId)).toBe(0);
    expect(
      await t.run((ctx) => ctx.db.get("streamingMessages", streamId)),
    ).toBeNull();
    expect(await scheduledRuns(t)).toBe(1);
  });

  test("async deletion leaves a page that does not fit to the next transaction", async () => {
    vi.useFakeTimers();
    const t = convexTest({
      schema,
      modules,
      transactionLimits: { bytesRead: 3 * 1024 * 1024 },
    });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: 0,
      stepOrder: 0,
      format: "UIMessageChunk",
    });
    await insertDeltas(t, streamId, 0, 2000, 10);
    await insertDeltas(t, streamId, 2000, 4, 600_000);

    await t.mutation(api.streams.deleteStreamAsync, { streamId });
    const remainingAfterEachHop: number[] = [];
    while (
      remainingAfterEachHop.length < 10 &&
      (await t.run((ctx) => ctx.db.get("streamingMessages", streamId)))
    ) {
      vi.advanceTimersToNextTimer();
      await t.finishInProgressScheduledFunctions();
      remainingAfterEachHop.push(await countDeltas(t, streamId));
    }

    expect(remainingAfterEachHop).toEqual([4, 2, 0, 0]);
    expect(
      await t.run((ctx) => ctx.db.get("streamingMessages", streamId)),
    ).toBeNull();
  });

  test("async deletion surfaces a failed step instead of rescheduling it", async () => {
    const t = initConvexTest();
    const { streamId, fileId } = await seedStream(t);
    await t.mutation(api.streams.addDelta, {
      streamId,
      start: 0,
      end: 1,
      parts: ["delta"],
      fileRefs: [{ url: "https://files.example/stream", fileId }],
    });
    await insertDeltas(t, streamId, 1, 1500, 10);
    await t.run((ctx) => ctx.db.patch("files", fileId, { refcount: 0 }));

    await expect(
      t.mutation(internal.streams._deleteStreamAsync, { streamId }),
    ).rejects.toThrow("refcount underflow");
    expect(await countDeltas(t, streamId)).toBe(1501);
    expect(await scheduledRuns(t)).toBe(0);
  });

  test("async deletion stays within transaction read limits", async () => {
    vi.useFakeTimers();

    const t = convexTest({
      schema,
      modules,
      transactionLimits: true,
    });
    const thread = await t.mutation(api.threads.createThread, {
      userId: "bounded-stream-cleanup",
    });
    const threadId = thread._id as Id<"threads">;
    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: 0,
      stepOrder: 0,
      format: "UIMessageChunk",
    });
    for (let i = 0; i < 28; i++) {
      await t.mutation(api.streams.addDelta, {
        streamId,
        start: i,
        end: i + 1,
        parts: [
          {
            type: "text-delta",
            id: "large-delta",
            delta: "x".repeat(600_000),
          },
        ],
      });
    }

    await t.mutation(api.streams.deleteStreamAsync, { streamId });
    await t.finishAllScheduledFunctions(vi.runAllTimers);

    expect(
      await t.query(api.streams.list, {
        threadId,
        statuses: ["streaming", "finished", "aborted"],
      }),
    ).toEqual([]);
    expect(
      await t.query(api.streams.listDeltas, {
        threadId,
        cursors: [{ streamId, cursor: 0 }],
      }),
    ).toEqual([]);
  });

  test("pages large deltas across streams without gaps", async () => {
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {
      userId: "large-deltas",
    });
    const threadId = thread._id as Id<"threads">;
    const cursors = new Map<Id<"streamingMessages">, number>();
    for (let s = 0; s < 2; s++) {
      const streamId = await t.mutation(api.streams.create, {
        threadId,
        order: 0,
        stepOrder: s,
        format: "UIMessageChunk",
      });
      cursors.set(streamId, 0);
      for (let i = 0; i < 15; i++) {
        await t.mutation(api.streams.addDelta, {
          streamId,
          start: i,
          end: i + 1,
          parts: [{ type: "text-delta", id: "t", delta: "x".repeat(600_000) }],
        });
      }
    }

    for (;;) {
      const page = await t.query(api.streams.listDeltas, {
        threadId,
        cursors: [...cursors].map(([streamId, cursor]) => ({
          streamId,
          cursor,
        })),
      });
      if (page.length === 0) break;
      for (const delta of page) {
        const streamId = delta.streamId as Id<"streamingMessages">;
        expect(delta.start).toBe(cursors.get(streamId));
        cursors.set(streamId, delta.end);
      }
    }
    expect([...cursors.values()]).toEqual([15, 15]);
  });
});

describe("plain streams with their pending message", () => {
  test("addMessages createStream starts the pending message's stream, which a plain fill leaves streaming", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const saved = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "Hi." } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      createStream: { format: "UIMessageChunk" },
    });
    const pending = saved.messages[1];
    const [stream] = await t.query(api.streams.list, { threadId });
    await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: pending._id as Id<"messages">,
      messages: [{ message: { role: "assistant", content: "Hello." } }],
    });
    expect({
      stream: [
        stream.streamId === saved.streamId,
        stream.order,
        stream.stepOrder,
      ],
      after: (await t.query(api.streams.list, { threadId })).map(
        (s) => s.status,
      ),
    }).toEqual({
      stream: [true, pending.order, pending.stepOrder],
      after: ["streaming"],
    });
  });

  test("streams.fail throws for a missing stream, as streams.abort does", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const streamId = await t.mutation(api.streams.create, {
      threadId: thread._id as Id<"threads">,
      order: 0,
      stepOrder: 0,
      format: "UIMessageChunk",
    });
    await t.mutation(api.streams.deleteStreamSync, { streamId });
    await expect(
      t.mutation(api.streams.fail, { streamId, reason: "Broke." }),
    ).rejects.toThrow(`Stream not found: ${streamId}`);
  });

  test("streams.fail ends the stream as aborted with its reason, after its final delta", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const streamId = await t.mutation(api.streams.create, {
      threadId,
      order: 0,
      stepOrder: 0,
      format: "UIMessageChunk",
    });
    const failed = await t.mutation(api.streams.fail, {
      streamId,
      reason: "Broke.",
      finalDelta: {
        streamId,
        start: 0,
        end: 1,
        parts: [{ type: "text-delta", id: "a", delta: "Half." }],
      },
    });
    const [stream] = await t.query(api.streams.list, {
      threadId,
      statuses: ["aborted"],
    });
    const deltas = await t.query(api.streams.listDeltas, {
      threadId,
      cursors: [{ streamId, cursor: 0 }],
    });
    const state = await t.run(
      async (ctx) => (await ctx.db.get("streamingMessages", streamId))?.state,
    );
    expect({
      failed,
      status: stream.status,
      reason: state?.kind === "aborted" && state.reason,
      deltas: deltas.length,
    }).toEqual({
      failed: true,
      status: "aborted",
      reason: "Broke.",
      deltas: 1,
    });
  });

  test("a stream is only created with a new pending message last, else nothing is written", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "hi" } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    const rows = () =>
      t.run(async (ctx) => ({
        messages: await ctx.db.query("messages").collect(),
        streams: await ctx.db.query("streamingMessages").collect(),
      }));
    const before = await rows();
    for (const args of [
      { messages: [{ message: { role: "user" as const, content: "again" } }] },
      {
        pendingMessageId: messages[1]._id as Id<"messages">,
        messages: [
          {
            message: { role: "assistant" as const, content: [] },
            status: "pending" as const,
          },
        ],
      },
    ]) {
      await expect(
        t.mutation(api.messages.addMessages, {
          threadId,
          createStream: { format: "UIMessageChunk" },
          ...args,
        }),
      ).rejects.toThrow("createStream needs a new pending message last");
    }
    expect(await rows()).toEqual(before);
  });

  test("updateMessage refuses to end a plain streaming reply, which stays its writer's", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const reply = (text: string) =>
      t.mutation(api.messages.addMessages, {
        threadId,
        messages: [
          { message: { role: "user", content: text } },
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
        createStream: { format: "UIMessageChunk" },
      });
    const updated = await reply("Go.");
    const replyId = updated.messages[1]._id as Id<"messages">;
    for (const status of ["failed", "success"] as const) {
      await expect(
        t.mutation(api.messages.updateMessage, {
          messageId: replyId,
          patch: { status, message: { role: "assistant", content: "Edited." } },
        }),
      ).rejects.toThrow("is pending");
    }
    const [pending] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [replyId],
    });
    expect(pending).toMatchObject({
      status: "pending",
      message: { role: "assistant", content: [] },
    });
    const finalized = await reply("Again.");
    await t.mutation(api.messages.finalizeMessage, {
      messageId: finalized.messages[1]._id as Id<"messages">,
      result: { status: "failed", error: "Stopped" },
    });
    const streams = await t.query(api.streams.list, {
      threadId,
      statuses: ["streaming", "aborted"],
    });
    expect(
      [updated, finalized].map(
        (r) => streams.find((s) => s.streamId === r.streamId)?.status,
      ),
    ).toEqual(["streaming", "aborted"]);
    expect(
      await t.mutation(api.streams.addDelta, {
        streamId: updated.streamId!,
        start: 0,
        end: 1,
        parts: [{ type: "text-start", id: "t" }],
      }),
    ).toBe(true);
  });

  test("finalizing a plain streaming reply whose recovery fails aborts its stream", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const saved = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "Go." } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      createStream: { format: "UIMessageChunk" },
    });
    const reply = saved.messages[1];
    // A delta for a text part that never started, so recovery fails.
    await t.run((ctx) =>
      ctx.db.insert("streamDeltas", {
        streamId: saved.streamId as Id<"streamingMessages">,
        start: 0,
        end: 1,
        parts: [{ type: "text-delta", id: "missing", delta: "partial" }],
      }),
    );
    await t.mutation(api.messages.finalizeMessage, {
      messageId: reply._id as Id<"messages">,
      result: { status: "success" },
    });
    const [after] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [reply._id as Id<"messages">],
    });
    const linked = (
      await t.query(api.streams.list, {
        threadId,
        statuses: ["streaming", "aborted"],
      })
    ).find((s) => s.streamId === saved.streamId);
    expect([after?.status, linked?.status]).toEqual(["failed", "aborted"]);
  });

  test("a plain retry aborts the replaced attempt's stream, and its row gets what it streamed after the retry's save, which reads no live stream (#432)", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }],
    });
    const promptMessageId = messages[0]._id as Id<"messages">;
    const attempt = (failPendingSteps: boolean) =>
      t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId,
        failPendingSteps,
        messages: [
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
        createStream: { format: "UIMessageChunk" },
      });
    const first = await attempt(false);
    await t.mutation(api.streams.addDelta, {
      streamId: first.streamId!,
      start: 0,
      end: 1,
      parts: [
        { type: "start-step" },
        { type: "text-start", id: "t" },
        { type: "text-delta", id: "t", delta: "Half." },
      ],
    });
    const retry = await attempt(true);
    const rows = async () =>
      (
        await t.query(api.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
          statuses: ["pending", "failed"],
        })
      ).page.map((m) => [m.status, m.error, m.text]);
    const streams = await t.query(api.streams.list, {
      threadId,
      statuses: ["streaming", "aborted"],
    });
    expect({
      rows: await rows(),
      streams: Object.fromEntries(
        streams.map((s) => [
          s.streamId === retry.streamId ? "retry" : "replaced",
          s.status,
        ]),
      ),
    }).toEqual({
      rows: [
        ["failed", "Restarting", undefined],
        ["pending", undefined, undefined],
      ],
      streams: { replaced: "aborted", retry: "streaming" },
    });
    vi.advanceTimersByTime(1);
    await t.finishInProgressScheduledFunctions();
    expect(await rows()).toEqual([
      ["failed", "Restarting", "Half."],
      ["pending", undefined, undefined],
    ]);
  });

  test("a settled plain reply has only fields older component versions accept", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const reply = () =>
      t.mutation(api.messages.addMessages, {
        threadId,
        messages: [
          { message: { role: "user", content: "Go." } },
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
        createStream: { format: "UIMessageChunk" },
      });
    const filled = await reply();
    await t.mutation(
      api.messages.addMessages,
      omitUndefined({
        threadId,
        pendingMessageId: filled.messages[1]._id as Id<"messages">,
        messages: [{ message: { role: "assistant", content: "Done." } }],
        finishStreamId: filled.streamId,
      }),
    );
    const failed = await reply();
    await t.mutation(api.messages.finalizeMessage, {
      messageId: failed.messages[1]._id as Id<"messages">,
      result: { status: "failed", error: "Broke." },
    });
    const orphaned = await reply();
    await t.mutation(internal.streams.timeoutStream, {
      streamId: orphaned.streamId!,
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const older = convexTest(
      defineSchema({
        ...schema.tables,
        messages: defineTable(
          omit(schema.tables.messages.validator.fields, [
            "streamId",
            "fillFrom",
          ]),
        ),
      }),
      modules,
    );
    const docs = await t.run((ctx) => ctx.db.query("messages").collect());
    for (const { _id, _creationTime, ...doc } of docs) {
      await older.run((ctx) => ctx.db.insert("messages", doc));
    }
  });

  test("a retry replacing several streamed attempts stays within one transaction's reads", async () => {
    const t = convexTest({ schema, modules, transactionLimits: true });
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "go" } }],
    });
    const promptMessageId = messages[0]._id as Id<"messages">;
    const attempt = () =>
      t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId,
        messages: [
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
        createStream: { format: "UIMessageChunk" },
      });
    for (let i = 0; i < 3; i++) {
      const streamId = (await attempt()).streamId as Id<"streamingMessages">;
      for (let step = 0; step < 10; step++) {
        const id = `t${step}`;
        await t.run((ctx) =>
          ctx.db.insert("streamDeltas", {
            streamId,
            start: step,
            end: step + 1,
            parts: [
              { type: "start-step" },
              { type: "text-start", id },
              { type: "text-delta", id, delta: "x".repeat(500_000) },
              { type: "text-end", id },
              { type: "finish-step" },
            ],
          }),
        );
      }
    }
    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId,
      failPendingSteps: true,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      createStream: { format: "UIMessageChunk" },
    });
    const assistants = await t.run(async (ctx) =>
      (await ctx.db.query("messages").collect())
        .filter((m) => m.message?.role === "assistant")
        .map((m) => m.status),
    );
    expect(assistants.filter((status) => status !== "failed")).toEqual([
      "pending",
    ]);
  });
  // Another generation's reply at the order, which streamed two steps.
  const twoSteps = [
    { type: "start-step" },
    { type: "text-start", id: "t" },
    { type: "text-delta", id: "t", delta: "Theirs." },
    { type: "text-end", id: "t" },
    { type: "finish-step" },
    { type: "start-step" },
    { type: "text-start", id: "u" },
    { type: "text-delta", id: "u", delta: "Theirs too." },
  ];
  // A step cut off mid-text: what follows its last save is its own row's.
  const cutStep = twoSteps.slice(0, 3);
  async function streamedReply(
    t: ReturnType<typeof initConvexTest>,
    parts: object[] = twoSteps,
  ) {
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const saved = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "Go." } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      createStream: { format: "UIMessageChunk" },
    });
    const streamId = saved.streamId as Id<"streamingMessages">;
    await t.mutation(api.streams.addDelta, {
      streamId,
      start: 0,
      end: 1,
      parts,
    });
    return {
      threadId,
      prompt: saved.messages[0],
      reply: saved.messages[1],
      streamId,
    };
  }

  test("a generateText reply at another generation's order recovers none of its stream", async () => {
    const t = initConvexTest();
    const { threadId, prompt } = await streamedReply(t);
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt._id as Id<"messages">,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      generationId: "plain",
    });
    const messageId = messages[0]._id as Id<"messages">;
    await t.mutation(api.messages.finalizeMessage, {
      messageId,
      result: { status: "failed", error: "Ended." },
    });
    const [ours] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [messageId],
    });
    expect([ours?.status, ours?.text ?? ""]).toEqual(["failed", ""]);
  });

  test("a reply recovers its own stream, however many other streams share its order", async () => {
    const t = initConvexTest();
    const { threadId, reply } = await streamedReply(t);
    for (let i = 0; i < 11; i++) {
      await t.mutation(api.streams.create, {
        threadId,
        order: reply.order,
        stepOrder: reply.stepOrder,
        format: "UIMessageChunk",
      });
    }
    await t.mutation(api.messages.finalizeMessage, {
      messageId: reply._id as Id<"messages">,
      result: { status: "success" },
    });
    const [row] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [reply._id as Id<"messages">],
    });
    expect([row?.status, row?.text]).toEqual(["success", "Theirs."]);
  });
  test("a plain stream that times out fails the pending reply it carries, with what it streamed", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { reply, streamId } = await streamedReply(t, cutStep);
    await t.mutation(internal.streams.timeoutStream, { streamId });
    vi.advanceTimersByTime(1);
    await t.finishInProgressScheduledFunctions();
    const [row] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [reply._id as Id<"messages">],
    });
    const stream = await t.run((ctx) =>
      ctx.db.get("streamingMessages", streamId),
    );
    expect([row?.status, row?.text, stream?.state.kind]).toEqual([
      "failed",
      "Theirs.",
      "aborted",
    ]);
  });
  test.each(["times out", "is stopped and cleaned up"] as const)(
    "a plain reply whose stream %s after a tool returned keeps its text and the result, as its writer's own save would",
    async (end) => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, reply, streamId } = await streamedReply(t, [
        ...cutStep,
        { type: "text-end", id: "t" },
        ...["a", "b"].map((toolCallId) => ({
          type: "tool-input-available",
          toolCallId,
          toolName: "lookup",
          input: {},
        })),
        { type: "tool-output-available", toolCallId: "a", output: "Found." },
      ]);
      if (end === "times out") {
        await t.mutation(internal.streams.timeoutStream, { streamId });
      } else {
        await t.mutation(api.streams.abortByOrder, {
          threadId,
          order: reply.order,
          reason: "Stopped",
        });
      }
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const { page } = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      });
      const error = end === "times out" ? "Stream timed out" : "Stopped";
      expect(
        page.slice(1).map((m) => [m.status, m.error, m.message?.role, m.text]),
      ).toEqual([
        ["failed", error, "assistant", "Theirs."],
        ["failed", error, "tool", undefined],
      ]);
      expect(page[2].message).toEqual({
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "a",
            toolName: "lookup",
            output: { type: "text", value: "Found." },
          },
        ],
      });
    },
  );
  test("deleting a live plain stream whose reply is pending reads none of its deltas, which its writer may still be adding", async () => {
    const t = initConvexTest();
    const { streamId } = await streamedReply(t);
    const ranges = await rangesRead(() =>
      t.mutation(api.streams.deleteStreamSync, { streamId }),
    );
    expect(ranges.some((r) => r.includes("messages"))).toBe(true);
    expect(ranges.filter((r) => r.includes("streamDeltas"))).toEqual([]);
  });
  // convex-test runs mutations one at a time, so it can't race a writer's
  // addDelta with the stop: a stop that read the deltas conflicted with each
  // one the writer added while it ran, on every retry.
  test.each(["abort", "abortByOrder"] as const)(
    "a stop by %s between its writer's deltas reads none of them, and the reply ends with all it streamed",
    async (by) => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, reply, streamId } = await streamedReply(t, cutStep);
      const addDelta = (start: number, delta: string) =>
        t.mutation(api.streams.addDelta, {
          streamId,
          start,
          end: start + 1,
          parts: [{ type: "text-delta", id: "t", delta }],
        });
      expect(await addDelta(1, " And more.")).toBe(true);
      const ranges = await rangesRead(() =>
        by === "abort"
          ? t.mutation(api.streams.abort, { streamId, reason: "Stopped" })
          : t.mutation(api.streams.abortByOrder, {
              threadId,
              order: reply.order,
              reason: "Stopped",
            }),
      );
      expect(ranges.filter((r) => r.includes("streamDeltas"))).toEqual([]);
      expect(await addDelta(2, " Too late.")).toBe(false);
      const listed = () =>
        t
          .query(api.streams.list, { threadId })
          .then((streams) => streams.map((s) => [s.streamId, s.status]));
      const row = async () => {
        const [doc] = await t.query(api.messages.getMessagesByIds, {
          messageIds: [reply._id as Id<"messages">],
        });
        return [doc?.status, doc?.error, doc?.text];
      };
      // Until the reply is filled, the stopped stream shows in its place.
      expect([await listed(), await row()]).toEqual([
        [[streamId, "aborted"]],
        ["pending", undefined, undefined],
      ]);
      vi.runOnlyPendingTimers();
      await t.finishInProgressScheduledFunctions();
      expect([await listed(), await row()]).toEqual([
        [],
        ["failed", "Stopped", "Theirs. And more."],
      ]);
    },
  );
  test("list finds a stopped stream awaiting its fill among many finished aborted ones, reading none of them", async () => {
    const t = initConvexTest();
    const { threadId, reply, streamId } = await streamedReply(t, cutStep);
    await t.run(async (ctx) => {
      for (let i = 1; i <= 150; i++) {
        await ctx.db.insert("streamingMessages", {
          threadId,
          order: reply.order + i,
          stepOrder: 0,
          state: { kind: "aborted", reason: "Stopped" },
        });
      }
    });
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    let listed: { streamId: string; status: string }[] = [];
    const ranges = await rangesRead(async () => {
      listed = await t.query(api.streams.list, { threadId });
    });
    expect(listed.map((s) => [s.streamId, s.status])).toEqual([
      [streamId, "aborted"],
    ]);
    expect(ranges.filter((r) => r.includes('"aborted"'))).toEqual([]);
    expect(ranges.some((r) => r.includes('"awaitingFill"'))).toBe(true);
  });
  test.each([
    ["a stop aborted", "by its cleanup", internal.streams._deleteStreamAsync],
    ["a stop aborted", "at once", api.streams.deleteStreamSync],
    ["is still live", "in batches", api.streams.deleteStreamAsync],
    ["is still live", "at once", api.streams.deleteStreamSync],
  ] as const)(
    "a plain reply whose stream %s, and whose writer never saves again, ends with what it streamed when the stream is deleted %s, which deletes the stream after",
    async (state, _, deleteStream) => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { reply, streamId } = await streamedReply(t, cutStep);
      if (state === "a stop aborted") {
        await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
      }
      await t.mutation(deleteStream, { streamId });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const [row] = await t.query(api.messages.getMessagesByIds, {
        messageIds: [reply._id as Id<"messages">],
      });
      const stream = await t.run((ctx) =>
        ctx.db.get("streamingMessages", streamId),
      );
      expect([row?.status, row?.error, row?.text, stream]).toEqual([
        "failed",
        state === "a stop aborted" ? "Stopped" : "Stream deleted",
        "Theirs.",
        null,
      ]);
    },
  );
  test.each(["is still live", "a stop aborted"] as const)(
    "an orphan's stream that %s is deleted only after its fill read it, however late the fill runs",
    async (state) => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, prompt, reply, streamId } = await streamedReply(
        t,
        cutStep,
      );
      if (state === "a stop aborted") {
        await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
      }
      await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        failPendingSteps: true,
        messages: [
          { message: { role: "assistant", content: [] }, status: "pending" },
        ],
      });
      // A scheduler running behind runs any deletion due before the fill.
      const due = await t.run(async (ctx) => {
        const stream = await ctx.db.get("streamingMessages", streamId);
        const id =
          (stream?.state.kind === "finished" ||
            stream?.state.kind === "aborted") &&
          stream.state.cleanupFnId;
        const fn = id
          ? await ctx.db.system.get("_scheduled_functions", id)
          : null;
        return fn?.state.kind === "pending";
      });
      if (due) {
        await t.mutation(internal.streams._deleteStreamAsync, { streamId });
      }
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const [row] = await t.query(api.messages.getMessagesByIds, {
        messageIds: [reply._id as Id<"messages">],
      });
      const stream = await t.run((ctx) =>
        ctx.db.get("streamingMessages", streamId),
      );
      expect([row?.status, row?.text, stream]).toEqual([
        "failed",
        "Theirs.",
        null,
      ]);
    },
  );
  test.each([
    ["stopped by order", "at once", api.streams.deleteStreamSync],
    ["stopped by order", "in batches", api.streams.deleteStreamAsync],
    ["stopped by its id", "at once", api.streams.deleteStreamSync],
    ["timed out", "at once", api.streams.deleteStreamSync],
  ] as const)(
    "a plain reply whose stream %s keeps what it streamed when the stream is deleted %s before its fill runs",
    async (end, _, deleteStream) => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, reply, streamId } = await streamedReply(t, cutStep);
      if (end === "stopped by order") {
        await t.mutation(api.streams.abortByOrder, {
          threadId,
          order: reply.order,
          reason: "Stopped",
        });
      } else if (end === "stopped by its id") {
        await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
      } else {
        await t.mutation(internal.streams.timeoutStream, { streamId });
      }
      await t.mutation(deleteStream, { streamId });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const [row] = await t.query(api.messages.getMessagesByIds, {
        messageIds: [reply._id as Id<"messages">],
      });
      const stream = await t.run((ctx) =>
        ctx.db.get("streamingMessages", streamId),
      );
      expect([row?.status, row?.error, row?.text, stream]).toEqual([
        "failed",
        end === "timed out" ? "Stream timed out" : "Stopped",
        "Theirs.",
        null,
      ]);
    },
  );
  test("a stopped reply's writer saving its step after the stop leaves one row per message, with what it saved", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, prompt, reply } = await streamedReply(t, [
      ...cutStep,
      { type: "text-end", id: "t" },
      {
        type: "tool-input-available",
        toolCallId: "a",
        toolName: "lookup",
        input: {},
      },
      { type: "tool-output-available", toolCallId: "a", output: "Found." },
    ]);
    await t.mutation(api.streams.abortByOrder, {
      threadId,
      order: reply.order,
      reason: "Stopped",
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const filled = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    });
    expect(filled.page).toHaveLength(3);
    expect(filled.page.filter((m) => "filledFrom" in m)).toEqual([]);
    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt._id as Id<"messages">,
      pendingMessageId: reply._id as Id<"messages">,
      messages: [
        {
          message: {
            role: "assistant",
            content: [
              { type: "text", text: "Theirs, saved." },
              {
                type: "tool-call",
                toolCallId: "a",
                toolName: "lookup",
                input: {},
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
                toolCallId: "a",
                toolName: "lookup",
                output: { type: "text", value: "Found, saved." },
              },
            ],
          },
        },
      ],
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const { page } = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    });
    expect(
      page
        .slice(1)
        .map((m) => [
          m.message?.role,
          m.status,
          m.error,
          m.text ??
            JSON.stringify(
              (m.message?.content as { output?: unknown }[])[0]?.output,
            ),
        ]),
    ).toEqual([
      ["assistant", "failed", "Stopped", "Theirs, saved."],
      [
        "tool",
        "failed",
        "Stopped",
        JSON.stringify({ type: "text", value: "Found, saved." }),
      ],
    ]);
  });
  test("a stopped reply's writer saving fewer messages than its stop filled leaves only what it saved", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, prompt, reply, streamId } = await streamedReply(t, [
      ...cutStep,
      { type: "text-end", id: "t" },
      {
        type: "tool-input-available",
        toolCallId: "a",
        toolName: "lookup",
        input: {},
      },
      { type: "tool-output-available", toolCallId: "a", output: "Found." },
    ]);
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const rows = async () =>
      (
        await t.query(api.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        })
      ).page
        .slice(1)
        .map((m) => [m.message?.role, m.status, m.text]);
    expect(await rows()).toEqual([
      ["assistant", "failed", "Theirs."],
      ["tool", "failed", undefined],
    ]);
    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt._id as Id<"messages">,
      pendingMessageId: reply._id as Id<"messages">,
      messages: [{ message: { role: "assistant", content: "Theirs, saved." } }],
    });
    expect(await rows()).toEqual([["assistant", "failed", "Theirs, saved."]]);
  });
  describe("a reply whose step another writer's row follows keeps what its open step streamed", () => {
    const stepOne = [
      { type: "start-step" },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: "Looking." },
      { type: "text-end", id: "t" },
      {
        type: "tool-input-available",
        toolCallId: "a",
        toolName: "lookup",
        input: {},
      },
      { type: "tool-output-available", toolCallId: "a", output: "Found." },
      { type: "finish-step" },
    ];
    const stepTwo = [
      { type: "start-step" },
      { type: "text-start", id: "u" },
      { type: "text-delta", id: "u", delta: "Step two." },
    ];
    const stepOneRows = [
      {
        message: {
          role: "assistant" as const,
          content: [
            { type: "text" as const, text: "Looking." },
            {
              type: "tool-call" as const,
              toolCallId: "a",
              toolName: "lookup",
              input: {},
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
              toolCallId: "a",
              toolName: "lookup",
              output: { type: "text" as const, value: "Found." },
            },
          ],
        },
      },
    ];
    const pending = {
      message: { role: "assistant" as const, content: [] },
      status: "pending" as const,
    };
    test.each([
      ["saved at its prompt", "stopped"],
      ["saved at its prompt", "finalized failed"],
      ["saved with no prompt or order", "stopped"],
      ["saved with no prompt or order", "finalized failed"],
    ] as const)(
      "when it is %s and the reply is %s",
      async (foreign, ending) => {
        vi.useFakeTimers();
        const t = initConvexTest();
        const { threadId, prompt, reply, streamId } = await streamedReply(
          t,
          stepOne,
        );
        await t.mutation(api.messages.addMessages, {
          threadId,
          ...(foreign === "saved at its prompt"
            ? { promptMessageId: prompt._id as Id<"messages"> }
            : {}),
          messages: [{ message: { role: "assistant", content: "A note." } }],
        });
        const saved = await t.mutation(api.messages.addMessages, {
          threadId,
          promptMessageId: prompt._id as Id<"messages">,
          pendingMessageId: reply._id as Id<"messages">,
          messages: [...stepOneRows, pending],
        });
        await t.mutation(api.streams.addDelta, {
          streamId,
          start: 1,
          end: 2,
          parts: stepTwo,
        });
        if (ending === "stopped") {
          await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
        } else {
          await t.mutation(api.messages.finalizeMessage, {
            messageId: saved.messages.at(-1)!._id as Id<"messages">,
            result: { status: "failed", error: "Crashed" },
          });
        }
        await t.finishAllScheduledFunctions(vi.runAllTimers);
        const { page } = await t.query(api.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        });
        expect(page.slice(1).map((m) => [m.message?.role, m.text])).toEqual([
          ["assistant", "Looking."],
          ["assistant", "A note."],
          ["tool", undefined],
          ["assistant", "Step two."],
        ]);
      },
    );
    test("when a stop filled the open step before its writer saved the step before it", async () => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, prompt, reply, streamId } = await streamedReply(t, [
        ...stepOne,
        ...stepTwo,
      ]);
      await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const saved = await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        pendingMessageId: reply._id as Id<"messages">,
        messages: [...stepOneRows, pending],
      });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const { page } = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      });
      expect(
        page.slice(1).map((m) => [m.message?.role, m.status, m.text]),
      ).toEqual([
        ["assistant", "failed", "Looking."],
        ["tool", "failed", undefined],
        ["assistant", "failed", "Step two."],
      ]);
      expect(saved.messages.map((m) => m._id)).toEqual(
        page.slice(1).map((m) => m._id),
      );
    });
    test("when its writer's late save of the step before carries more rows than the stop filled for it", async () => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, prompt, reply, streamId } = await streamedReply(t, [
        ...stepOne.filter((p) => p.type !== "tool-output-available"),
        ...stepTwo,
      ]);
      await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        pendingMessageId: reply._id as Id<"messages">,
        messages: [...stepOneRows, pending],
      });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const { page } = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      });
      expect(page.slice(1).map((m) => [m.message?.role, m.text])).toEqual([
        ["assistant", "Looking."],
        ["tool", undefined],
        ["assistant", "Step two."],
      ]);
    });
    test("when its writer's late save of the step before ends with a user message", async () => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, prompt, reply, streamId } = await streamedReply(t, [
        ...stepOne.filter((p) => p.type !== "tool-output-available"),
        ...stepTwo,
      ]);
      await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        pendingMessageId: reply._id as Id<"messages">,
        messages: [
          ...stepOneRows,
          { message: { role: "user", content: "Next." } },
        ],
      });
      const { page } = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      });
      expect(
        page.slice(1).map((m) => [m.order, m.message?.role, m.text]),
      ).toEqual([
        [0, "assistant", "Looking."],
        [0, "tool", undefined],
        [0, "assistant", "Step two."],
        [1, "user", "Next."],
      ]);
    });
    test.each(["finished by its save", "stopped", "timed out"] as const)(
      "and a placeholder at its order that is finalized after it was %s recovers none of it again",
      async (end) => {
        vi.useFakeTimers();
        const t = initConvexTest();
        const { threadId, prompt, reply, streamId } = await streamedReply(
          t,
          end === "finished by its save" ? stepOne : [...stepOne, ...stepTwo],
        );
        if (end === "finished by its save") {
          await t.mutation(api.messages.addMessages, {
            threadId,
            promptMessageId: prompt._id as Id<"messages">,
            pendingMessageId: reply._id as Id<"messages">,
            finishStreamId: streamId,
            messages: stepOneRows,
          });
        } else if (end === "stopped") {
          await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
        } else {
          await t.mutation(internal.streams.timeoutStream, { streamId });
        }
        // The stop's fill, but not the stream's deletion minutes after it.
        await t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1000));
        const before = await t.query(api.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        });
        const placeholder = await t.mutation(api.messages.addMessages, {
          threadId,
          promptMessageId: prompt._id as Id<"messages">,
          messages: [pending],
        });
        await t.mutation(api.messages.finalizeMessage, {
          messageId: placeholder.messages[0]._id as Id<"messages">,
          result: { status: "failed", error: "Crashed" },
        });
        await t.finishAllScheduledFunctions(vi.runAllTimers);
        const { page } = await t.query(api.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        });
        expect(page.map((m) => [m.message?.role, m.text])).toEqual([
          ...before.page.map((m) => [m.message?.role, m.text]),
          ["assistant", undefined],
        ]);
      },
    );
    test("and a placeholder at its order finalized after a stop filled only the reply's row recovers the steps that fill didn't write", async () => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, prompt, streamId } = await streamedReply(t, [
        ...stepOne,
        ...stepTwo,
      ]);
      await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        messages: [{ message: { role: "assistant", content: "A note." } }],
      });
      await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
      // The stop's fill, but not the stream's deletion minutes after it.
      await t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1000));
      const placeholder = await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        messages: [pending],
      });
      await t.mutation(api.messages.finalizeMessage, {
        messageId: placeholder.messages[0]._id as Id<"messages">,
        result: { status: "failed", error: "Crashed" },
      });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const { page } = await t.query(api.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      });
      expect(page.slice(1).map((m) => [m.message?.role, m.text])).toEqual([
        ["assistant", "Looking."],
        ["assistant", "A note."],
        ["assistant", "Step two."],
      ]);
    });
  });
  describe("a stopped reply's late save that writes no reply keeps every row its stop filled", () => {
    async function filledStop() {
      vi.useFakeTimers();
      const t = initConvexTest();
      const streamed = await streamedReply(t, [
        ...cutStep,
        { type: "text-end", id: "t" },
        {
          type: "tool-input-available",
          toolCallId: "a",
          toolName: "lookup",
          input: {},
        },
        { type: "tool-output-available", toolCallId: "a", output: "Found." },
      ]);
      await t.mutation(api.streams.abort, {
        streamId: streamed.streamId,
        reason: "Stopped",
      });
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const rows = async () =>
        (
          await t.run((ctx) =>
            ctx.db
              .query("messages")
              .withIndex("threadId_status_tool_order_stepOrder")
              .collect(),
          )
        )
          .filter((m) => m.message?.role !== "user")
          .sort((a, b) => a.stepOrder - b.stepOrder)
          .map((m) => [m.message?.role, m.status, m.text]);
      const filled = [
        ["assistant", "failed", "Theirs."],
        ["tool", "failed", undefined],
      ];
      expect(await rows()).toEqual(filled);
      return { t, ...streamed, rows, filled };
    }
    test("when its prompt is gone", async () => {
      const { t, threadId, prompt, reply, rows, filled } = await filledStop();
      await t.run((ctx) =>
        ctx.db.delete("messages", prompt._id as Id<"messages">),
      );
      const saved = await t.mutation(api.messages.addMessages, {
        threadId,
        promptMessageId: prompt._id as Id<"messages">,
        pendingMessageId: reply._id as Id<"messages">,
        abandonIfPromptMissing: true,
        messages: [{ message: { role: "assistant", content: "Late." } }],
      });
      expect(saved.messages).toEqual([]);
      expect(await rows()).toEqual(filled);
    });
    test("when it carries no messages", async () => {
      const { t, threadId, reply, rows, filled } = await filledStop();
      await t.mutation(api.messages.addMessages, {
        threadId,
        pendingMessageId: reply._id as Id<"messages">,
        messages: [],
      });
      expect(await rows()).toEqual(filled);
    });
  });
  test("a stopped reply its writer saves as a success before the stop's fill ends stopped", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, prompt, reply, streamId } = await streamedReply(
      t,
      cutStep,
    );
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt._id as Id<"messages">,
      pendingMessageId: reply._id as Id<"messages">,
      messages: [{ message: { role: "assistant", content: "Theirs, saved." } }],
    });
    const ended = async () => {
      const [row] = await t.query(api.messages.getMessagesByIds, {
        messageIds: [reply._id as Id<"messages">],
      });
      return [row?.status, row?.error, row?.text];
    };
    expect(await ended()).toEqual(["failed", "Stopped", "Theirs, saved."]);
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await ended()).toEqual(["failed", "Stopped", "Theirs, saved."]);
  });
  test("list shows a stopped stream awaiting its fill to a caller asking for streaming ones only", async () => {
    const t = initConvexTest();
    const { threadId, streamId } = await streamedReply(t, cutStep);
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    const listed = async (statuses: ("streaming" | "aborted")[]) =>
      (await t.query(api.streams.list, { threadId, statuses })).map((s) => [
        s.streamId,
        s.status,
      ]);
    expect(await listed(["streaming"])).toEqual([[streamId, "aborted"]]);
    expect(await listed(["streaming", "aborted"])).toEqual([
      [streamId, "aborted"],
    ]);
  });
  test("a finished stream an orphan's ending holds for its fill awaits it with no deletion scheduled", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, prompt, streamId } = await streamedReply(t, cutStep);
    await t.mutation(api.streams.finish, { streamId });
    const state = () =>
      t.run(
        async (ctx) => (await ctx.db.get("streamingMessages", streamId))?.state,
      );
    expect((await state())?.kind).toBe("finished");
    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt._id as Id<"messages">,
      failPendingSteps: true,
      messages: [],
    });
    expect(await state()).toEqual({
      kind: "awaitingFill",
      reason: "Restarting",
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await state()).toBeNull();
  });
  test("a restart that ends a stopped reply before the stop's fill ends it stopped, with what it streamed", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, prompt, reply, streamId } = await streamedReply(
      t,
      cutStep,
    );
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt._id as Id<"messages">,
      failPendingSteps: true,
      messages: [],
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const [row] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [reply._id as Id<"messages">],
    });
    expect([row?.status, row?.error, row?.text]).toEqual([
      "failed",
      "Stopped",
      "Theirs.",
    ]);
  });
  test("a stopped reply's row an app edited after the fill keeps the edit when its writer saves the step late", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, prompt, reply } = await streamedReply(t, [
      ...cutStep,
      { type: "text-end", id: "t" },
      {
        type: "tool-input-available",
        toolCallId: "a",
        toolName: "lookup",
        input: {},
      },
      { type: "tool-output-available", toolCallId: "a", output: "Found." },
    ]);
    await t.mutation(api.streams.abortByOrder, {
      threadId,
      order: reply.order,
      reason: "Stopped",
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const result = (value: string) => ({
      role: "tool" as const,
      content: [
        {
          type: "tool-result" as const,
          toolCallId: "a",
          toolName: "lookup",
          output: { type: "text" as const, value },
        },
      ],
    });
    const filled = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    });
    await t.mutation(api.messages.updateMessage, {
      messageId: filled.page[2]._id as Id<"messages">,
      patch: { message: result("Edited.") },
    });
    await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: prompt._id as Id<"messages">,
      pendingMessageId: reply._id as Id<"messages">,
      messages: [
        {
          message: {
            role: "assistant",
            content: [
              { type: "text", text: "Theirs, saved." },
              {
                type: "tool-call",
                toolCallId: "a",
                toolName: "lookup",
                input: {},
              },
            ],
          },
        },
        { message: result("Found, saved.") },
      ],
    });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const { page } = await t.query(api.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    });
    expect(
      page
        .slice(1)
        .map((m) => [
          m.message?.role,
          m.text ??
            (m.message?.content as { output?: { value: string } }[])[0]?.output
              ?.value,
        ]),
    ).toEqual([
      ["assistant", "Theirs, saved."],
      ["tool", "Edited."],
      ["tool", "Found, saved."],
    ]);
  });
  test("a turn row's ending whose fill a later generation skips is still reported, failed", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, prompt, reply, streamId } = await streamedReply(
      t,
      cutStep,
    );
    const messageId = reply._id as Id<"messages">;
    const onSaveMessages = await t.run(async (ctx) => {
      // A turn that began its second generation after the row ended.
      const turnId = await ctx.db.insert("turns", {
        threadId,
        order: reply.order,
        promptMessageId: prompt._id as Id<"messages">,
        action: "generate",
        retries: 0,
        status: "live",
        attempt: 2,
        job: { generation: 2 },
        generations: 2,
        nextStep: 1,
        openStep: 0,
        firstStep: 0,
      });
      await ctx.db.patch("messages", messageId, {
        turnId,
        status: "failed",
        error: "Stream timed out",
        fillFrom: streamId,
      });
      return createFunctionHandle(api.threads.createThread);
    });
    await t.mutation(internal.messages._fillEnded, {
      messageId,
      stream: streamId,
      error: "Stream timed out",
      onSaveMessages,
      begun: 1,
    });
    const reports = await t.run(async (ctx) =>
      (await ctx.db.system.query("_scheduled_functions").collect())
        .map((fn) => fn.args[0] as { messages?: { status: string }[] })
        .flatMap((args) => args.messages ?? [])
        .map((m) => m.status),
    );
    expect(reports).toEqual(["failed"]);
  });
  test.each(["an orphan's ending", "its own writer"] as const)(
    "a reply filled by %s keeps no vector it had before, as none is orphaned",
    async (by) => {
      vi.useFakeTimers();
      const t = initConvexTest();
      const { threadId, reply, streamId } = await streamedReply(t, cutStep);
      const messageId = reply._id as Id<"messages">;
      if (by === "an orphan's ending") {
        await t.mutation(internal.streams.timeoutStream, { streamId });
      }
      await t.mutation(api.vector.index.insertBatch, {
        vectorDimension: 128,
        vectors: [
          {
            model: "m",
            table: "messages",
            threadId,
            vector: Array.from({ length: 128 }, () => 0),
            messageId,
          },
        ],
      });
      if (by === "its own writer") {
        await t.mutation(api.messages.addMessages, {
          threadId,
          pendingMessageId: messageId,
          messages: [{ message: { role: "assistant", content: "Mine." } }],
          finishStreamId: streamId,
        });
      }
      await t.finishAllScheduledFunctions(vi.runAllTimers);
      const [row] = await t.query(api.messages.getMessagesByIds, {
        messageIds: [messageId],
      });
      const vectors = await t.run((ctx) =>
        ctx.db.query("embeddings_128").collect(),
      );
      expect([row?.text, row?.embeddingId, vectors]).toEqual([
        by === "its own writer" ? "Mine." : "Theirs.",
        undefined,
        [],
      ]);
    },
  );
  test("a plain reply's own save after a stop aborted its stream ends what it saves with the stop's reason, keeping what it carried", async () => {
    const t = initConvexTest();
    const { threadId, reply, streamId } = await streamedReply(t);
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: reply._id as Id<"messages">,
      messages: [
        { message: { role: "assistant", content: "Theirs." } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      finishStreamId: streamId,
    });
    expect(messages.map((m) => [m.status, m.error, m.text])).toEqual([
      ["failed", "Stopped", "Theirs."],
      ["failed", "Stopped", undefined],
    ]);
  });
  test("a listed aborted stream carries the reason it was aborted with", async () => {
    const t = initConvexTest();
    const { threadId, streamId } = await streamedReply(t);
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    const listed = await t.query(api.streams.list, {
      threadId,
      statuses: ["streaming", "aborted"],
    });
    expect(listed.map((s) => [s.status, s.abortReason])).toEqual([
      ["aborted", "Stopped"],
    ]);
  });
  test("deleting a plain reply's prompt aborts the stream its save started, and fails the reply unlinked", async () => {
    const t = initConvexTest();
    const thread = await t.mutation(api.threads.createThread, {});
    const threadId = thread._id as Id<"threads">;
    const saved = await t.mutation(api.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "Hi." } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      createStream: { format: "UIMessageChunk" },
      generationId: "g",
    });
    await t.mutation(api.messages.deleteByIds, {
      messageIds: [saved.messages[0]._id as Id<"messages">],
    });
    const listed = await t.query(api.streams.list, {
      threadId,
      statuses: ["streaming", "aborted"],
    });
    const reply = await t.run((ctx) =>
      ctx.db.get("messages", saved.messages[1]._id as Id<"messages">),
    );
    expect({
      streams: listed.map((s) => [s.status, s.abortReason]),
      reply: [
        reply?.status,
        reply?.error,
        reply?.streamId,
        reply?.generationId,
      ],
    }).toEqual({
      streams: [["aborted", "Message deleted"]],
      reply: ["failed", "Message deleted", undefined, undefined],
    });
  });
  test("a final delta lands only in the stream it ends, and only while that stream streams", async () => {
    const t = initConvexTest();
    const { threadId, streamId: theirs } = await streamedReply(t);
    const mine = await t.mutation(api.streams.create, {
      threadId,
      order: 0,
      stepOrder: 5,
      format: "UIMessageChunk",
    });
    const late = {
      streamId: theirs,
      start: 1,
      end: 2,
      parts: [{ type: "text-delta", id: "u", delta: " late" }],
    };
    await expect(
      t.mutation(api.streams.finish, { streamId: mine, finalDelta: late }),
    ).rejects.toThrow(`Final delta is for stream ${theirs}, not ${mine}`);
    await t.mutation(api.streams.abort, { streamId: theirs, reason: "Stop" });
    await t.mutation(api.streams.finish, {
      streamId: theirs,
      finalDelta: late,
    });
    expect(await countDeltas(t, theirs)).toBe(1);
  });
  test("deleting a thread's streams after a stop ends the stopped stream's pending reply failed", async () => {
    vi.useFakeTimers();
    const t = initConvexTest();
    const { threadId, reply, streamId } = await streamedReply(t);
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    await t.action(api.streams.deleteAllStreamsForThreadIdSync, { threadId });
    await t.finishAllScheduledFunctions(vi.runAllTimers);
    const [row] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [reply._id as Id<"messages">],
    });
    const stream = await t.run((ctx) =>
      ctx.db.get("streamingMessages", streamId),
    );
    expect([row?.status, row?.error, stream]).toEqual([
      "failed",
      "Stopped",
      null,
    ]);
  });
  test("a plain reply's own save after a stop keeps no vector for the row it ends failed", async () => {
    const t = initConvexTest();
    const { threadId, reply, streamId } = await streamedReply(t);
    await t.mutation(api.streams.abort, { streamId, reason: "Stopped" });
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      pendingMessageId: reply._id as Id<"messages">,
      messages: [{ message: { role: "assistant", content: "Theirs." } }],
      embeddings: {
        model: "m",
        dimension: 128,
        vectors: [Array.from({ length: 128 }, () => 0.1)],
      },
      finishStreamId: streamId,
    });
    const vectors = await t.run((ctx) =>
      ctx.db.query("embeddings_128").collect(),
    );
    expect([messages[0].status, messages[0].embeddingId, vectors]).toEqual([
      "failed",
      undefined,
      [],
    ]);
  });
  test.each([
    ["nothing", []],
    ["its text", twoSteps],
  ])(
    "finalizing a plain streaming reply as a success finishes its stream, which carried %s",
    async (_, parts) => {
      const t = initConvexTest();
      const { reply, streamId } = await streamedReply(t, parts);
      await t.mutation(api.messages.finalizeMessage, {
        messageId: reply._id as Id<"messages">,
        result: { status: "success" },
      });
      const [row] = await t.query(api.messages.getMessagesByIds, {
        messageIds: [reply._id as Id<"messages">],
      });
      const stream = await t.run((ctx) =>
        ctx.db.get("streamingMessages", streamId),
      );
      expect([row?.status, stream?.state.kind]).toEqual([
        "success",
        "finished",
      ]);
    },
  );
});

// The query sources a call reads, from the syscalls every ctx.db query goes
// through.
async function rangesRead(call: () => Promise<unknown>) {
  const g = globalThis as unknown as { Convex: Record<string, unknown> };
  const inner = g.Convex;
  const ranges: string[] = [];
  const note = (json: string) =>
    ranges.push(JSON.stringify(JSON.parse(json).query?.source ?? {}));
  g.Convex = {
    get syscall() {
      const f = inner.syscall as (op: string, json: string) => string;
      return (op: string, json: string) => {
        if (op === "1.0/queryStream") note(json);
        return f(op, json);
      };
    },
    get jsSyscall() {
      return inner.jsSyscall;
    },
    get asyncSyscall() {
      const f = inner.asyncSyscall as (op: string, json: string) => unknown;
      return (op: string, json: string) => {
        if (op === "1.0/queryPage") note(json);
        return f(op, json);
      };
    },
  };
  try {
    await call();
  } finally {
    g.Convex = inner;
  }
  return ranges;
}
