/// <reference types="vite/client" />

import { convexTest } from "convex-test";
import { afterEach, describe, expect, test, vi } from "vitest";
import type { FunctionArgs } from "convex/server";
import { getConvexSize } from "convex/values";
import { convexValueSize } from "./streams.js";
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
