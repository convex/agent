import { expect, test, vi } from "vitest";
import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { v } from "convex/values";
import { z } from "zod/v4";
import { Agent } from "../index.js";
import type { MessageDoc } from "../../validators.js";
import type { ActionCtx } from "./types.js";
import { app, components } from "./setup.test.js";
import { mockModel } from "./mockModel.js";

const storage = v.union(
  v.literal("store"),
  v.literal("none"),
  v.literal("noThread"),
);

const run = app.action({
  args: { storage },
  handler: async (ctx, args) => {
    const usage: Array<number | undefined> = [];
    let rawResponses = 0;
    const agent = new Agent(components.agent, {
      name: "stream-object",
      languageModel: mockModel({
        content: [{ type: "text", text: JSON.stringify({ hello: 1 }) }],
      }),
      usageHandler: async (_ctx, { usage: { totalTokens } }) => {
        usage.push(totalTokens);
      },
      rawRequestResponseHandler: async () => {
        rawResponses++;
      },
      ...(args.storage === "none"
        ? { storageOptions: { saveMessages: "none" as const } }
        : {}),
    });
    const threadId =
      args.storage === "noThread"
        ? undefined
        : (await agent.createThread(ctx, {})).threadId;
    const result = await agent.streamObject(
      ctx,
      threadId ? { threadId } : { userId: "user-1" },
      { prompt: "Go.", schema: z.object({ hello: z.string() }) },
    );
    for await (const _ of result.partialObjectStream) {
      // Drain.
    }
    await result.object.catch(() => {});
    const statuses = async () => {
      if (!threadId) return [];
      const { page } = await ctx.runQuery(
        components.agent.messages.listMessagesByThreadId,
        {
          threadId,
          order: "asc",
          paginationOpts: { cursor: null, numItems: 10 },
        },
      );
      return (page as MessageDoc[]).map((m) => [m.message?.role, m.status]);
    };
    // onFinish runs after the object settles.
    await vi.waitFor(async () => {
      if (args.storage === "store") {
        expect((await statuses()).at(-1)?.[1]).not.toBe("pending");
      } else {
        expect(usage).toHaveLength(1);
      }
    });
    return { statuses: await statuses(), usage, rawResponses };
  },
});

const failedSave = app.action({
  args: {},
  handler: async (ctx) => {
    const agent = new Agent(components.agent, {
      name: "stream-object",
      languageModel: mockModel({
        content: [{ type: "text", text: JSON.stringify({ hello: "world" }) }],
      }),
    });
    const { threadId } = await agent.createThread(ctx, {});
    const failing: ActionCtx = {
      ...ctx,
      runMutation: (async (reference, ...rest) => {
        const [mutationArgs] = rest;
        if ((mutationArgs as { pendingMessageId?: string }).pendingMessageId) {
          throw new Error("object save failed");
        }
        return ctx.runMutation(reference, ...rest);
      }) as ActionCtx["runMutation"],
    };
    const result = await agent.streamObject(
      failing,
      { threadId },
      { prompt: "Go.", schema: z.object({ hello: z.string() }) },
    );
    // The AI SDK closes fullStream once onFinish has returned.
    for await (const _ of result.fullStream) {
      // Drain.
    }
    const { page } = await ctx.runQuery(
      components.agent.messages.listMessagesByThreadId,
      { threadId, order: "asc" },
    );
    return (page as MessageDoc[]).map((m) => [
      m.message?.role,
      m.status,
      m.error ?? null,
    ]);
  },
});

// Like an action that returns as soon as its object rejects.
const modelError = app.action({
  args: {},
  handler: async (ctx) => {
    const agent = new Agent(components.agent, {
      name: "stream-object",
      languageModel: mockModel({
        doStream: async () => {
          throw new Error("Provider returned error");
        },
      }),
    });
    const { threadId } = await agent.createThread(ctx, {});
    const result = await agent.streamObject(
      ctx,
      { threadId },
      { prompt: "Go.", schema: z.object({ hello: z.string() }) },
    );
    const error = await result.object.then(
      () => null,
      (e: Error) => e.message,
    );
    const { page } = await ctx.runQuery(
      components.agent.messages.listMessagesByThreadId,
      { threadId, order: "asc" },
    );
    return {
      error,
      rows: (page as MessageDoc[]).map((m) => [m.message?.role, m.status]),
    };
  },
});

// Like an action that returns as soon as the stream it reads throws.
const midStreamError = app.action({
  args: {
    surface: v.union(
      v.literal("partialObjectStream"),
      v.literal("elementStream"),
      v.literal("textStream"),
      v.literal("fullStream"),
    ),
  },
  handler: async (ctx, { surface }) => {
    const parts: LanguageModelV4StreamPart[] = [
      { type: "stream-start", warnings: [] },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: '{"elements":[' },
      { type: "text-delta", id: "t", delta: '{"hello":"a"},' },
      { type: "text-delta", id: "t", delta: '{"hello":"b"},' },
    ];
    const agent = new Agent(components.agent, {
      name: "stream-object",
      languageModel: mockModel({
        doStream: async () => ({
          stream: new ReadableStream<LanguageModelV4StreamPart>({
            pull(controller) {
              const part = parts.shift();
              if (part) controller.enqueue(part);
              else controller.error(new Error("Provider returned error"));
            },
          }),
        }),
      }),
    });
    const { threadId } = await agent.createThread(ctx, {});
    const result = await agent.streamObject(
      ctx,
      { threadId },
      {
        prompt: "Go.",
        output: "array",
        schema: z.object({ hello: z.string() }),
      },
    );
    let read = 0;
    let error: string | null = null;
    try {
      for await (const _ of result[surface]) {
        read++;
      }
    } catch (e) {
      error = (e as Error).message;
    }
    const { page } = await ctx.runQuery(
      components.agent.messages.listMessagesByThreadId,
      { threadId, order: "asc" },
    );
    return {
      read: read > 0,
      error,
      rows: (page as MessageDoc[]).map((m) => [m.message?.role, m.status]),
    };
  },
});

// Like an action that stops reading a stream, while its model still writes
// or after it finished.
const stopsReading = app.action({
  args: {
    surface: v.union(
      v.literal("partialObjectStream"),
      v.literal("elementStream"),
      v.literal("textStream"),
      v.literal("fullStream"),
    ),
    finishes: v.boolean(),
  },
  handler: async (ctx, { surface, finishes }) => {
    const parts: LanguageModelV4StreamPart[] = [
      { type: "stream-start", warnings: [] },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: '{"elements":[' },
      { type: "text-delta", id: "t", delta: '{"hello":"a"},' },
      { type: "text-delta", id: "t", delta: '{"hello":"b"},' },
    ];
    const agent = new Agent(components.agent, {
      name: "stream-object",
      languageModel: finishes
        ? mockModel({
            content: [
              {
                type: "text",
                text: JSON.stringify({ elements: [{ hello: "a" }] }),
              },
            ],
          })
        : mockModel({
            doStream: async () => ({
              stream: new ReadableStream<LanguageModelV4StreamPart>({
                pull(controller) {
                  const part = parts.shift();
                  if (part) controller.enqueue(part);
                },
              }),
            }),
          }),
    });
    const { threadId } = await agent.createThread(ctx, {});
    const result = await agent.streamObject(
      ctx,
      { threadId },
      {
        prompt: "Go.",
        output: "array",
        schema: z.object({ hello: z.string() }),
      },
    );
    for await (const _ of result[surface]) break;
    const object = await Promise.race([
      result.object.then(
        () => "resolved",
        (e: Error) => e.message,
      ),
      new Promise((resolve) => setTimeout(() => resolve("unsettled"), 1000)),
    ]);
    const { page } = await ctx.runQuery(
      components.agent.messages.listMessagesByThreadId,
      { threadId, order: "asc" },
    );
    return {
      object,
      rows: (page as MessageDoc[]).map((m) => [m.message?.role, m.status]),
    };
  },
});

const { api, createTest } = app.defineModules({
  streamObject: { run, failedSave, modelError, midStreamError, stopsReading },
});

test("a streamed object whose model errors has ended its reply once its object rejects", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  const t = createTest();
  expect(await t.action(api.streamObject.modelError, {})).toEqual({
    error: "Provider returned error",
    rows: [
      ["user", "success"],
      ["assistant", "failed"],
    ],
  });
});

test.each([
  "partialObjectStream",
  "elementStream",
  "textStream",
  "fullStream",
] as const)(
  "a streamed object whose model errors mid-stream has ended its reply once its %s throws",
  async (surface) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const t = createTest();
    expect(
      await t.action(api.streamObject.midStreamError, { surface }),
    ).toEqual({
      read: true,
      error: "Provider returned error",
      rows: [
        ["user", "success"],
        ["assistant", "failed"],
      ],
    });
  },
);

test.each([
  ["partialObjectStream", false],
  ["elementStream", false],
  ["textStream", false],
  ["fullStream", false],
  ["partialObjectStream", true],
  ["fullStream", true],
] as const)(
  "a streamed object whose reader leaves its %s has ended its reply and rejected its object (model finishes: %s)",
  async (surface, finishes) => {
    const t = createTest();
    expect(
      await t.action(api.streamObject.stopsReading, { surface, finishes }),
    ).toEqual({
      object: "The stream was cancelled",
      rows: [
        ["user", "success"],
        ["assistant", "failed"],
      ],
    });
  },
);

test("a streamed object that fails to save fails its pending message", async () => {
  const t = createTest();
  expect(await t.action(api.streamObject.failedSave, {})).toEqual([
    ["user", "success", null],
    ["assistant", "failed", "object save failed"],
  ]);
});

test("a streamed object that fails its schema fails its pending message", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  const t = createTest();
  const r = await t.action(api.streamObject.run, { storage: "store" });
  expect(r.statuses).toEqual([
    ["user", "success"],
    ["assistant", "failed"],
  ]);
});

test.each(["none", "noThread"] as const)(
  "a streamed object that fails its schema still reports its usage without storage (%s)",
  async (storage) => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    const t = createTest();
    const r = await t.action(api.streamObject.run, { storage });
    expect(r.usage).toEqual([13]);
    expect(r.rawResponses).toBe(1);
  },
);
