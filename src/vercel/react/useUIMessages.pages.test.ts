// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { makeFunctionReference } from "convex/server";
import { convexToJson, v, type Value } from "convex/values";
import type { LanguageModelV4Content } from "@ai-sdk/provider";
import { isToolUIPart, stepCountIs } from "ai";
import { z } from "zod/v4";
import { beforeEach, describe, expect, test, vi } from "vitest";
import { app, components, initConvexTest } from "../client/setup.test.js";
import { mockModel } from "../client/mockModel.js";
import { Agent, createTool } from "../index.js";
import { syncStreams } from "../client/streaming.js";
import { listMessages } from "../../client/messages.js";
import { createThread } from "../../client/threads.js";
import { toUIMessages, type UIMessage } from "../UIMessages.js";
import type { MessageStatus } from "../../validators.js";
import { useThreadMessages } from "./useThreadMessages.js";
import { useUIMessages } from "./useUIMessages.js";

// A stand-in for the Convex client backed by the real component: every
// subscription the hooks open is answered by running the app query against
// convex-test, and `sync` is one round trip that re-runs them all. A result
// keeps its identity until its data changes, and every page usePaginatedQuery
// asks for is recorded under its own page key.
const client = {
  t: undefined as unknown as ReturnType<typeof initConvexTest>,
  subscriptions: new Map<string, { name: string; args: any }>(),
  results: new Map<string, { json: string; value: unknown }>(),
  pages: new Map<string, any>(),
};

function subscribe(query: unknown, args: any) {
  const name = (query as Record<symbol, string>)[Symbol.for("functionName")];
  const key = `${name}|${JSON.stringify(convexToJson(args as Value))}`;
  client.subscriptions.set(key, { name, args });
  return client.results.get(key)?.value;
}

vi.mock("convex/react", () => ({
  useConvex: () => ({ logger: console }),
  useQuery: (query: unknown, args: any) =>
    args === "skip" ? undefined : subscribe(query, args),
  useQueries: (queries: Record<string, { query: unknown; args: any }>) => {
    const results = Object.fromEntries(
      Object.entries(queries).map(([pageKey, { query, args }]) => {
        client.pages.set(
          `${pageKey}|${JSON.stringify(convexToJson(args as Value))}`,
          args,
        );
        return [pageKey, subscribe(query, args)];
      }),
    );
    const previous = lastQueriesResults.get(queries);
    if (
      previous &&
      Object.keys(results).length === Object.keys(previous).length &&
      Object.entries(results).every(([key, value]) => previous[key] === value)
    ) {
      return previous;
    }
    lastQueriesResults.set(queries, results);
    return results;
  },
}));

// Like the Convex client, useQueries hands back the same object until one of
// its results changes.
const lastQueriesResults = new WeakMap<object, Record<string, unknown>>();

// The app queries the hooks are pointed at: MessageDoc pages for
// useThreadMessages, and UIMessage pages, converted as listUIMessages does,
// for useUIMessages.
const queries = {
  rows: makeFunctionReference<"query">("chat:listMessages"),
  rowsAllStreams: makeFunctionReference<"query">("chat:listMessagesAllStreams"),
  ui: makeFunctionReference<"query">("chat:listUIMessages"),
  uiWithoutTools: makeFunctionReference<"query">(
    "chat:listUIMessagesWithoutTools",
  ),
  uiSuccessOnly: makeFunctionReference<"query">(
    "chat:listUIMessagesSuccessOnly",
  ),
  uiAllStreams: makeFunctionReference<"query">("chat:listUIMessagesAllStreams"),
  uiWithoutFailedAllStreams: makeFunctionReference<"query">(
    "chat:listUIMessagesWithoutFailedAllStreams",
  ),
};
type Shape = keyof typeof queries;
const withoutFailed: MessageStatus[] = ["success", "pending"];

function runQuery({ name, args }: { name: string; args: any }) {
  return client.t.run(async (ctx) => {
    const listArgs = {
      threadId: args.threadId,
      paginationOpts: args.paginationOpts,
    };
    const paginated = await listMessages(ctx, components.agent, {
      ...listArgs,
      excludeToolMessages: name.includes("WithoutTools"),
      statuses: name.includes("SuccessOnly")
        ? ["success"]
        : name.includes("WithoutFailed")
          ? withoutFailed
          : undefined,
    });
    const streams = await syncStreams(ctx, components.agent, {
      ...args,
      // What docs/streaming.mdx shows for a query that keeps ended streams.
      includeStatuses: name.includes("AllStreams")
        ? ["streaming", "aborted", "finished"]
        : undefined,
    });
    return name.includes("UIMessages")
      ? { ...paginated, page: toUIMessages(paginated.page), streams }
      : { ...paginated, streams };
  });
}

async function sync(rerender: () => void, roundTrips = Infinity) {
  // Results can open new subscriptions, so repeat until the set settles.
  for (
    let size = -1;
    size !== client.subscriptions.size && roundTrips > 0;
    roundTrips--
  ) {
    size = client.subscriptions.size;
    for (const [key, request] of [...client.subscriptions]) {
      const value = await runQuery(request);
      const json = JSON.stringify(convexToJson(value as Value));
      if (client.results.get(key)?.json !== json) {
        client.results.set(key, { json, value });
      }
    }
    act(rerender);
  }
  // Let the streaming hooks finish converting what they received.
  await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
}

// Pages fetched for new rows, as opposed to re-reads that pin or split a page
// already loaded.
function pagesLoaded() {
  return [...client.pages.values()].filter(
    (args) =>
      !args.paginationOpts.endCursor && args.paginationOpts.numItems > 0,
  ).length;
}

let threadId: string;

beforeEach(async () => {
  client.t = initConvexTest();
  client.subscriptions.clear();
  client.results.clear();
  client.pages.clear();
  threadId = await client.t.run((ctx) =>
    createThread(ctx, components.agent, { userId: "u" }),
  );
});

const addMessages = (args: {
  messages: unknown[];
  promptMessageId?: string;
  pendingMessageId?: string;
  finishStreamId?: string;
  createStream?: { format: "UIMessageChunk" };
}) =>
  client.t.run((ctx) =>
    ctx.runMutation(components.agent.messages.addMessages, {
      threadId,
      ...(args as { messages: [] }),
    }),
  );

async function createStream(order: number, stepOrder: number) {
  const streamId = await client.t.run((ctx) =>
    ctx.runMutation(components.agent.streams.create, {
      threadId,
      order,
      stepOrder,
      format: "UIMessageChunk",
    }),
  );
  let cursor = 0;
  return {
    streamId,
    write: (parts: unknown[]) =>
      client.t.run((ctx) =>
        ctx.runMutation(components.agent.streams.addDelta, {
          streamId,
          start: cursor,
          end: ++cursor,
          parts,
        }),
      ),
  };
}

const toolCallFor = (toolCallId: string) => ({
  role: "assistant",
  content: [
    { type: "text", text: "checking" },
    {
      type: "tool-call",
      toolCallId,
      toolName: "weather",
      input: { city: "NYC" },
    },
  ],
});
const toolResultFor = (toolCallId: string) => ({
  role: "tool",
  content: [
    {
      type: "tool-result",
      toolCallId,
      toolName: "weather",
      output: { type: "text", value: "72F" },
    },
  ],
});
const toolCall = toolCallFor("c1");
const toolResult = toolResultFor("c1");

async function seedEarlierExchange() {
  await addMessages({
    messages: [
      { message: { role: "user", content: "hi" } },
      { message: { role: "assistant", content: "hello" } },
    ],
  });
}

async function seedToolLoop() {
  return addMessages({
    messages: [
      { message: { role: "user", content: "what is the weather" } },
      { message: toolCall },
      { message: toolResult },
      { message: { role: "assistant", content: "It is 72F" } },
    ],
  });
}

const earlierExchange = [
  { role: "user", status: "success", parts: ["hi"] },
  { role: "assistant", status: "success", parts: ["hello"] },
];
const prompt = {
  role: "user",
  status: "success",
  parts: ["what is the weather"],
};
const streamingAnswer = {
  role: "assistant",
  status: "streaming",
  parts: ["checking", 'tool-weather {"city":"NYC"} -> 72F', "It is"],
};
const finishedAnswer = {
  role: "assistant",
  status: "success",
  parts: ["checking", 'tool-weather {"city":"NYC"} -> 72F', "It is 72F"],
};

// The rows and deltas streamText writes for a tool loop of `toolSteps`
// steps, stopped partway through the final text step.
async function startToolLoopGeneration(toolSteps = 1) {
  const started = await addMessages({
    messages: [
      { message: { role: "user", content: "what is the weather" } },
      { message: { role: "assistant", content: [] }, status: "pending" },
    ],
  });
  const promptDoc = started.messages[0];
  let pending = started.messages[1];
  const stream = await createStream(pending.order, pending.stepOrder);
  await stream.write([{ type: "start" }]);
  for (let i = 1; i <= toolSteps; i++) {
    await stream.write([
      { type: "start-step" },
      { type: "text-start", id: `t${i}` },
      { type: "text-delta", id: `t${i}`, delta: "checking" },
      { type: "text-end", id: `t${i}` },
      {
        type: "tool-input-available",
        toolCallId: `c${i}`,
        toolName: "weather",
        input: { city: "NYC" },
      },
      { type: "tool-output-available", toolCallId: `c${i}`, output: "72F" },
      { type: "finish-step" },
    ]);
    const step = await addMessages({
      promptMessageId: promptDoc._id,
      pendingMessageId: pending._id,
      messages: [
        { message: toolCallFor(`c${i}`) },
        { message: toolResultFor(`c${i}`) },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    pending = step.messages.at(-1)!;
  }
  await stream.write([
    { type: "start-step" },
    { type: "text-start", id: "answer" },
    { type: "text-delta", id: "answer", delta: "It is" },
  ]);
  return {
    finish: async () => {
      await stream.write([
        { type: "text-delta", id: "answer", delta: " 72F" },
        { type: "text-end", id: "answer" },
        { type: "finish-step" },
        { type: "finish" },
      ]);
      await addMessages({
        promptMessageId: promptDoc._id,
        pendingMessageId: pending._id,
        finishStreamId: stream.streamId,
        messages: [{ message: { role: "assistant", content: "It is 72F" } }],
      });
    },
  };
}

function summarize(messages: UIMessage[]) {
  return messages.map((m) => ({
    role: m.role,
    status: m.status,
    parts: m.parts.flatMap((p: any) =>
      p.type === "text"
        ? [p.text]
        : p.type.startsWith("tool-")
          ? [`${p.type} ${JSON.stringify(p.input)} -> ${p.output}`]
          : p.type.startsWith("source-")
            ? [`${p.type} ${p.sourceId}`]
            : [],
    ),
  }));
}

function renderUIMessages(shape: Shape, initialNumItems: number) {
  const hook = renderHook(() =>
    useUIMessages(queries[shape] as never, { threadId } as never, {
      initialNumItems,
      stream: true as never,
      statuses: shape.includes("WithoutFailed") ? withoutFailed : undefined,
    }),
  );
  return {
    sync: (roundTrips?: number) => sync(hook.rerender, roundTrips),
    results: () => hook.result.current.results as UIMessage[],
    messages: () => summarize(hook.result.current.results as UIMessage[]),
    status: () => hook.result.current.status,
    loadMore: (n: number) => act(() => hook.result.current.loadMore(n)),
  };
}

// A reply streaming its first step, as streamText leaves it while a tool runs.
async function startReply(parts: unknown[]) {
  const started = await client.t.run((ctx) =>
    ctx.runMutation(components.agent.messages.addMessages, {
      threadId,
      messages: [
        { message: { role: "user", content: "what is the weather" } },
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
      createStream: { format: "UIMessageChunk" },
    }),
  );
  const [promptDoc, pending] = started.messages;
  const streamId = started.streamId!;
  await client.t.run((ctx) =>
    ctx.runMutation(components.agent.streams.addDelta, {
      streamId,
      start: 0,
      end: 1,
      parts: [{ type: "start" }, { type: "start-step" }, ...parts],
    }),
  );
  const stop = (by: "order" | "streamId" = "order") =>
    client.t.run((ctx) =>
      by === "order"
        ? ctx.runMutation(components.agent.streams.abortByOrder, {
            threadId,
            order: pending.order,
            reason: "Stopped",
          })
        : ctx.runMutation(components.agent.streams.abort, {
            streamId,
            reason: "Stopped",
          }),
    );
  return { promptDoc, pending, streamId, stop };
}

const checking = [
  { type: "text-start", id: "t1" },
  { type: "text-delta", id: "t1", delta: "checking" },
];
const callingWeather = [
  ...checking,
  { type: "text-end", id: "t1" },
  {
    type: "tool-input-available",
    toolCallId: "c1",
    toolName: "weather",
    input: { city: "NYC" },
  },
];

describe("useUIMessages when a stream ends", () => {
  test.each(["order", "streamId"] as const)(
    "a stop by %s while a tool runs keeps what the reply streamed",
    async (by) => {
      const { stop } = await startReply(callingWeather);
      const ui = renderUIMessages("ui", 10);
      await ui.sync();
      await stop(by);
      const stopped = [
        prompt,
        {
          role: "assistant",
          status: "failed",
          parts: ["checking", 'tool-weather {"city":"NYC"} -> undefined'],
        },
      ];
      await ui.sync();
      expect(ui.messages()).toEqual(stopped);
      await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
      await client.t.finishInProgressScheduledFunctions();
      await ui.sync();
      expect(ui.messages()).toEqual(stopped);
    },
  );

  test("a stream stopped with no further delta stops showing as streaming", async () => {
    const { stop } = await startReply(checking);
    const ui = renderUIMessages("uiAllStreams", 10);
    await ui.sync();
    expect(ui.messages().at(-1)?.status).toBe("streaming");
    await stop();
    const stopped = [
      prompt,
      { role: "assistant", status: "failed", parts: ["checking"] },
    ];
    await ui.sync();
    expect(ui.messages()).toEqual(stopped);
    await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
    await client.t.finishInProgressScheduledFunctions();
    await ui.sync();
    expect(ui.messages()).toEqual(stopped);
  });

  test("a stream finished with no further delta gives way to its saved message", async () => {
    const { promptDoc, pending, streamId } = await startReply(checking);
    const ui = renderUIMessages("uiAllStreams", 10);
    await ui.sync();
    await addMessages({
      promptMessageId: promptDoc._id,
      pendingMessageId: pending._id,
      finishStreamId: streamId,
      messages: [{ message: { role: "assistant", content: "It is 72F" } }],
    });
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { role: "assistant", status: "success", parts: ["It is 72F"] },
    ]);
  });

  test("a reply its save failed stays shown by its stream to a query that leaves out failed messages", async () => {
    const { promptDoc, pending, streamId } = await startReply(checking);
    const ui = renderUIMessages("uiWithoutFailedAllStreams", 10);
    await ui.sync();
    await addMessages({
      promptMessageId: promptDoc._id,
      pendingMessageId: pending._id,
      finishStreamId: streamId,
      messages: [
        {
          message: { role: "assistant", content: "checking" },
          status: "failed",
          error: "The model failed",
        },
      ],
    });
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { role: "assistant", status: "failed", parts: ["checking"] },
    ]);
  });

  test("a saved stream left out by the statuses comes back when they change back", async () => {
    const { promptDoc, pending, streamId } = await startReply(checking);
    await addMessages({
      promptMessageId: promptDoc._id,
      pendingMessageId: pending._id,
      finishStreamId: streamId,
      messages: [
        {
          message: { role: "assistant", content: "checking" },
          status: "failed",
          error: "The model failed",
        },
      ],
    });
    const hook = renderHook(
      ({ statuses }: { statuses?: MessageStatus[] }) =>
        useUIMessages(
          queries.uiWithoutFailedAllStreams as never,
          { threadId } as never,
          { initialNumItems: 10, stream: true as never, statuses },
        ),
      {
        initialProps: { statuses: withoutFailed } as {
          statuses?: MessageStatus[];
        },
      },
    );
    const show = async (statuses?: MessageStatus[]) => {
      await sync(() => hook.rerender({ statuses }));
      return summarize(hook.result.current.results as UIMessage[]);
    };
    const stopped = [
      prompt,
      { role: "assistant", status: "failed", parts: ["checking"] },
    ];
    expect(await show(withoutFailed)).toEqual(stopped);
    expect(await show(undefined)).toEqual([prompt]);
    expect(await show(withoutFailed)).toEqual(stopped);
  });

  test("a later generation's reply saved with citations it didn't stream shows once", async () => {
    const generation = await startLaterGeneration();
    const ui = renderUIMessages("uiAllStreams", 10);
    await ui.sync();
    await generation.finish({
      saved: {
        sources: [
          { type: "source", sourceType: "url", id: "s1", url: "https://a.b" },
        ],
      },
    });
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { ...finishedAnswer, parts: [...finishedAnswer.parts, "source-url s1"] },
    ]);
  });

  test("a later generation's reply that streamed a data part its save leaves out shows once", async () => {
    const generation = await startLaterGeneration();
    const ui = renderUIMessages("uiAllStreams", 10);
    await ui.sync();
    await generation.finish({
      streamed: [{ type: "data-weather", data: { city: "NYC" } }],
    });
    await ui.sync();
    expect(ui.messages()).toEqual([prompt, finishedAnswer]);
  });

  test("a finished stream no save holds shows beside an earlier step's same text", async () => {
    const saved = await addMessages({
      messages: [
        { message: { role: "user", content: "what is the weather" } },
        { message: { role: "assistant", content: "OK" } },
      ],
    });
    const stream = await createStream(saved.messages[1].order, 2);
    await stream.write([
      { type: "start" },
      { type: "start-step" },
      { type: "text-start", id: "t1" },
      { type: "text-delta", id: "t1", delta: "OK" },
      { type: "text-end", id: "t1" },
      { type: "finish-step" },
      { type: "finish" },
    ]);
    await client.t.run((ctx) =>
      ctx.runMutation(components.agent.streams.finish, {
        streamId: stream.streamId,
      }),
    );
    const ui = renderUIMessages("uiAllStreams", 10);
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { role: "assistant", status: "success", parts: ["OK", "OK"] },
    ]);
  });
});

// A tool loop's first generation saved, and a second one at its order, like
// one continuing after the tool, streaming its answer from the next step.
async function startLaterGeneration() {
  const loop = await addMessages({
    messages: [
      { message: { role: "user", content: "what is the weather" } },
      { message: toolCall },
      { message: toolResult },
    ],
  });
  const promptDoc = loop.messages[0];
  const started = await addMessages({
    promptMessageId: promptDoc._id,
    messages: [
      { message: { role: "assistant", content: [] }, status: "pending" },
    ],
    createStream: { format: "UIMessageChunk" },
  });
  const pending = started.messages[0];
  const streamId = started.streamId!;
  return {
    finish: async ({
      streamed = [],
      saved = {},
    }: { streamed?: unknown[]; saved?: object } = {}) => {
      await client.t.run((ctx) =>
        ctx.runMutation(components.agent.streams.addDelta, {
          streamId,
          start: 0,
          end: 1,
          parts: [
            { type: "start" },
            { type: "start-step" },
            { type: "text-start", id: "t1" },
            { type: "text-delta", id: "t1", delta: "It is 72F" },
            { type: "text-end", id: "t1" },
            ...streamed,
            { type: "finish-step" },
            { type: "finish" },
          ],
        }),
      );
      await addMessages({
        promptMessageId: promptDoc._id,
        pendingMessageId: pending._id,
        finishStreamId: streamId,
        messages: [
          {
            message: { role: "assistant", content: "It is 72F" },
            ...saved,
          },
        ],
      });
    },
  };
}

describe("hook work across renders", () => {
  test("switching the query with the same args starts completion over", async () => {
    await seedEarlierExchange();
    await seedToolLoop();
    const hook = renderHook(
      ({ shape }: { shape: Shape }) =>
        useUIMessages(queries[shape] as never, { threadId } as never, {
          initialNumItems: 3,
        }),
      { initialProps: { shape: "uiWithoutTools" as Shape } },
    );
    const withoutTools = [
      ...earlierExchange,
      prompt,
      { role: "assistant", status: "success", parts: ["It is 72F"] },
    ];
    await sync(() => hook.rerender({ shape: "uiWithoutTools" }));
    expect(summarize(hook.result.current.results as UIMessage[])).toEqual(
      withoutTools,
    );
    await sync(() => hook.rerender({ shape: "ui" }));
    expect(summarize(hook.result.current.results as UIMessage[])).toEqual([
      prompt,
      finishedAnswer,
    ]);

    // The first query's pages are still loaded, so they come back at once.
    await sync(() => hook.rerender({ shape: "uiWithoutTools" }));
    expect(summarize(hook.result.current.results as UIMessage[])).toEqual(
      withoutTools,
    );
  });

  test("useThreadMessages keeps its results while nothing changed", async () => {
    await seedEarlierExchange();
    await seedToolLoop();
    const hook = renderHook(() =>
      useThreadMessages(queries.rows as never, { threadId } as never, {
        initialNumItems: 10,
        stream: true as never,
      }),
    );
    await sync(hook.rerender);
    const before = hook.result.current.results;
    act(() => hook.rerender());
    expect(hook.result.current.results).toBe(before);
  });
});

describe("useUIMessages when a page ends inside an order", () => {
  test("a finished tool loop split by the first page renders whole", async () => {
    await seedEarlierExchange();
    await seedToolLoop();
    const ui = renderUIMessages("ui", 2);
    await ui.sync();
    expect(ui.messages()).toEqual([prompt, finishedAnswer]);
    expect(ui.status()).toBe("CanLoadMore");
  });

  test("a streaming generation keeps its prompt, earlier steps and status", async () => {
    await seedEarlierExchange();
    const generation = await startToolLoopGeneration();
    const ui = renderUIMessages("ui", 2);
    await ui.sync();
    expect(ui.messages()).toEqual([prompt, streamingAnswer]);

    await generation.finish();
    await ui.sync();
    expect(ui.messages()).toEqual([prompt, finishedAnswer]);
  });

  test("a streaming generation's saved steps stay shown until its stream's text arrives", async () => {
    await startToolLoopGeneration();
    const ui = renderUIMessages("ui", 10);
    const savedSteps = {
      ...streamingAnswer,
      status: "pending",
      parts: streamingAnswer.parts.slice(0, 2),
    };
    for (const shown of [savedSteps, savedSteps, streamingAnswer]) {
      await ui.sync(1);
      expect(ui.messages()).toEqual([prompt, shown]);
    }
  });

  test("a generation longer than many pages streams with its prompt", async () => {
    const started = await addMessages({
      messages: [
        { message: { role: "user", content: "what is the weather" } },
        ...Array.from({ length: 250 }, (_, i) => ({
          message: { role: "assistant", content: `step ${i}` },
        })),
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    // streamText keeps one stream for all steps of a call, starting at its
    // first step, so the saved steps here are steps of the streaming call.
    const stream = await createStream(started.messages[0].order, 1);
    await stream.write([
      { type: "start" },
      { type: "start-step" },
      { type: "text-start", id: "t1" },
      { type: "text-delta", id: "t1", delta: "streaming" },
    ]);
    const ui = renderUIMessages("ui", 1);
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { role: "assistant", status: "streaming", parts: ["streaming"] },
    ]);
  }, 60_000);

  test("rows read past a deleted prompt are hidden until asked for", async () => {
    await seedEarlierExchange();
    const loop = await seedToolLoop();
    await client.t.run((ctx) =>
      ctx.runMutation(components.agent.messages.deleteByIds, {
        messageIds: [loop.messages[0]._id],
      }),
    );
    const ui = renderUIMessages("ui", 2);
    await ui.sync();
    expect(ui.messages()).toEqual([finishedAnswer]);
    expect(ui.status()).toBe("CanLoadMore");
    expect(pagesLoaded()).toBe(2);

    ui.loadMore(2);
    await ui.sync();
    expect(ui.messages()).toEqual([...earlierExchange, finishedAnswer]);
  });

  test("a first page that slides onto a new generation completes it", async () => {
    await seedEarlierExchange();
    const ui = renderUIMessages("ui", 2);
    await ui.sync();
    expect(ui.messages()).toEqual(earlierExchange);

    await startToolLoopGeneration();
    await ui.sync();
    expect(ui.messages()).toEqual([prompt, streamingAnswer]);
  });

  test("a pinned page split inside the streaming order renders the same", async () => {
    await seedEarlierExchange();
    const ui = renderUIMessages("ui", 2);
    await ui.sync();
    ui.loadMore(2);
    await ui.sync();
    expect(ui.status()).toBe("Exhausted");

    // The page grows to eight rows and usePaginatedQuery splits it after
    // the fourth, between the tool steps of the streaming order.
    await startToolLoopGeneration(2);
    await ui.sync();
    expect(ui.messages()).toEqual([
      ...earlierExchange,
      prompt,
      {
        ...streamingAnswer,
        parts: [
          "checking",
          'tool-weather {"city":"NYC"} -> 72F',
          "checking",
          'tool-weather {"city":"NYC"} -> 72F',
          "It is",
        ],
      },
    ]);
  });
});

// A generation retried in the same order while the first attempt's stream is
// still listed as streaming.
async function startRetriedGeneration() {
  const started = await addMessages({
    messages: [
      { message: { role: "user", content: "what is the weather" } },
      { message: { role: "assistant", content: [] }, status: "pending" },
    ],
  });
  const [promptDoc, firstPending] = started.messages;
  const first = await createStream(firstPending.order, firstPending.stepOrder);
  await first.write([
    { type: "start" },
    { type: "start-step" },
    { type: "text-start", id: "t1" },
    { type: "text-delta", id: "t1", delta: "first try" },
  ]);
  const retried = await addMessages({
    promptMessageId: promptDoc._id,
    messages: [
      { message: { role: "assistant", content: [] }, status: "pending" },
    ],
  });
  const second = await createStream(
    retried.messages[0].order,
    retried.messages[0].stepOrder,
  );
  await second.write([
    { type: "start" },
    { type: "start-step" },
    { type: "text-start", id: "t1" },
    { type: "text-delta", id: "t1", delta: "second try" },
  ]);
}

describe("useUIMessages streams resolved by order", () => {
  test("a success-only query keeps the live stream of a multi-step generation", async () => {
    await seedEarlierExchange();
    await startToolLoopGeneration();
    const ui = renderUIMessages("uiSuccessOnly", 10);
    await ui.sync();
    expect(ui.messages()).toEqual([
      ...earlierExchange,
      prompt,
      streamingAnswer,
    ]);
  });

  test("of two live streams for an order only the retry is shown", async () => {
    await startRetriedGeneration();
    const ui = renderUIMessages("ui", 10);
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { role: "assistant", status: "streaming", parts: ["second try"] },
    ]);
  });
});

describe("useUIMessages when a reply is retried at its prompt", () => {
  test.each([
    ["ui", "text", checking, ["checking"]],
    ["uiAllStreams", "text", checking, ["checking"]],
    [
      "ui",
      "a tool call",
      callingWeather,
      ["checking", 'tool-weather {"city":"NYC"} -> undefined'],
    ],
  ] as const)(
    "the failed attempt and the retry show apart, as toUIMessages shows them (%s, %s)",
    async (shape, _, firstParts, failedParts) => {
      const { promptDoc } = await startReply(firstParts);
      const ui = renderUIMessages(shape, 10);
      await ui.sync();
      const retried = await client.t.run((ctx) =>
        ctx.runMutation(components.agent.messages.addMessages, {
          threadId,
          promptMessageId: promptDoc._id,
          failPendingSteps: true,
          messages: [
            { message: { role: "assistant", content: [] }, status: "pending" },
          ],
          createStream: { format: "UIMessageChunk" },
        }),
      );
      await client.t.run((ctx) =>
        ctx.runMutation(components.agent.streams.addDelta, {
          streamId: retried.streamId!,
          start: 0,
          end: 1,
          parts: [
            { type: "start" },
            { type: "start-step" },
            { type: "text-start", id: "t1" },
            { type: "text-delta", id: "t1", delta: "second try" },
          ],
        }),
      );
      await act(() => new Promise((resolve) => setTimeout(resolve, 0)));
      await client.t.finishInProgressScheduledFunctions();
      await ui.sync();
      const failed = {
        role: "assistant",
        status: "failed",
        parts: failedParts,
      };
      expect(ui.messages()).toEqual([
        prompt,
        failed,
        { role: "assistant", status: "streaming", parts: ["second try"] },
      ]);
      await addMessages({
        promptMessageId: promptDoc._id,
        pendingMessageId: retried.messages[0]._id,
        finishStreamId: retried.streamId!,
        messages: [{ message: { role: "assistant", content: "second try" } }],
      });
      await ui.sync();
      const answered = [
        prompt,
        failed,
        { role: "assistant", status: "success", parts: ["second try"] },
      ];
      expect(ui.messages()).toEqual(answered);
      const rows = await client.t.run((ctx) =>
        listMessages(ctx, components.agent, {
          threadId,
          paginationOpts: { cursor: null, numItems: 10 },
        }),
      );
      expect(summarize(toUIMessages(rows.page))).toEqual(answered);
    },
  );

  test.each([1, 10])(
    "a retry that reuses the failed call's id shows apart (page of %i)",
    async (pageSize) => {
      const callOnly = { role: "assistant", content: [toolCall.content[1]] };
      await addMessages({
        messages: [
          { message: { role: "user", content: "what is the weather" } },
          { message: callOnly, status: "failed", error: "provider failed" },
          { message: callOnly },
          { message: toolResult },
          { message: { role: "assistant", content: "It is 72F" } },
        ],
      });
      const ui = renderUIMessages("ui", pageSize);
      await ui.sync();
      for (let i = 0; i < 5; i++) {
        await ui.loadMore(pageSize);
        await ui.sync();
      }
      expect(ui.messages()).toEqual([
        prompt,
        {
          role: "assistant",
          status: "failed",
          parts: ['tool-weather {"city":"NYC"} -> undefined'],
        },
        {
          role: "assistant",
          status: "success",
          parts: ['tool-weather {"city":"NYC"} -> 72F', "It is 72F"],
        },
      ]);
    },
  );

  test("a failed tool step split by a page keeps its result, apart from the retry", async () => {
    await addMessages({
      messages: [
        { message: { role: "user", content: "what is the weather" } },
        { message: toolCall, status: "failed", error: "provider failed" },
        { message: toolResult, status: "failed", error: "provider failed" },
        { message: { role: "assistant", content: "It is 72F" } },
      ],
    });
    const ui = renderUIMessages("ui", 2);
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      {
        role: "assistant",
        status: "failed",
        parts: ["checking", 'tool-weather {"city":"NYC"} -> 72F'],
      },
      { role: "assistant", status: "success", parts: ["It is 72F"] },
    ]);
  });
});

describe("useUIMessages tool parts across pages", () => {
  test("a tool call between two texts keeps its place across pages", async () => {
    await seedEarlierExchange();
    await addMessages({
      messages: [
        { message: { role: "user", content: "what is the weather" } },
        {
          message: {
            ...toolCall,
            content: [...toolCall.content, { type: "text", text: "then" }],
          },
        },
        { message: toolResult },
        { message: { role: "assistant", content: "It is 72F" } },
      ],
    });
    const ui = renderUIMessages("ui", 2);
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      {
        ...finishedAnswer,
        parts: [
          "checking",
          'tool-weather {"city":"NYC"} -> 72F',
          "then",
          "It is 72F",
        ],
      },
    ]);
  });
});

describe("useUIMessages over a filtered query", () => {
  test("completing a boundary order stops at the order the user asked for", async () => {
    for (let i = 0; i < 5; i++) {
      await seedToolLoop();
    }
    const ui = renderUIMessages("uiWithoutTools", 1);
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { role: "assistant", status: "success", parts: ["It is 72F"] },
    ]);
    expect(pagesLoaded()).toBe(2);

    // The rows read past the boundary are already loaded.
    ui.loadMore(1);
    await ui.sync();
    expect(ui.messages()).toEqual([
      prompt,
      { role: "assistant", status: "success", parts: ["It is 72F"] },
      prompt,
      { role: "assistant", status: "success", parts: ["It is 72F"] },
    ]);
    expect(pagesLoaded()).toBe(2);
  });
});

describe("useUIMessages over pages the byte cap splits", () => {
  test("emptying the older half of a split page leaves the rest to load", async () => {
    const ids: string[] = [];
    for (let i = 0; i < 12; i++) {
      const { messages } = await addMessages({
        messages: [
          { message: { role: "user", content: `${i} ${"x".repeat(800_000)}` } },
        ],
      });
      ids.push(messages[0]._id);
    }
    const ui = renderUIMessages("ui", 50);
    const listed = () =>
      ui.results().map((m) => Number(m.text.split(" ", 1)[0]));
    await ui.sync();
    expect(listed()).toEqual([6, 7, 8, 9, 10, 11]);

    await client.t.run((ctx) =>
      ctx.runMutation(components.agent.messages.deleteByIds, {
        messageIds: ids.slice(6, 11),
      }),
    );
    await ui.sync();
    while (ui.status() === "CanLoadMore") {
      ui.loadMore(50);
      await ui.sync();
    }
    expect(listed()).toEqual([0, 1, 2, 3, 4, 5, 11]);
  });
});

describe("useThreadMessages when the first page ends inside an order", () => {
  function renderThreadMessages(
    initialNumItems: number,
    shape: Shape = "rows",
  ) {
    const hook = renderHook(() =>
      useThreadMessages(queries[shape] as never, { threadId } as never, {
        initialNumItems,
        stream: true as never,
      }),
    );
    return {
      sync: (roundTrips?: number) => sync(hook.rerender, roundTrips),
      rerender: () => act(() => hook.rerender()),
      rows: () =>
        hook.result.current.results.map(
          (m: any) =>
            `${m.order}/${m.stepOrder} ${m.status}${m.streaming ? " streaming" : ""}${m.text ? ` ${m.text}` : ""}`,
        ),
    };
  }

  test("a streaming generation's saved steps stay shown until its stream's text arrives", async () => {
    await startToolLoopGeneration();
    const thread = renderThreadMessages(10);
    for (let trip = 0; trip < 2; trip++) {
      await thread.sync(1);
      expect(thread.rows()).toEqual([
        "0/0 success what is the weather",
        "0/1 success checking",
        "0/2 success",
        "0/3 pending",
      ]);
    }
    await thread.sync();
    expect(thread.rows().at(-1)).toBe("0/3 pending streaming It is");
  });

  test("a saved step stays shown while its stream has only a step-start", async () => {
    const { messages } = await addMessages({
      messages: [
        { message: { role: "user", content: "what is the weather" } },
        { message: { role: "assistant", content: "checking" } },
      ],
    });
    const stream = await createStream(messages[1].order, messages[1].stepOrder);
    await stream.write([{ type: "start" }, { type: "start-step" }]);
    const thread = renderThreadMessages(10);
    await thread.sync();
    expect(thread.rows()).toEqual([
      "0/0 success what is the weather",
      "0/1 success checking",
    ]);
  });

  test("a retry's stream with only a step-start hides the stopped stream at its step", async () => {
    const { pending } = await startReply([]);
    // Created second for its greater id, which wins between two ended streams.
    const stopped = await createStream(pending.order, pending.stepOrder);
    await stopped.write([{ type: "start" }, ...checking]);
    await client.t.run((ctx) =>
      ctx.runMutation(components.agent.streams.abort, {
        streamId: stopped.streamId,
        reason: "Stopped",
      }),
    );
    const thread = renderThreadMessages(10, "rowsAllStreams");
    await thread.sync();
    expect(thread.rows()).toEqual(["0/0 success what is the weather"]);
  });

  test("switching threads never applies one thread's stream to another's rows", async () => {
    const threadB = threadId;
    await seedToolLoop();
    await startToolLoopGeneration();
    const threadA = await client.t.run((ctx) =>
      createThread(ctx, components.agent, { userId: "u" }),
    );
    threadId = threadA;
    await startToolLoopGeneration();

    threadId = threadB;
    const thread = renderThreadMessages(10);
    await thread.sync();
    threadId = threadA;
    await thread.sync();
    expect(thread.rows().at(-1)).toBe("0/3 pending streaming It is");

    // Thread B's own stream is listed but not yet converted on this render.
    threadId = threadB;
    thread.rerender();
    expect(thread.rows().filter((row) => row.startsWith("0/"))).toEqual([
      "0/0 success what is the weather",
      "0/1 success checking",
      "0/2 success",
      "0/3 success It is 72F",
    ]);
  });

  test("the page holds every row of the order", async () => {
    await seedEarlierExchange();
    await seedToolLoop();
    const thread = renderThreadMessages(2);
    await thread.sync();
    expect(thread.rows()).toEqual([
      "1/0 success what is the weather",
      "1/1 success checking",
      "1/2 success",
      "1/3 success It is 72F",
    ]);
  });
});

describe("useThreadMessages over a stream with sources", () => {
  test("toUIMessages of its results shows each source once", async () => {
    await startReply([
      { type: "source-url", sourceId: "s1", url: "https://example.com" },
      ...callingWeather,
      { type: "tool-output-available", toolCallId: "c1", output: "72F" },
      { type: "finish-step" },
      { type: "start-step" },
      { type: "text-start", id: "t2" },
      { type: "text-delta", id: "t2", delta: "It is" },
    ]);
    const hook = renderHook(() =>
      useThreadMessages(queries.rows as never, { threadId } as never, {
        initialNumItems: 10,
        stream: true as never,
      }),
    );
    await sync(hook.rerender);
    const ui = toUIMessages(hook.result.current.results as never);
    expect(summarize(ui).at(-1)?.parts).toEqual([
      "checking",
      'tool-weather {"city":"NYC"} -> 72F',
      "source-url s1",
      "It is",
    ]);
  });
});

const deleteFile = createTool({
  description: "Delete a file",
  inputSchema: z.object({ filename: z.string() }),
  needsApproval: () => true,
  execute: async (_ctx, input) => `Deleted: ${input.filename}`,
});
const approvalAgent = (steps: LanguageModelV4Content[][]) =>
  new Agent(components.agent, {
    name: "approver",
    instructions: "Delete what you are asked to.",
    tools: { deleteFile },
    languageModel: mockModel({ contentSteps: steps }),
    stopWhen: stepCountIs(5),
  });
const approvalApp = app.defineModules({
  approvals: {
    ask: app.action({
      args: { threadId: v.string() },
      handler: async (ctx, { threadId }) => {
        await approvalAgent([
          [
            {
              type: "tool-call",
              toolCallId: "tc1",
              toolName: "deleteFile",
              input: JSON.stringify({ filename: "a.txt" }),
            },
          ],
        ]).generateText(ctx, { threadId }, { prompt: "delete a.txt" });
      },
    }),
    decide: app.mutation({
      args: {
        threadId: v.string(),
        approvalId: v.string(),
        approved: v.boolean(),
      },
      handler: (ctx, { threadId, approvalId, approved }) =>
        approved
          ? approvalAgent([]).approveToolCall(ctx, { threadId, approvalId })
          : approvalAgent([]).denyToolCall(ctx, {
              threadId,
              approvalId,
              reason: "no",
            }),
    }),
    resume: app.action({
      args: { threadId: v.string(), promptMessageId: v.string() },
      handler: async (ctx, { threadId, promptMessageId }) => {
        await approvalAgent([[{ type: "text", text: "Answer." }]]).generateText(
          ctx,
          { threadId },
          { promptMessageId },
        );
      },
    }),
  },
});

describe("useUIMessages after a reload, when a page splits a decision from its approval request", () => {
  test.each([
    [true, false],
    [false, false],
    [true, true],
    [false, true],
  ])(
    "approved=%s, continued=%s shows what toUIMessages of every row shows, at every page size",
    async (approved, continued) => {
      client.t = approvalApp.createTest() as never;
      threadId = await client.t.run((ctx) =>
        createThread(ctx, components.agent, { userId: "u" }),
      );
      await client.t.action(approvalApp.api.approvals.ask, { threadId });
      const allRows = () =>
        client.t.run(async (ctx) => {
          const { page } = await listMessages(ctx, components.agent, {
            threadId,
            paginationOpts: { cursor: null, numItems: 100 },
          });
          return page;
        });
      const approvalId = (await allRows())
        .flatMap(({ message }) =>
          message?.role === "assistant" && Array.isArray(message.content)
            ? message.content
            : [],
        )
        .flatMap((p) =>
          p.type === "tool-approval-request" ? [p.approvalId] : [],
        )[0];
      const { messageId } = await client.t.mutation(
        approvalApp.api.approvals.decide,
        { threadId, approvalId, approved },
      );
      if (continued) {
        await client.t.action(approvalApp.api.approvals.resume, {
          threadId,
          promptMessageId: messageId,
        });
      }
      for (let i = 0; i < 4; i++) {
        await addMessages({
          messages: [
            { message: { role: "user", content: `q${i}` } },
            { message: { role: "assistant", content: `a${i}` } },
          ],
        });
      }
      const expected = toUIMessages(await allRows()).map(withToolStates);
      expect(
        expected.flatMap((m) => m.parts).filter((p) => p.startsWith("tool-")),
      ).toEqual([
        `tool-deleteFile ${approved ? (continued ? "output-available" : "approval-responded") : "output-denied"}`,
      ]);
      const shown: Record<number, unknown> = {};
      for (const pageSize of [1, 2, 3, 4, 5, 10]) {
        client.subscriptions.clear();
        client.results.clear();
        const ui = renderUIMessages("ui", pageSize);
        await ui.sync();
        while (ui.status() === "CanLoadMore") {
          await ui.loadMore(pageSize);
          await ui.sync();
        }
        shown[pageSize] = ui.results().map(withToolStates);
      }
      expect(shown).toEqual({
        1: expected,
        2: expected,
        3: expected,
        4: expected,
        5: expected,
        10: expected,
      });
    },
  );
});

function withToolStates(message: UIMessage) {
  return {
    role: message.role,
    status: message.status,
    parts: message.parts.flatMap((p) =>
      p.type === "text"
        ? [p.text]
        : isToolUIPart(p)
          ? [`${p.type} ${p.state}`]
          : [],
    ),
  };
}
