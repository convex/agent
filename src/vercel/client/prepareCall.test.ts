import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { v } from "convex/values";
import {
  defineSchema,
  defineTable,
  makeFunctionReference,
  type FunctionReference,
} from "convex/server";
import { defineTestApp } from "convex-test";
import type {
  LanguageModelV4Prompt,
  LanguageModelV4StreamPart,
} from "@ai-sdk/provider";
import { stepCountIs, tool, type ToolSet } from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  replayedToolApproval,
  replayOnlyTools,
  type ToolCtx,
} from "./createTool.js";
import { replayPlan, type GenerationState, type Resume } from "./durable.js";
import {
  Agent,
  createThread,
  createTool,
  mockModel,
  type GenerateAction,
} from "../index.js";

const app = defineTestApp({
  schema: defineSchema({ orders: defineTable({ item: v.string() }) }),
  components: { agent: componentTest },
});
const component = app.components.agent;
const answering = (text: string) =>
  mockModel({ contentSteps: [[{ type: "text", text }]] });
const agent = new Agent(component, {
  name: "shop",
  languageModel: answering("The default model."),
});
let prepared = 0;
let prepareCallFails = 0;
const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 1, text: 1, reasoning: 0 },
};
const finish = (unified: "stop" | "tool-calls") =>
  ({ type: "finish", finishReason: { unified, raw: "" }, usage }) as const;
const callLookup = (toolCallId: string): LanguageModelV4StreamPart[] => [
  { type: "stream-start", warnings: [] },
  { type: "tool-call", toolCallId, toolName: "lookup", input: "{}" },
  finish("tool-calls"),
];
let steps: (LanguageModelV4StreamPart[] | Error)[] = [];
let prompts: LanguageModelV4Prompt[] = [];
let offered: string[][] = [];
let lookups = 0;
const lookup = createTool({
  inputSchema: z.object({}),
  execute: async () => {
    lookups++;
    return "found";
  },
});
const placeRef = makeFunctionReference<"mutation">(
  "shop:place",
) as unknown as FunctionReference<
  "mutation",
  "internal",
  { item: string },
  string
>;
// Armed, the next place's output fails its generation after its mutation
// ran: its step is cut off before its save.
let cutAfterPlace = false;
const place = createTool({
  inputSchema: z.object({ item: z.string() }),
  mutation: placeRef,
  toModelOutput: (_ctx, { output }) => {
    if (cutAfterPlace) {
      cutAfterPlace = false;
      throw new Error("cut off");
    }
    return { type: "text", value: output };
  },
});
// The tools of the job's first attempt, and of its retries.
let firstTools: ToolSet = {};
let retryTools: ToolSet = {};
let orders: { item: string }[] = [];
const researcher = new Agent(component, {
  name: "researcher",
  languageModel: mockModel({
    doStream: async ({ prompt, tools }) => {
      prompts.push(prompt);
      offered.push((tools ?? []).map((t) => t.name));
      const step = steps.shift() ?? new Error("no step queued");
      if (step instanceof Error) throw step;
      const parts = [...step];
      return {
        stream: new ReadableStream<LanguageModelV4StreamPart>({
          pull(c) {
            const part = parts.shift();
            if (part) c.enqueue(part);
            else c.close();
          },
        }),
      };
    },
  }),
  stopWhen: stepCountIs(4),
});
const resultsOf = (prompt: LanguageModelV4Prompt) =>
  Object.fromEntries(
    prompt.flatMap((m) =>
      m.role === "tool"
        ? m.content.flatMap((p) =>
            p.type === "tool-result" ? [[p.toolCallId, p.output]] : [],
          )
        : [],
    ),
  );
const { createTest } = app.defineModules({
  shop: {
    respond: agent.generateAction({
      prepareCall: async (ctx, { threadId, userId }) => {
        prepared++;
        if (prepareCallFails > 0) {
          prepareCallFails--;
          throw new Error("The plan lookup timed out");
        }
        const thread = await ctx.runQuery(component.threads.getThread, {
          threadId,
        });
        return { model: answering(`${thread?.title} for ${userId}.`) };
      },
    }),
    research: researcher.generateAction({
      prepareCall: () => ({
        tools: ++prepared === 1 ? firstTools : retryTools,
      }),
    }),
    // Their policy asks for approval of every call once the job retries.
    policed: researcher.generateAction({
      prepareCall: () => ({
        tools: ++prepared === 1 ? firstTools : retryTools,
      }),
      toolApproval: () => (prepared > 1 ? "user-approval" : undefined),
    }),
    policedPerTool: researcher.generateAction({
      prepareCall: () => ({
        tools: ++prepared === 1 ? firstTools : retryTools,
      }),
      toolApproval: {
        place: () => (prepared > 1 ? "user-approval" : undefined),
      },
    }),
    // Their policy denies every call.
    denying: researcher.generateAction({
      prepareCall: () => ({
        tools: ++prepared === 1 ? firstTools : retryTools,
      }),
      toolApproval: () => ({ type: "denied", reason: "Not allowed" }),
    }),
    place: app.internalMutation({
      args: { item: v.string() },
      handler: async (ctx, order) => {
        await ctx.db.insert("orders", order);
        return `placed ${order.item}`;
      },
    }),
  },
});
const job = (name: string) =>
  makeFunctionReference<"action">(`shop:${name}`) as unknown as GenerateAction;

beforeEach(() => {
  vi.useFakeTimers();
  vi.spyOn(console, "error").mockImplementation(() => {});
  prepared = 0;
  prepareCallFails = 0;
  steps = [];
  prompts = [];
  offered = [];
  lookups = 0;
  firstTools = { lookup };
  retryTools = {};
  cutAfterPlace = false;
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

async function answer(name = "respond") {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, component, { userId: "ana", title: "Orders" }),
  );
  await t.mutation((ctx) =>
    agent.saveMessage(ctx, { threadId, prompt: "Hi", generate: job(name) }),
  );
  const due = () =>
    t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  await due();
  // A failed job runs again 2 seconds later.
  vi.advanceTimersByTime(2000);
  await due();
  orders = await t.run((ctx) => ctx.db.query("orders").collect());
  const { page } = await t.query((ctx) =>
    ctx.runQuery(component.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    }),
  );
  return page.at(-1);
}

test("prepareCall chooses the model with the job's ctx and user", async () => {
  expect(await answer()).toMatchObject({
    status: "success",
    text: "Orders for ana.",
  });
});

test("a prepareCall that throws fails the attempt, and the retry runs it again", async () => {
  prepareCallFails = 1;
  expect(await answer()).toMatchObject({
    status: "success",
    text: "Orders for ana.",
  });
  expect(prepared).toBe(2);
});

test("a retry whose prepareCall dropped a tool replays that tool's saved calls", async () => {
  steps = [
    callLookup("first"),
    new Error("socket hang up"),
    callLookup("again"),
    [
      { type: "stream-start", warnings: [] },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: "Done." },
      { type: "text-end", id: "t" },
      finish("stop"),
    ],
  ];
  expect(await answer("research")).toMatchObject({
    status: "success",
    text: "Done.",
  });
  expect(lookups).toBe(1);
  expect(offered).toEqual([["lookup"], ["lookup"], [], []]);
  expect(resultsOf(prompts[2]).first).toEqual({ type: "text", value: "found" });
  // A new call to the dropped tool is one to a tool the call doesn't have.
  expect(resultsOf(prompts[3]).again).toMatchObject({ type: "error-text" });
});

test("a retry whose tool lost its execute replays that tool's saved calls", async () => {
  retryTools = { lookup: tool({ inputSchema: z.object({}) }) };
  steps = [
    callLookup("first"),
    new Error("socket hang up"),
    callLookup("again"),
  ];
  await answer("research");
  expect(lookups).toBe(1);
  expect(resultsOf(prompts[2]).first).toEqual({ type: "text", value: "found" });
  // A live step's call to it waits for the client's output.
  expect(prompts).toHaveLength(3);
});

test.each([
  ["dropped a mutation tool", {}],
  [
    "kept a mutation tool without its execute",
    { place: tool({ inputSchema: z.object({ item: z.string() }) }) },
  ],
])(
  "a retry whose prepareCall %s gets its cut-off step's recorded result",
  async (_, tools) => {
    firstTools = { place };
    retryTools = tools;
    cutAfterPlace = true;
    steps = [
      [
        { type: "stream-start", warnings: [] },
        {
          type: "tool-call",
          toolCallId: "order",
          toolName: "place",
          input: JSON.stringify({ item: "tea" }),
        },
        finish("tool-calls"),
      ],
      [
        { type: "stream-start", warnings: [] },
        { type: "text-start", id: "t" },
        { type: "text-delta", id: "t", delta: "Ordered." },
        { type: "text-end", id: "t" },
        finish("stop"),
      ],
    ];
    expect(await answer("research")).toMatchObject({
      status: "success",
      text: "Ordered.",
    });
    expect(orders).toHaveLength(1);
    expect(resultsOf(prompts[1]).order).toEqual({
      type: "text",
      value: "placed tea",
    });
  },
);

test("a retry's mutation tool without its execute formats its cut-off step's recorded result", async () => {
  firstTools = { place };
  retryTools = {
    place: tool({
      inputSchema: z.object({ item: z.string() }),
      toModelOutput: ({ output }) => ({
        type: "text",
        value: `formatted ${output}`,
      }),
    }),
  };
  cutAfterPlace = true;
  steps = [
    [
      { type: "stream-start", warnings: [] },
      {
        type: "tool-call",
        toolCallId: "order",
        toolName: "place",
        input: JSON.stringify({ item: "tea" }),
      },
      finish("tool-calls"),
    ],
    [
      { type: "stream-start", warnings: [] },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: "Ordered." },
      { type: "text-end", id: "t" },
      finish("stop"),
    ],
  ];
  await answer("research");
  expect(resultsOf(prompts[1]).order).toEqual({
    type: "text",
    value: "formatted placed tea",
  });
});

test.each(["policed", "policedPerTool"])(
  "a retry's %s toolApproval doesn't ask about a dropped tool's recorded call",
  async (name) => {
    firstTools = { place };
    cutAfterPlace = true;
    steps = [
      [
        { type: "stream-start", warnings: [] },
        {
          type: "tool-call",
          toolCallId: "order",
          toolName: "place",
          input: JSON.stringify({ item: "tea" }),
        },
        finish("tool-calls"),
      ],
      [
        { type: "stream-start", warnings: [] },
        { type: "text-start", id: "t" },
        { type: "text-delta", id: "t", delta: "Ordered." },
        { type: "text-end", id: "t" },
        finish("stop"),
      ],
    ];
    expect(await answer(name)).toMatchObject({
      status: "success",
      text: "Ordered.",
    });
    expect(orders).toHaveLength(1);
  },
);

// The SDK runs a call's execute without its step's activeTools when an
// approval of it comes back, so a replay-only tool can see any step's calls.
test("a later step's call reusing a recorded call's id doesn't get its output", async () => {
  const generation = {
    component,
    threadId: "thread",
    turn: { handle: "turn", generation: 1 },
    step: 3,
    content: [],
    repairs: new Map(),
    ran: new Set<string>(),
    known: new Map(),
  } as GenerationState;
  // The server reads a record only at the turn's open step, 3.
  const ctx = {
    runMutation: async (_: unknown, { step }: { step: number }) =>
      step === 3 ? { output: "placed tea" } : null,
  } as unknown as ToolCtx;
  const { tools } = await replayOnlyTools(
    ctx,
    generation,
    {
      steps: [
        {
          content: [
            {
              type: "tool-call",
              toolCallId: "order",
              toolName: "place",
              input: "{}",
            },
          ],
        },
      ],
      known: [],
    },
    {},
    3,
  );
  const run = () =>
    tools.place.execute!({}, { toolCallId: "order", messages: [] } as never);
  expect(await run()).toBe("placed tea");
  generation.step = 4;
  await expect(run()).rejects.toThrow("no longer available");
});

test.each(["policed", "policedPerTool"])(
  "a retry's %s toolApproval doesn't ask about a kept mutation tool's call that committed",
  async (name) => {
    // The retry still has `place` with its execute. Its call committed in the
    // step that was cut off, so the retry's policy must not ask about it.
    firstTools = { place };
    retryTools = { place };
    cutAfterPlace = true;
    steps = [
      [
        { type: "stream-start", warnings: [] },
        {
          type: "tool-call",
          toolCallId: "order",
          toolName: "place",
          input: JSON.stringify({ item: "tea" }),
        },
        finish("tool-calls"),
      ],
      [
        { type: "stream-start", warnings: [] },
        { type: "text-start", id: "t" },
        { type: "text-delta", id: "t", delta: "Ordered." },
        { type: "text-end", id: "t" },
        finish("stop"),
      ],
    ];
    expect(await answer(name)).toMatchObject({
      status: "success",
      text: "Ordered.",
    });
    expect(orders).toHaveLength(1);
  },
);

test("a retry's createTool tool without its execute formats its cut-off step's recorded result", async () => {
  firstTools = { place };
  retryTools = {
    place: createTool({
      inputSchema: z.object({ item: z.string() }),
      toModelOutput: (_ctx, { output }) => ({
        type: "text",
        value: `formatted ${output}`,
      }),
    }),
  };
  cutAfterPlace = true;
  steps = [
    [
      { type: "stream-start", warnings: [] },
      {
        type: "tool-call",
        toolCallId: "order",
        toolName: "place",
        input: JSON.stringify({ item: "tea" }),
      },
      finish("tool-calls"),
    ],
    [
      { type: "stream-start", warnings: [] },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: "Ordered." },
      { type: "text-end", id: "t" },
      finish("stop"),
    ],
  ];
  await answer("research");
  expect(resultsOf(prompts[1]).order).toEqual({
    type: "text",
    value: "formatted placed tea",
  });
});

test("a retry gives the model the denial a policy gave a saved call", async () => {
  retryTools = { lookup };
  steps = [
    callLookup("first"),
    new Error("socket hang up"),
    [
      { type: "stream-start", warnings: [] },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: "Done." },
      { type: "text-end", id: "t" },
      finish("stop"),
    ],
  ];
  expect(await answer("denying")).toMatchObject({
    status: "success",
    text: "Done.",
  });
  expect(lookups).toBe(0);
  expect(resultsOf(prompts[1]).first).toMatchObject({
    type: "execution-denied",
  });
  // The retry's replay of the saved step gives the same denial.
  expect(resultsOf(prompts[2]).first).toEqual(resultsOf(prompts[1]).first);
});

test("a replayed step's call whose saved result was deleted isn't asked for approval", () => {
  const generation = {
    component,
    threadId: "thread",
    content: [],
    repairs: new Map(),
    ran: new Set<string>(),
    known: new Map(),
    replaying: true,
  } as GenerationState;
  const asks = () => "user-approval";
  const byFunction = replayedToolApproval(generation, asks) as (o: {
    toolCall: { toolCallId: string };
  }) => unknown;
  expect(byFunction({ toolCall: { toolCallId: "gone" } })).toBe(
    "not-applicable",
  );
  const byTool = replayedToolApproval(generation, { lookup: asks }) as Record<
    string,
    (input: unknown, o: { toolCallId: string }) => unknown
  >;
  expect(byTool.lookup({}, { toolCallId: "gone" })).toBe("not-applicable");
});

test("a retry whose mutation tool became a plain execute tool replays its cut-off step's recorded result", async () => {
  // `place` committed its order as a mutation tool. The retry's `place` has a
  // plain execute, which would place the order again if it ran.
  let reruns = 0;
  firstTools = { place };
  retryTools = {
    place: createTool({
      inputSchema: z.object({ item: z.string() }),
      execute: async () => {
        reruns++;
        return "placed again";
      },
    }),
  };
  cutAfterPlace = true;
  steps = [
    [
      { type: "stream-start", warnings: [] },
      {
        type: "tool-call",
        toolCallId: "order",
        toolName: "place",
        input: JSON.stringify({ item: "tea" }),
      },
      finish("tool-calls"),
    ],
    [
      { type: "stream-start", warnings: [] },
      { type: "text-start", id: "t" },
      { type: "text-delta", id: "t", delta: "Ordered." },
      { type: "text-end", id: "t" },
      finish("stop"),
    ],
  ];
  expect(await answer("research")).toMatchObject({
    status: "success",
    text: "Ordered.",
  });
  expect({ orders: orders.length, reruns }).toEqual({ orders: 1, reruns: 0 });
  expect(resultsOf(prompts[1]).order).toEqual({
    type: "text",
    value: "placed tea",
  });
});

test("replayPlan's asked calls are the approval requests its step's rows leave unanswered", () => {
  const request = (toolCallId: string) => ({
    type: "tool-approval-request" as const,
    approvalId: `approval-${toolCallId}`,
    toolCallId,
  });
  const call = (toolCallId: string) => ({
    type: "tool-call" as const,
    toolCallId,
    toolName: "lookup",
    input: {},
  });
  const row = (message: unknown, stepOrder: number) =>
    ({
      _id: `m${stepOrder}`,
      _creationTime: 0,
      threadId: "thread",
      order: 0,
      stepOrder,
      status: "success",
      tool: true,
      message,
    }) as unknown as Resume["replay"][number]["messages"][number];
  const { asked } = replayPlan({
    generationId: "g",
    generation: 1,
    promptMessageId: "p",
    order: 0,
    replay: [
      {
        step: 0,
        messages: [
          row(
            {
              role: "assistant",
              content: [
                call("waiting"),
                request("waiting"),
                call("approved"),
                request("approved"),
              ],
            },
            1,
          ),
          // A policy approved this call when its step ran, so it ran.
          row(
            {
              role: "tool",
              content: [
                {
                  type: "tool-approval-response",
                  approvalId: "approval-approved",
                  approved: true,
                },
              ],
            },
            2,
          ),
        ],
      },
    ],
  });
  expect(asked.map((ids) => [...ids])).toEqual([["waiting"]]);
});
