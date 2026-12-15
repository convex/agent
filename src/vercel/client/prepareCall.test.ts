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
import { recordedOutputs, standInTools, type ToolCtx } from "./createTool.js";
import type { GenerationState } from "./durable.js";
import {
  Agent,
  createThread,
  createTool,
  mockModel,
  type GenerateAction,
  type MessageDoc,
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
let messages: MessageDoc[] = [];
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
    // Only the first attempt has a policy, which denies every call.
    deniedOnce: researcher.generateAction({
      prepareCall: () =>
        ++prepared === 1
          ? {
              tools: firstTools,
              toolApproval: () => ({ type: "denied", reason: "Not allowed" }),
            }
          : { tools: retryTools },
    }),
    // Their policy approves every call, then asks once the job retries.
    approving: researcher.generateAction({
      prepareCall: () => ({
        tools: ++prepared === 1 ? firstTools : retryTools,
      }),
      toolApproval: () => (prepared > 1 ? "user-approval" : "approved"),
    }),
    place: app.internalMutation({
      args: { item: v.string() },
      handler: async (ctx, order) => {
        if (order.item === "nothing") throw new Error("Out of stock");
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

async function answer(name = "respond", retryDelaysMs = [2000]) {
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
  // A failed job runs again 2 seconds later, then 10.
  for (const delayMs of retryDelaysMs) {
    vi.advanceTimersByTime(delayMs);
    await due();
  }
  orders = await t.run((ctx) => ctx.db.query("orders").collect());
  const { page } = await t.query((ctx) =>
    ctx.runQuery(component.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    }),
  );
  messages = page;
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

// The row type gives `tool(...)` below the contextual type `ToolSet[string]`.
// Without it `tool` returns `Tool<{ item: string }, never>`, whose
// `execute?: never` `ToolSet` rejects under `exactOptionalPropertyTypes`.
test.each<[string, ToolSet]>([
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
// approval of it comes back, so a stand-in tool can see any step's calls.
test("a later step's call reusing a recorded call's id doesn't get its output", async () => {
  const generation = {
    component,
    threadId: "thread",
    turn: { handle: "turn", generation: 1 },
    step: 3,
    content: [],
    repairs: new Map(),
    ran: new Set<string>(),
    replay: { kind: "live" },
  } as GenerationState;
  // The server reads a record only at the turn's open step, 3.
  const ctx = {
    runMutation: async (_: unknown, { step }: { step: number }) =>
      step === 3 ? { output: "placed tea" } : null,
  } as unknown as ToolCtx;
  const plan = {
    steps: [
      {
        content: [
          {
            type: "tool-call" as const,
            toolCallId: "order",
            toolName: "place",
            input: "{}",
          },
        ],
      },
    ],
    saved: [],
  };
  const recorded = await recordedOutputs(ctx, generation, plan, 3);
  const { tools } = standInTools(ctx, generation, plan, {}, recorded, []);
  const run = () =>
    tools.place.execute!({}, { toolCallId: "order", messages: [] } as never);
  generation.replay = { kind: "open", recorded };
  expect(await run()).toBe("placed tea");
  generation.step = 4;
  generation.replay = { kind: "live" };
  await expect(run()).rejects.toThrow("no longer available");
});

test.each(["policed", "policedPerTool"])(
  "a retry's %s toolApproval doesn't ask about a kept mutation tool's call that committed",
  async (name) => {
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
  expect(resultsOf(prompts[2]).first).toEqual(resultsOf(prompts[1]).first);
});

test("a retry without a toolApproval gives the model the denial a policy gave a saved call to a tool that needs approval", async () => {
  const asking = tool({
    inputSchema: z.object({}),
    needsApproval: true,
    execute: async () => {
      lookups++;
      return "found";
    },
  });
  firstTools = { lookup: asking };
  retryTools = { lookup: asking };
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
  expect(await answer("deniedOnce")).toMatchObject({
    status: "success",
    text: "Done.",
  });
  expect(lookups).toBe(0);
  expect(resultsOf(prompts[2]).first).toEqual({
    type: "execution-denied",
    reason: "Not allowed",
  });
});

test("a retry doesn't ask approval again for a call a policy approved", async () => {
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
  expect(await answer("approving")).toMatchObject({
    status: "success",
    text: "Done.",
  });
  expect(lookups).toBe(1);
});

test("a retry asks approval for its cut-off step's unrecorded call, and replays the recorded one", async () => {
  let reruns = 0;
  firstTools = { place };
  retryTools = {
    place: createTool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async () => {
        reruns++;
        return "placed again";
      },
    }),
  };
  cutAfterPlace = true;
  // "nothing" is out of stock: its mutation commits no record.
  const call = (toolCallId: string, item: string) =>
    ({
      type: "tool-call",
      toolCallId,
      toolName: "place",
      input: JSON.stringify({ item }),
    }) as const;
  steps = [
    [
      { type: "stream-start", warnings: [] },
      call("order", "tea"),
      call("missing", "nothing"),
      finish("tool-calls"),
    ],
  ];
  await answer("research");
  expect({ orders: orders.length, reruns }).toEqual({ orders: 1, reruns: 0 });
  expect(messages.map((m) => m.message?.content)).toEqual([
    "Hi",
    [
      expect.objectContaining({ type: "tool-call", toolCallId: "order" }),
      expect.objectContaining({ type: "tool-call", toolCallId: "missing" }),
      expect.objectContaining({
        type: "tool-approval-request",
        toolCallId: "missing",
      }),
    ],
    [expect.objectContaining({ type: "tool-result", toolCallId: "order" })],
  ]);
});

test("a retry's tool without toModelOutput gives the model a saved content output as it was saved", async () => {
  firstTools = {
    lookup: createTool({
      inputSchema: z.object({}),
      execute: async () => {
        lookups++;
        return "found";
      },
      toModelOutput: (_ctx, { output }) => ({
        type: "content",
        value: [{ type: "text", text: `${output} it` }],
      }),
    }),
  };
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
  await answer("research");
  expect(lookups).toBe(1);
  expect(resultsOf(prompts[2]).first).toEqual({
    type: "content",
    value: [{ type: "text", text: "found it" }],
  });
});

test("a retry's client tool waits for its cut-off step's unrecorded call, and doesn't stand in for it", async () => {
  firstTools = { place };
  retryTools = { place: tool({ inputSchema: z.object({ item: z.string() }) }) };
  cutAfterPlace = true;
  // "nothing" is out of stock: its mutation commits no record.
  const call = (toolCallId: string, item: string) =>
    ({
      type: "tool-call",
      toolCallId,
      toolName: "place",
      input: JSON.stringify({ item }),
    }) as const;
  steps = [
    [
      { type: "stream-start", warnings: [] },
      call("order", "tea"),
      call("missing", "nothing"),
      finish("tool-calls"),
    ],
  ];
  const reply = await answer("research");
  expect(orders).toHaveLength(1);
  expect(reply?.status).toBe("success");
  expect(messages.map((m) => m.message?.content)).toEqual([
    "Hi",
    [
      expect.objectContaining({ type: "tool-call", toolCallId: "order" }),
      expect.objectContaining({ type: "tool-call", toolCallId: "missing" }),
    ],
  ]);
});

test("a retry whose read of its cut-off step's records fails runs again by itself", async () => {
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
  let readsFailing = 1;
  const real = researcher.component;
  const generations = new Proxy(real.generations, {
    get: (target, key) => {
      if (key === "recordedOutput" && prepared === 2 && readsFailing > 0) {
        readsFailing--;
        return (real.generations as Record<string, unknown>).missing;
      }
      return (target as Record<string | symbol, unknown>)[key];
    },
  });
  researcher.component = new Proxy(real, {
    get: (target, key) =>
      key === "generations"
        ? generations
        : (target as Record<string | symbol, unknown>)[key],
  });
  try {
    expect(await answer("research", [2000, 10000])).toMatchObject({
      status: "success",
      text: "Ordered.",
    });
  } finally {
    researcher.component = real;
  }
  expect({ orders: orders.length, prepared }).toEqual({
    orders: 1,
    prepared: 3,
  });
});

test("a retry gives the model a saved error-json output as it was saved", async () => {
  firstTools = {
    lookup: createTool({
      inputSchema: z.object({}),
      execute: async () => {
        lookups++;
        return "missing";
      },
      toModelOutput: (_ctx, { output }) => ({
        type: "error-json",
        value: { reason: output },
      }),
    }),
  };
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
  await answer("research");
  expect(lookups).toBe(1);
  expect(resultsOf(prompts[2]).first).toEqual({
    type: "error-json",
    value: { reason: "missing" },
  });
});
