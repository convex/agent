import { beforeEach, expect, test, vi } from "vitest";
import { ConvexError, v } from "convex/values";
import {
  defineSchema,
  defineTable,
  makeFunctionReference,
  type ApiFromModules,
  type FunctionReference,
} from "convex/server";
import { defineTestApp } from "convex-test";
import {
  APICallError,
  type LanguageModelV4Content,
  type LanguageModelV4StreamPart,
} from "@ai-sdk/provider";
import {
  stepCountIs,
  streamText,
  type Tool,
  type ToolExecutionOptions,
} from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  abortStream,
  Agent,
  createThread,
  createTool,
  mockModel,
  type GenerateAction,
  type ToolCtx,
} from "../index.js";
import type { MessageDoc } from "../../validators.js";
import type { ActionCtx } from "./types.js";
import {
  failureOf,
  GENERATION,
  runTurnJob,
  TURN,
  type GenerationState,
} from "./durable.js";

type MockModel = ReturnType<typeof mockModel>;
type Ids = {
  threadId: string;
  promptMessageId: string;
  turn: string;
  userId?: string;
};
/** A generation's args with the turn's handle, as the default job passes it. */
const turnOf = (ids: Partial<Ids>) =>
  ({ promptMessageId: ids.promptMessageId, [TURN]: ids.turn }) as {
    promptMessageId?: string;
  };
const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 1, text: 1, reasoning: 0 },
};
const forever = new Promise<void>(() => {});
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
function gate() {
  let open!: () => void;
  const opened = new Promise<void>((resolve) => (open = resolve));
  return { opened, open };
}
const answer = (text: string): LanguageModelV4StreamPart[] => [
  { type: "stream-start", warnings: [] },
  { type: "text-start", id: "t" },
  { type: "text-delta", id: "t", delta: text },
  { type: "text-end", id: "t" },
  { type: "finish", finishReason: { unified: "stop", raw: "stop" }, usage },
];
const toolStep = (
  calls: { id: string; tool: string; input?: object }[],
): LanguageModelV4StreamPart[] => [
  { type: "stream-start", warnings: [] },
  ...calls.map(
    (call): LanguageModelV4StreamPart => ({
      type: "tool-call",
      toolCallId: call.id,
      toolName: call.tool,
      input: JSON.stringify(call.input ?? {}),
    }),
  ),
  { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
];
type Step =
  | LanguageModelV4StreamPart[]
  | string
  | Error
  | { text: string; held: Promise<void>; began?: () => void }
  // Streams its text's first parts, then the stream errors.
  | { text: string; error: Error };
/** A model that streams one step per call, in order. */
function scripted(...steps: Step[]) {
  return mockModel({
    doStream: async () => {
      const step = steps.shift() ?? new Error("no step queued");
      if (step instanceof Error) throw step;
      return {
        stream: new ReadableStream<LanguageModelV4StreamPart>({
          async start(c) {
            if (Array.isArray(step)) step.forEach((p) => c.enqueue(p));
            else if (typeof step === "string") {
              answer(step).forEach((p) => c.enqueue(p));
            } else if ("error" in step) {
              answer(step.text)
                .slice(0, 3)
                .forEach((p) => c.enqueue(p));
              await wait(100);
              c.error(step.error);
              return;
            } else {
              const parts = answer(step.text);
              parts.slice(0, 3).forEach((p) => c.enqueue(p));
              step.began?.();
              await step.held;
              parts.slice(3).forEach((p) => c.enqueue(p));
            }
            c.close();
          },
        }),
      };
    },
  }) as MockModel;
}
const calls = (model: MockModel) =>
  (model as unknown as { doStreamCalls: unknown[] }).doStreamCalls.length;

const app = defineTestApp({
  schema: defineSchema({
    orders: defineTable({ item: v.string() }),
  }),
  components: { agent: componentTest },
});
const components = app.components;
const placeRef = makeFunctionReference<"mutation">(
  "chat:place",
) as unknown as FunctionReference<
  "mutation",
  "internal",
  { item: string },
  string
>;
const soldOutRef = makeFunctionReference<"mutation">(
  "chat:soldOut",
) as unknown as FunctionReference<
  "mutation",
  "internal",
  { item: string },
  string
>;
const ran: string[] = [];
/** A tool whose calls run through `run`, which gets the call's own run. */
function around<T extends Tool>(
  t: T,
  run: (
    call: () => PromiseLike<unknown>,
    input: { item: string },
    ctx: ToolCtx,
  ) => Promise<unknown>,
): T {
  const execute = t.execute!;
  return {
    ...t,
    execute(
      this: { ctx: ToolCtx },
      input: { item: string },
      options: ToolExecutionOptions<any>,
    ) {
      return run(
        () => execute.call(this, input, options) as PromiseLike<unknown>,
        input,
        this.ctx,
      );
    },
  } as T;
}
const tools = {
  soldOut: createTool({
    inputSchema: z.object({ item: z.string() }),
    mutation: soldOutRef,
  }),
  place: createTool({
    inputSchema: z.object({ item: z.string() }),
    mutation: placeRef,
  }),
  lookup: createTool({
    inputSchema: z.object({}),
    execute: async () => {
      ran.push("lookup");
      return "found";
    },
  }),
  boom: createTool({
    inputSchema: z.object({}),
    execute: async (): Promise<string> => {
      ran.push("boom");
      throw new Error("boom failed");
    },
  }),
};
// The default job's model: its steps, in the order its calls take them.
const steps: Step[] = [];
const chat = new Agent(components.agent, {
  name: "chat",
  languageModel: mockModel({
    doStream: (options) => scripted(...steps.splice(0, 1)).doStream(options),
  }),
  tools,
  stopWhen: stepCountIs(3),
});
// What the scoped Agent's default job hands its customCtx.
const scopedSaw: unknown[] = [];
const scoped = new Agent<{ who: string }>(components.agent, {
  name: "scoped",
  languageModel: chat.options.languageModel,
});
type Job = (ctx: ActionCtx, ids: Ids) => Promise<void>;
// The test job's attempts, queued before the send: each thread runs its own,
// so a retry left scheduled by an earlier test runs nothing of this one's.
// Like the default job, each records its return.
let job: Job[] = [];
const jobs = new Map<string, Job[]>();
const { createTest } = app.defineModules({
  chat: {
    respond: chat.generateAction(),
    scopedRespond: scoped.generateAction({
      customCtx: (_ctx, target, llmArgs) => {
        scopedSaw.push({ target, llmArgs });
        return { who: target.userId ?? "nobody" };
      },
    }),
    throwingCtx: scoped.generateAction({
      customCtx: () => {
        throw new Error("No ctx.");
      },
    }),
    custom: app.internalAction({
      args: {
        threadId: v.string(),
        promptMessageId: v.string(),
        turn: v.string(),
        userId: v.optional(v.string()),
      },
      handler: (ctx, ids) =>
        runTurnJob(ctx, chat.component, ids, async () => {
          await jobs.get(ids.threadId)?.shift()?.(ctx as ActionCtx, ids);
        }),
    }),
    soldOut: app.internalMutation({
      args: { item: v.string() },
      handler: async (_ctx, { item }): Promise<string> => {
        throw new ConvexError({ code: "soldOut", item });
      },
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
beforeEach(() => {
  job = [];
  steps.length = 0;
  ran.length = 0;
});
const respond = makeFunctionReference<"action">(
  "chat:respond",
) as unknown as GenerateAction;
const custom = makeFunctionReference<"action">(
  "chat:custom",
) as unknown as GenerateAction;
const throwingCtx = makeFunctionReference<"action">(
  "chat:throwingCtx",
) as unknown as GenerateAction;
const deltas = { saveStreamDeltas: { throttleMs: 0 } };

/** The job's own return record never commits: the job crashed. */
function crashOnce() {
  const real = chat.component;
  const generations = new Proxy(real.generations, {
    get: (target, key) =>
      key === "returned"
        ? (real.generations as Record<string, unknown>).missing
        : (target as Record<string | symbol, unknown>)[key],
  });
  chat.component = new Proxy(real, {
    get: (target, key) =>
      key === "generations"
        ? generations
        : (target as Record<string | symbol, unknown>)[key],
  });
  return () => (chat.component = real);
}
/** The turn's generation (with the handle) or a plain one (without). */
async function stream(ctx: ActionCtx, ids: Partial<Ids>, model: MockModel) {
  const r = await chat.streamText(
    ctx,
    { threadId: ids.threadId },
    { ...turnOf(ids), model },
    deltas,
  );
  await r.consumeStream();
  return r;
}
const text = async (ctx: ActionCtx, ids: Partial<Ids>, model: MockModel) =>
  (await stream(ctx, ids, model)).text;
const cited: LanguageModelV4StreamPart = {
  type: "source",
  sourceType: "url",
  id: "src1",
  url: "https://example.com/a",
  title: "A",
};

async function sent(generate = respond) {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  jobs.set(threadId, job);
  const { messageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go.", generate }),
  );
  const ids = { threadId, promptMessageId: messageId };
  const docs = async () =>
    (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
  return {
    t,
    ids,
    docs,
    rows: async () =>
      (await docs()).map((m) => [m.message?.role, m.status, m.text]),
    orders: () => t.run((ctx) => ctx.db.query("orders").collect()),
    /** Resolves once the thread has an open stream. */
    streaming: async () => {
      const open = () =>
        t.query((ctx) =>
          ctx.runQuery(components.agent.streams.list, { threadId }),
        );
      while ((await open()).length === 0) {
        await new Promise((r) => setTimeout(r, 1));
      }
    },
    drain: () => t.finishAllScheduledFunctions(() => {}),
    retry: () => t.mutation((ctx) => chat.retryGeneration(ctx, ids)),
    stop: () =>
      t.mutation((ctx) =>
        abortStream(ctx, components.agent, {
          threadId,
          order: 0,
          reason: "Stopped by user",
        }),
      ),
    /** A new turn at the prompt, or at another row. */
    regenerate: (promptMessageId = messageId) =>
      t.mutation((ctx) =>
        chat.saveMessages(ctx, {
          threadId,
          promptMessageId,
          messages: [],
          generate: respond,
        }),
      ),
  };
}

test("the default job answers the turn's prompt with the Agent's config", async () => {
  const s = await sent();
  steps.push(answer("Hello."));
  await s.drain();
  expect({ rows: await s.rows(), retry: await s.retry() }).toEqual({
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Hello."],
    ],
    retry: false,
  });
});

test("the default job: a crash after a mutation tool ran, then a retry, runs it once and answers", async () => {
  const s = await sent();
  steps.push(
    toolStep([{ id: "p1", tool: "place", input: { item: "book" } }]),
    new Error("socket hang up"),
  );
  const restore = crashOnce();
  await s.drain();
  restore();
  const again = await s.retry();
  steps.push(answer("Placed."));
  await s.drain();
  expect({
    retried: again,
    orders: (await s.orders()).length,
    rows: (await s.rows()).filter((r) => r[1] !== "failed"),
  }).toEqual({
    retried: true,
    orders: 1,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
      ["assistant", "success", "Placed."],
    ],
  });
});

for (const throttleMs of [0, 250]) {
  test(`a retry after a step failed part-way through its text runs the step again and answers (throttleMs ${throttleMs})`, async () => {
    const again = scripted("Placed.");
    job.push(async (ctx, ids) => {
      const r = await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        {
          ...turnOf(ids),
          model: scripted(
            toolStep([{ id: "p1", tool: "place", input: { item: "book" } }]),
            { text: "Half an answer", error: new Error("socket hang up") },
          ),
        },
        { saveStreamDeltas: { throttleMs } },
      );
      await r.consumeStream();
      await r.text;
    });
    job.push(async (ctx, ids) => {
      await text(ctx, ids, again);
    });
    const s = await sent(custom);
    await s.drain();
    const afterCrash = await s.rows();
    const retried = await s.retry();
    await s.drain();
    expect({
      afterCrash,
      retried,
      calls: calls(again),
      orders: (await s.orders()).length,
      rows: await s.rows(),
    }).toEqual({
      afterCrash: [
        ["user", "success", "Go."],
        ["assistant", "success", undefined],
        ["tool", "success", undefined],
        // Word chunking saves the whole words streamed before the failure.
        ["assistant", "failed", "Half an "],
      ],
      retried: true,
      calls: 1,
      orders: 1,
      rows: [
        ["user", "success", "Go."],
        ["assistant", "success", undefined],
        ["tool", "success", undefined],
        ["assistant", "success", "Placed."],
      ],
    });
  });
}

test("a done generation's replay returns what the SDK returned, without running its tools again, errors and sources included", async () => {
  const out: unknown[] = [];
  const summary = async (ctx: ActionCtx, ids: Ids, model: MockModel) => {
    const r = await stream(ctx, ids, model);
    return {
      text: await r.text,
      usage: (await r.totalUsage).inputTokens,
      finish: (await r.steps).map((step) => step.finishReason),
      response: (await r.response).messages,
      sources: (await r.sources).map((x) => (x as { url?: string }).url),
    };
  };
  job.push(async (ctx, ids) => {
    out.push(
      await summary(
        ctx,
        ids,
        scripted(
          toolStep([
            { id: "c1", tool: "lookup" },
            { id: "b1", tool: "boom" },
          ]),
          [
            { type: "stream-start", warnings: [] },
            cited,
            ...answer("Done.").slice(1),
          ],
        ),
      ),
    );
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    out.push(await summary(ctx, ids, scripted("unused")));
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect({ replayed: out[1], ran }).toEqual({
    replayed: { ...(out[0] as object), sources: ["https://example.com/a"] },
    ran: ["lookup", "boom"],
  });
});

const png = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
const generatedFile = {
  type: "file" as const,
  mediaType: "image/png",
  data: { type: "data" as const, data: png },
};

test("a step with a generated file and a mutation tool call runs the mutation once, and the model gets its result", async () => {
  job.push(async (ctx, ids) => {
    const model = mockModel({
      contentSteps: [
        [
          generatedFile,
          {
            type: "tool-call",
            toolCallId: "p1",
            toolName: "place",
            input: JSON.stringify({ item: "book" }),
          },
        ],
        [{ type: "text", text: "Done." }],
      ],
    });
    await text(ctx, ids, model);
  });
  const s = await sent(custom);
  await s.drain();
  const results = (await s.docs()).flatMap((d) =>
    d.message?.role === "tool"
      ? (d.message.content as { output: unknown }[]).map((p) => p.output)
      : [],
  );
  expect({ orders: (await s.orders()).length, results }).toEqual({
    orders: 1,
    results: [{ type: "text", value: "placed book" }],
  });
});

test("a replayed step with a generated file sends the next real step the prompt the live run sent", async () => {
  const prompts: unknown[] = [];
  const recordingPrompt = (then: Step) =>
    mockModel({
      doStream: async (options) => {
        prompts.push(options.prompt);
        return scripted(then).doStream(options);
      },
    }) as MockModel;
  job.push(async (ctx, ids) => {
    const steps = [
      scripted([
        { type: "stream-start", warnings: [] },
        generatedFile,
        {
          type: "tool-call",
          toolCallId: "l1",
          toolName: "lookup",
          input: "{}",
        },
        {
          type: "finish",
          finishReason: { unified: "tool-calls", raw: "" },
          usage,
        },
      ]),
      recordingPrompt(new Error("socket hang up")),
    ];
    const model = mockModel({
      doStream: (o) => steps.shift()!.doStream(o),
    }) as MockModel;
    await text(ctx, ids, model).catch(() => {});
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, recordingPrompt("Done."));
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect(prompts[1]).toEqual(prompts[0]);
});

test("a step's generated file survives a crash after its mutation tool ran: the retry saves it and the next step gets it, as live", async () => {
  const crashed = gate();
  let crash = false;
  const tools = {
    hold: around(
      createTool({
        inputSchema: z.object({ item: z.string() }),
        mutation: placeRef,
      }),
      async (call) => {
        const out = await call();
        if (crash) {
          crash = false;
          crashed.open();
          await forever;
        }
        return out;
      },
    ),
  };
  const prompts: unknown[] = [];
  const run = async (
    ctx: ActionCtx,
    ids: Ids,
    contentSteps: LanguageModelV4Content[][],
  ) => {
    const model = mockModel({ contentSteps });
    const doGenerate = model.doGenerate.bind(model);
    const doStream = model.doStream.bind(model);
    model.doGenerate = (o) => (prompts.push(o.prompt), doGenerate(o));
    model.doStream = (o) => (prompts.push(o.prompt), doStream(o));
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      { ...turnOf(ids), model, tools },
      deltas,
    );
    await r.consumeStream();
  };
  const step0: LanguageModelV4Content[] = [
    generatedFile,
    {
      type: "tool-call",
      toolCallId: "h1",
      toolName: "hold",
      input: JSON.stringify({ item: "book" }),
    },
  ];
  const done: LanguageModelV4Content[] = [{ type: "text", text: "Done." }];
  const parts = async (s: Awaited<ReturnType<typeof sent>>) =>
    (await s.docs()).map((d) =>
      Array.isArray(d.message?.content)
        ? (d.message.content as { type: string }[]).map((p) => p.type)
        : d.message?.content,
    );
  job.push((ctx, ids) => run(ctx, ids, [step0, done]));
  const live = await sent(custom);
  await live.drain();
  const asLive = { prompt: prompts.at(-1), parts: await parts(live) };
  crash = true;
  job.push(async (ctx, ids) => {
    void run(ctx, ids, [step0]).catch(() => {});
    await crashed.opened;
    throw new Error("job died mid-tool");
  });
  job.push((ctx, ids) => run(ctx, ids, [done]));
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect({
    orders: (await s.orders()).length,
    prompt: prompts.at(-1),
    parts: await parts(s),
  }).toEqual({ orders: 1, ...asLive });
});

test("a step save that commits and then fails is a retryable failure of the turn, even when the job catches it (#498)", async () => {
  job.push(async (ctx, ids) => {
    let thrown = false;
    const lossy = Object.assign({}, ctx, {
      runMutation: async (ref: never, args: never) => {
        const out = await ctx.runMutation(ref, args);
        const save = args as {
          pendingMessageId?: string;
          messages?: { status?: string }[];
        };
        if (
          !thrown &&
          save.pendingMessageId &&
          save.messages?.at(-1)?.status === "pending"
        ) {
          thrown = true;
          throw new Error("first save failed");
        }
        return out;
      },
    }) as ActionCtx;
    await text(
      lossy,
      ids,
      scripted(toolStep([{ id: "c1", tool: "lookup" }]), "Unused."),
    ).catch(() => {});
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, scripted("Retried."));
  });
  const s = await sent(custom);
  await s.drain();
  const again = await s.retry();
  await s.drain();
  expect({ again, last: (await s.rows()).at(-1) }).toEqual({
    again: true,
    last: ["assistant", "success", "Retried."],
  });
});

test("a replayed step sends the next real step what the model returned: a reasoning signature and a provider-executed tool's result", async () => {
  const prompts: unknown[] = [];
  const first: LanguageModelV4StreamPart[] = [
    { type: "stream-start", warnings: [{ type: "other", message: "Slow." }] },
    { type: "reasoning-start", id: "0" },
    { type: "reasoning-delta", id: "0", delta: "I should look." },
    {
      type: "reasoning-delta",
      id: "0",
      delta: "",
      providerMetadata: { anthropic: { signature: "sig-1" } },
    },
    { type: "reasoning-end", id: "0" },
    {
      type: "tool-call",
      toolCallId: "w1",
      toolName: "web_search",
      input: '{"query":"news"}',
      providerExecuted: true,
    },
    {
      type: "tool-result",
      toolCallId: "w1",
      toolName: "web_search",
      result: [{ url: "https://example.com", title: "News" }],
      providerMetadata: { anthropic: { cached: true } },
    },
    { type: "tool-call", toolCallId: "c1", toolName: "lookup", input: "{}" },
    { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
  ];
  const next = (then: Step) =>
    mockModel({
      doStream: async (options) => {
        prompts.push(options.prompt);
        return scripted(then).doStream(options);
      },
    }) as MockModel;
  job.push(async (ctx, ids) => {
    const firstStep = scripted(first);
    const second = next(new Error("socket hang up"));
    let call = 0;
    const model = mockModel({
      doStream: (options) =>
        (call++ === 0 ? firstStep : second).doStream(options),
    }) as MockModel;
    await text(ctx, ids, model).catch(() => {});
    throw new Error("crashed");
  });
  let warnings: unknown;
  job.push(async (ctx, ids) => {
    warnings = (await (await stream(ctx, ids, next("Found."))).steps)[0]
      .warnings;
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  const assistant = (
    prompts[1] as {
      role: string;
      content: { type: string; providerOptions?: unknown }[];
    }[]
  ).find((m) => m.role === "assistant");
  expect({
    signature: assistant?.content.find((p) => p.type === "reasoning")
      ?.providerOptions,
    same: prompts[1],
    warnings,
  }).toEqual({
    signature: { anthropic: { signature: "sig-1" } },
    same: prompts[0],
    warnings: [{ type: "other", message: "Slow." }],
  });
});
test("a replayed mutation tool's ConvexError reaches the next real step as the live run's model got it", async () => {
  const prompts: unknown[] = [];
  const recording = (then: Step) =>
    mockModel({
      doStream: async (options) => {
        prompts.push(options.prompt);
        return scripted(then).doStream(options);
      },
    }) as MockModel;
  job.push(async (ctx, ids) => {
    const firstStep = scripted(
      toolStep([{ id: "s1", tool: "soldOut", input: { item: "book" } }]),
    );
    const second = recording(new Error("socket hang up"));
    let call = 0;
    const model = mockModel({
      doStream: (options) =>
        (call++ === 0 ? firstStep : second).doStream(options),
    }) as MockModel;
    await text(ctx, ids, model).catch(() => {});
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, recording("Sorry."));
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  const toolOutputs = (prompt: unknown) =>
    (prompt as { role: string; content: { output?: unknown }[] }[])
      .filter((m) => m.role === "tool")
      .flatMap((m) => m.content.map((p) => p.output));
  expect({
    live: toolOutputs(prompts[0]),
    replayed: toolOutputs(prompts[1]),
  }).toEqual({
    live: [expect.objectContaining({ type: expect.any(String) })],
    replayed: toolOutputs(prompts[0]),
  });
});

test("a step cut off after its mutation tool ran is saved on a retry with the sources its model streamed", async () => {
  const began = gate();
  let attempt = 0;
  const heldTools = {
    hold: around(
      createTool({
        inputSchema: z.object({ item: z.string() }),
        mutation: placeRef,
      }),
      async (call) => {
        const out = await call();
        if (++attempt === 1) {
          began.open();
          await forever;
        }
        return out;
      },
    ),
  };
  const run = (ctx: ActionCtx, ids: Ids, model: MockModel) =>
    chat
      .streamText(
        ctx,
        { threadId: ids.threadId },
        { ...turnOf(ids), model, tools: heldTools },
        deltas,
      )
      .then(async (r) => {
        await r.consumeStream();
        return r.text;
      });
  const step0: LanguageModelV4StreamPart[] = [
    { type: "stream-start", warnings: [] },
    cited,
    {
      type: "tool-call",
      toolCallId: "h1",
      toolName: "hold",
      input: JSON.stringify({ item: "book" }),
    },
    { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
  ];
  job.push(async (ctx, ids) => {
    void run(ctx, ids, scripted(step0, "unused")).catch(() => {});
    await began.opened;
    throw new Error("job died mid-tool");
  });
  job.push(async (ctx, ids) => {
    await run(ctx, ids, scripted("Done."));
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect({
    orders: (await s.orders()).length,
    sources: (await s.docs())
      .flatMap((d) => d.sources ?? [])
      .map((x) => (x as { url?: string }).url),
    last: (await s.rows()).at(-1),
  }).toEqual({
    orders: 1,
    sources: ["https://example.com/a"],
    last: ["assistant", "success", "Done."],
  });
});

test("a non-retryable model error is the turn's answer", async () => {
  const model = mockModel({
    doStream: async () => {
      throw new APICallError({
        message: "Bad request: context too long",
        url: "https://example.invalid",
        requestBodyValues: {},
        statusCode: 400,
        isRetryable: false,
      });
    },
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, model as MockModel);
  });
  const s = await sent(custom);
  await s.drain();
  expect(await s.retry()).toBe(false);
});

test("the default job runs as its send's userId, not the thread's: customCtx gets it and the generation's args, as asTextAction does", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, { userId: "alice" }),
  );
  steps.push(answer("Hi."));
  const { messageId } = await t.mutation((ctx) =>
    scoped.saveMessage(ctx, {
      threadId,
      userId: "bob",
      prompt: "Go.",
      generate: makeFunctionReference<"action">(
        "chat:scopedRespond",
      ) as unknown as GenerateAction,
    }),
  );
  await t.finishAllScheduledFunctions(() => {});
  const { page } = await t.query((ctx) =>
    ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    }),
  );
  const turn = (scopedSaw.at(-1) as { llmArgs: { [TURN]: string } }).llmArgs[
    TURN
  ];
  expect({
    saw: scopedSaw.at(-1),
    users: page.map((m) => [m.message?.role, m.userId]),
  }).toEqual({
    saw: {
      target: { userId: "bob", threadId },
      llmArgs: { promptMessageId: messageId, [TURN]: turn },
    },
    users: [
      ["user", "bob"],
      ["assistant", "bob"],
    ],
  });
});

test("a thread deleted while its turn's job streams: the job's mutation tool is refused, not run plain", async () => {
  const hold = gate();
  const began = gate();
  job.push(async (ctx, ids) => {
    const model = mockModel({
      doStream: async (options) => {
        began.open();
        await hold.opened;
        return scripted(
          toolStep([{ id: "p1", tool: "place", input: { item: "book" } }]),
        ).doStream(options);
      },
    }) as MockModel;
    await text(ctx, ids, model).catch(() => {});
  });
  const s = await sent(custom);
  const running = s.drain();
  await began.opened;
  await s.t.action((ctx) =>
    chat.deleteThreadSync(ctx, { threadId: s.ids.threadId }),
  );
  hold.open();
  await running;
  expect((await s.orders()).length).toBe(0);
});

test("the app's stop of a turn's stream ends the turn, and its reply keeps what it streamed", async () => {
  const began = gate();
  const release = gate();
  job.push(async (ctx, ids) => {
    await text(
      ctx,
      ids,
      scripted({ text: "Half", held: release.opened, began: began.open }),
    ).catch(() => {});
  });
  const s = await sent(custom);
  const running = s.drain();
  await began.opened;
  await s.streaming();
  await s.stop();
  release.open();
  await running;
  const reply = (await s.docs()).at(-1)!;
  expect({
    reply: [reply.status, reply.text, reply.error],
    retry: await s.retry(),
  }).toEqual({
    reply: ["failed", "Half", "Stopped by user"],
    retry: false,
  });
});

test("a stopped reply whose writer never saves again ends when its job returns", async () => {
  const began = gate();
  const stopped = gate();
  job.push(async (ctx, ids) => {
    const model = mockModel({
      doStream: async () => {
        began.open();
        await forever;
        throw new Error("unreachable");
      },
    }) as MockModel;
    void text(ctx, ids, model).catch(() => {});
    await stopped.opened;
  });
  const s = await sent(custom);
  const running = s.drain();
  await began.opened;
  await s.stop();
  const during = (await s.rows()).at(-1);
  stopped.open();
  await running;
  expect({ during, after: (await s.rows()).at(-1) }).toEqual({
    during: ["assistant", "pending", undefined],
    after: ["assistant", "failed", undefined],
  });
});

test("after a crash and a retry, the earlier attempt's still-running writer cannot save the open row", async () => {
  const release = gate();
  const landed = gate();
  const begun = gate();
  const refused = gate();
  let saveError: string | undefined;
  job.push(async (ctx, ids) => {
    void chat
      .streamText(
        ctx,
        { threadId: ids.threadId },
        {
          ...turnOf(ids),
          model: scripted({
            text: "Old.",
            held: release.opened,
            began: landed.open,
          }),
        },
      )
      .then((r) => r.text)
      .catch((e: Error) => (saveError = e.message))
      .finally(refused.open);
    await landed.opened;
  });
  job.push(async () => {
    await begun.opened;
  });
  const s = await sent(custom);
  const restore = crashOnce();
  await s.drain();
  restore();
  await landed.opened;
  await s.retry();
  const next = s.drain();
  release.open();
  await refused.opened;
  const row = (await s.rows()).at(-1);
  begun.open();
  await next;
  expect({ saveError, row }).toEqual({
    saveError: "The turn ended or was retried",
    row: ["assistant", "pending", undefined],
  });
});

test("a retry of a step cut off after its mutation tool's mutation committed gets the recorded result, and the mutation ran once", async () => {
  const attempt =
    (model: MockModel, saves: boolean) => async (ctx: ActionCtx, ids: Ids) => {
      const crashed = gate();
      const { args, save } = await chat.start(
        ctx,
        { ...turnOf(ids), model },
        { threadId: ids.threadId },
      );
      const r = streamText({
        ...args,
        onStepEnd: async (step) => {
          if (!saves) {
            crashed.open();
            await forever;
          }
          await save({ step }, step.finishReason === "tool-calls");
        },
      });
      await Promise.race([
        r.consumeStream(),
        crashed.opened.then(() => {
          throw new Error("crashed");
        }),
      ]);
    };
  job.push(
    attempt(
      scripted(
        toolStep([{ id: "p1", tool: "place", input: { item: "book" } }]),
      ),
      false,
    ),
    attempt(scripted("Done."), true),
  );
  const s = await sent(custom);
  const restore = crashOnce();
  await s.drain();
  restore();
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    orders: (await s.orders()).map((o) => o.item),
    outputs: await toolOutputs(s),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: ["book"],
    outputs: [{ type: "text", value: "placed book" }],
    last: ["assistant", "success", "Done."],
  });
});

test("a tool takes mutation or execute, not both", () => {
  const both = () =>
    // @ts-expect-error A mutation tool has no execute.
    createTool({
      inputSchema: z.object({ item: z.string() }),
      execute: async (): Promise<string> => "ran",
      mutation: placeRef,
    });
  expect(both).toThrow("mutation or execute");
});

test("a ConvexError with no data is a retryable failure", () => {
  expect(failureOf(new ConvexError(null))).toBe("retryable");
});

test("a job that throws keeps its error when recording its return fails too, which it logs", async () => {
  const errors: string[] = [];
  const spy = vi
    .spyOn(console, "error")
    .mockImplementation((...a: unknown[]) => {
      errors.push(a.map(String).join(" "));
    });
  job.push(async () => {
    throw new Error("Job failed.");
  });
  const s = await sent(custom);
  const restore = crashOnce();
  try {
    await s.drain();
  } finally {
    restore();
    spy.mockRestore();
  }
  expect({
    job: errors.filter((e) => e.includes("scheduled function")),
    logged: errors.some((e) => e.includes("`missing`")),
  }).toEqual({
    job: [expect.stringContaining("Job failed.")],
    logged: true,
  });
});

test("only a generateAction types as a turn's job, and an Agent with a custom ctx needs customCtx", () => {
  const made = chat.generateAction();
  type Made = ApiFromModules<{
    chat: { respond: typeof made };
  }>["chat"]["respond"];
  const ok: GenerateAction = null as unknown as Made;
  // @ts-expect-error a plain action does not record its return
  const notAJob: GenerateAction = null as unknown as FunctionReference<
    "action",
    "internal",
    Made["_args"],
    null
  >;
  // @ts-expect-error a turn's job is internal: no client can call it
  const publicJob: GenerateAction = null as unknown as FunctionReference<
    "action",
    "public",
    Made["_args"],
    Made["_returnType"]
  >;
  const scoped = new Agent<{ orgId: string }>(components.agent, {
    name: "scoped",
    languageModel: scripted(),
  });
  const withCtx = () =>
    scoped.generateAction({ customCtx: () => ({ orgId: "org" }) });
  // @ts-expect-error the job has no way to build the custom ctx
  const withoutCtx = () => scoped.generateAction({ stopWhen: stepCountIs(2) });
  expect([ok, notAJob, publicJob, typeof withCtx, typeof withoutCtx]).toEqual([
    null,
    null,
    null,
    "function",
    "function",
  ]);
});

test("generateAction throws for an Agent that saves no messages", () => {
  const unsaved = new Agent(components.agent, {
    name: "unsaved",
    languageModel: scripted(),
    storageOptions: { saveMessages: "none" },
  });
  expect(() => unsaved.generateAction()).toThrow(
    'A durable turn saves its prompt and reply, so it can\'t use saveMessages "none"',
  );
});

/** What the default job's model was sent from `from` on, without the system. */
function requests(from: number) {
  const model = chat.options.languageModel as unknown as {
    doStreamCalls: { prompt: { role: string; content: unknown }[] }[];
  };
  return model.doStreamCalls
    .slice(from)
    .map(({ prompt }) =>
      prompt
        .filter((m) => m.role !== "system")
        .map((m) =>
          [
            m.role,
            ...(m.content as { text?: string; toolCallId?: string }[]).map(
              (p) => p.text ?? p.toolCallId,
            ),
          ].join(":"),
        ),
    );
}

test("each turn at a prompt reads the prompt and its own rows, not an earlier turn's answer", async () => {
  const from = calls(chat.options.languageModel as MockModel);
  const s = await sent();
  steps.push(answer("Mars."));
  await s.drain();
  await s.regenerate();
  steps.push(toolStep([{ id: "l1", tool: "lookup" }]), answer("Venus."));
  await s.drain();
  await s.regenerate();
  steps.push(answer("Jupiter."));
  await s.drain();
  expect(requests(from)).toEqual([
    ["user:Go."],
    ["user:Go."],
    ["user:Go.", "assistant:l1", "tool:l1"],
    ["user:Go."],
  ]);
});

test("a later turn reads only the answer a regenerated prompt kept", async () => {
  const from = calls(chat.options.languageModel as MockModel);
  const s = await sent();
  steps.push(answer("Mars."));
  await s.drain();
  await s.regenerate();
  steps.push(answer("Venus."));
  await s.drain();
  await s.t.mutation((ctx) =>
    chat.saveMessage(ctx, {
      threadId: s.ids.threadId,
      prompt: "Another?",
      generate: respond,
    }),
  );
  steps.push(answer("Jupiter."));
  await s.drain();
  expect({ request: requests(from).at(-1), rows: await s.rows() }).toEqual({
    request: ["user:Go.", "assistant:Venus.", "user:Another?"],
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Venus."],
      ["user", "success", "Another?"],
      ["assistant", "success", "Jupiter."],
    ],
  });
});

test("regenerating while the old turn streams: its reply and stream leave at once, and its later save adds nothing", async () => {
  const s = await sent();
  const held = gate();
  const began = gate();
  steps.push(
    { text: "Mars.", held: held.opened, began: began.open },
    answer("Venus."),
  );
  const first = s.drain();
  await began.opened;
  await s.regenerate();
  const replaced = await s.rows();
  const streamsReplaced = await s.t.query((ctx) =>
    ctx.runQuery(components.agent.streams.list, {
      threadId: s.ids.threadId,
      statuses: ["streaming", "finished", "aborted"],
    }),
  );
  held.open();
  await first;
  await s.drain();
  expect({ replaced, streamsReplaced, rows: await s.rows() }).toEqual({
    replaced: [["user", "success", "Go."]],
    streamsReplaced: [],
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Venus."],
    ],
  });
});

/**
 * A turn's generation whose `hold` mutation tool places its item, and for
 * `item`'s first call, then hangs, as in a job that died mid-tool.
 */
function diesAfter(item: string) {
  const began = gate();
  let hang = true;
  const hold = around(
    createTool({
      inputSchema: z.object({ item: z.string() }),
      mutation: placeRef,
    }),
    async (call, args) => {
      const out = await call();
      if (args.item === item && hang) {
        hang = false;
        began.open();
        await forever;
      }
      return out;
    },
  );
  return {
    began: began.opened,
    run: async (ctx: ActionCtx, ids: Ids, model: MockModel) => {
      const r = await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        {
          ...turnOf(ids),
          model,
          tools: { ...tools, hold },
          stopWhen: stepCountIs(6),
        },
        deltas,
      );
      await r.consumeStream();
    },
  };
}

test("a plain start() generation's step save that fails can be saved again by the app: the generation goes on", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId: promptMessageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go." }),
  );
  const answered = await t.action(async (ctx) => {
    let failOnce = false;
    const flaky = {
      ...ctx,
      runMutation: (ref: never, args: { messages?: unknown }) => {
        if (failOnce && args.messages) {
          failOnce = false;
          return Promise.reject(new Error("socket hang up"));
        }
        return ctx.runMutation(ref, args as never);
      },
    } as ActionCtx;
    const { args, save } = await chat.start(
      flaky,
      {
        promptMessageId,
        model: scripted(
          toolStep([{ id: "p0", tool: "place", input: { item: "book" } }]),
          "Done.",
        ),
      },
      { threadId },
    );
    failOnce = true;
    const r = streamText({
      ...args,
      onStepEnd: async (step) => {
        const more = step.finishReason === "tool-calls";
        await save({ step }, more).catch(() => save({ step }, more));
      },
    });
    return r.text;
  });
  const rows = (
    await t.query((ctx) =>
      ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      }),
    )
  ).page.map((m) => [m.message?.role, m.status]);
  expect({
    answered,
    rows,
    orders: (await t.run((ctx) => ctx.db.query("orders").collect())).length,
  }).toEqual({
    answered: "Done.",
    rows: [
      ["user", "success"],
      ["assistant", "success"],
      ["tool", "success"],
      ["assistant", "success"],
    ],
    orders: 1,
  });
});

test("a plain start() generation whose step save commits but whose reply is lost, failed by the app, leaves no pending message", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId: promptMessageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go." }),
  );
  await t.action(async (ctx) => {
    let loseOnce = false;
    const lossy = {
      ...ctx,
      runMutation: async (ref: never, args: { messages?: unknown }) => {
        const result = await ctx.runMutation(ref, args as never);
        if (loseOnce && args.messages) {
          loseOnce = false;
          throw new Error("socket hang up");
        }
        return result;
      },
    } as ActionCtx;
    const { args, save, fail } = await chat.start(
      lossy,
      {
        promptMessageId,
        model: scripted(
          toolStep([{ id: "p0", tool: "place", input: { item: "book" } }]),
        ),
      },
      { threadId },
    );
    loseOnce = true;
    const r = streamText({
      ...args,
      stopWhen: stepCountIs(1),
      onStepEnd: (step) => save({ step }, true).catch((e) => fail(e)),
    });
    await r.consumeStream();
  });
  const rows = (
    await t.query((ctx) =>
      ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      }),
    )
  ).page.map((m) => [m.message?.role, m.status]);
  expect(rows).toEqual([
    ["user", "success"],
    ["assistant", "success"],
    ["tool", "success"],
    ["assistant", "failed"],
  ]);
});

test.each(["call_0", "call_1"])(
  "after a retry replays step 0, a real step 1 call with id %s runs its mutation tool",
  async (stepOneId) => {
    const s = await sent();
    steps.push(
      toolStep([{ id: "call_0", tool: "lookup" }]),
      new Error("socket hang up"),
    );
    const restore = crashOnce();
    await s.drain();
    restore();
    const retried = await s.retry();
    // Step 0 replays from its rows; step 1 is a real model call, which may
    // reuse step 0's id, as providers that number calls per step do.
    steps.push(
      toolStep([{ id: stepOneId, tool: "place", input: { item: "book" } }]),
      answer("Placed."),
    );
    await s.drain();
    expect({ retried, orders: (await s.orders()).length }).toEqual({
      retried: true,
      orders: 1,
    });
  },
);

test.each([true, false])(
  "a turn's tool that runs two sub-agent generations in one step places both orders, outside the turn's generation (same sub-agent call id: %s)",
  async (sameId) => {
    // What the sub-agent's place saw of the turn's generation on its ctx.
    const inherited: unknown[] = [];
    const sub = new Agent(components.agent, {
      name: "sub",
      languageModel: chat.options.languageModel,
      tools: {
        place: around(
          createTool({
            inputSchema: z.object({ item: z.string() }),
            mutation: placeRef,
          }),
          (call, _input, ctx) => {
            const held = (ctx as { [GENERATION]?: GenerationState })[
              GENERATION
            ];
            inherited.push(held?.turn, held?.step);
            return Promise.resolve(call());
          },
        ),
      },
      stopWhen: stepCountIs(2),
    });
    const delegate = createTool({
      inputSchema: z.object({ item: z.string() }),
      execute: async (ctx, { item }): Promise<string> => {
        const { threadId } = await sub.createThread(ctx, {});
        const r = await sub.streamText(
          ctx,
          { threadId },
          {
            prompt: `place ${item}`,
            model: scripted(
              toolStep([
                {
                  id: sameId ? "call_0" : `call_${item}`,
                  tool: "place",
                  input: { item },
                },
              ]),
              "ok",
            ),
          },
        );
        await r.consumeStream();
        return r.text;
      },
    });
    job.push(async (ctx, ids) => {
      const r = await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        {
          ...turnOf(ids),
          tools: { ...tools, delegate },
          model: scripted(
            toolStep([
              { id: "d1", tool: "delegate", input: { item: "book" } },
              { id: "d2", tool: "delegate", input: { item: "pen" } },
            ]),
            "Both placed.",
          ),
        },
      );
      await r.consumeStream();
    });
    const s = await sent(custom);
    await s.drain();
    expect({
      orders: (await s.orders()).map((o) => o.item).sort(),
      inherited,
    }).toEqual({
      orders: ["book", "pen"],
      inherited: [undefined, undefined, undefined, undefined],
    });
  },
);

test("a retry of a turn its last save answered replays the answer and takes no new step, though its stopWhen now allows one", async () => {
  const again = scripted("More.");
  const run =
    (stopAt: number, model: MockModel) => async (ctx: ActionCtx, ids: Ids) => {
      const r = await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        { ...turnOf(ids), model, stopWhen: stepCountIs(stopAt) },
        deltas,
      );
      await r.consumeStream();
    };
  job.push(
    run(1, scripted(toolStep([{ id: "l1", tool: "lookup" }]))),
    run(3, again),
  );
  const s = await sent(custom);
  const restore = crashOnce();
  await s.drain();
  restore();
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    calls: calls(again),
    ran,
    rows: await s.rows(),
    retryAfter: await s.retry(),
  }).toEqual({
    retried: true,
    calls: 0,
    ran: ["lookup"],
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
    ],
    retryAfter: false,
  });
});

test("a retry after step 1's mutation tool ran, before its save, replays step 0 and runs step 1's call once under its own step, though both calls share an id", async () => {
  const again = scripted("Done.");
  const died = diesAfter("pen");
  job.push(
    async (ctx, ids) => {
      void died
        .run(
          ctx,
          ids,
          scripted(
            toolStep([{ id: "call_0", tool: "hold", input: { item: "book" } }]),
            toolStep([{ id: "call_0", tool: "hold", input: { item: "pen" } }]),
          ),
        )
        .catch(() => {});
      await died.began;
      throw new Error("job died mid-tool");
    },
    (ctx, ids) => died.run(ctx, ids, again),
  );
  const s = await sent(custom);
  await s.drain();
  const placedFirst = (await s.orders()).map((o) => o.item);
  const retried = await s.retry();
  await s.drain();
  expect({
    placedFirst,
    retried,
    secondModelCalls: calls(again),
    orders: (await s.orders()).map((o) => o.item),
    last: (await s.rows()).at(-1),
  }).toEqual({
    placedFirst: ["book", "pen"],
    retried: true,
    secondModelCalls: 1,
    orders: ["book", "pen"],
    last: ["assistant", "success", "Done."],
  });
});

test("a generateAction whose customCtx throws records its return", async () => {
  const returned: string[] = [];
  const real = scoped.component;
  const generations = new Proxy(real.generations, {
    get: (target, key) => {
      if (key === "returned") returned.push(key);
      return (target as Record<string | symbol, unknown>)[key];
    },
  });
  scoped.component = new Proxy(real, {
    get: (target, key) =>
      key === "generations"
        ? generations
        : (target as Record<string | symbol, unknown>)[key],
  });
  try {
    const s = await sent(throwingCtx);
    await s.drain();
  } finally {
    scoped.component = real;
  }
  expect(returned).toEqual(["returned"]);
});

const toolOutputs = async (s: { docs: () => Promise<MessageDoc[]> }) =>
  (await s.docs()).flatMap((m) =>
    Array.isArray(m.message?.content)
      ? m.message.content.flatMap((p) =>
          p.type === "tool-result" ? [p.output] : [],
        )
      : [],
  );

test("a middle step's rows deleted, then a retry: no step number is reused, no effect runs twice, and the deleted step drops out of replay", async () => {
  const again = scripted("Done.");
  const died = diesAfter("book");
  job.push(
    async (ctx, ids) => {
      void died
        .run(
          ctx,
          ids,
          scripted(
            toolStep([{ id: "l0", tool: "lookup" }]),
            toolStep([{ id: "l1", tool: "lookup" }]),
            toolStep([{ id: "l2", tool: "lookup" }]),
            toolStep([{ id: "p3", tool: "hold", input: { item: "book" } }]),
          ),
        )
        .catch(() => {});
      await died.began;
      throw new Error("job died mid-tool");
    },
    (ctx, ids) => died.run(ctx, ids, again),
  );
  const s = await sent(custom);
  await s.drain();
  // Step 1's assistant and tool rows.
  const middle = (await s.docs()).slice(3, 5).map((d) => d._id);
  await s.t.mutation((ctx) =>
    ctx.runMutation(components.agent.messages.deleteByIds, {
      messageIds: middle,
    }),
  );
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    calls: calls(again),
    orders: (await s.orders()).length,
    rows: await s.rows(),
  }).toEqual({
    retried: true,
    calls: 1,
    orders: 1,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
      ["assistant", "success", "Done."],
    ],
  });
});
