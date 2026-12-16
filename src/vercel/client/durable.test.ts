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
  tool,
  type StepResult,
  type Tool,
  type ToolCallRepairFunction,
  type ToolExecutionOptions,
  type ToolSet,
} from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  abortStream,
  Agent,
  createThread,
  createTool,
  hasSuccessfulToolCall,
  listStreams,
  mockModel,
  vOnSaveMessagesArgs,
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
    heard: defineTable({ hook: v.string(), statuses: v.array(v.string()) }),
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
const bulkyRef = makeFunctionReference<"mutation">(
  "chat:bulky",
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
const whoRef = makeFunctionReference<"mutation">(
  "chat:who",
) as unknown as FunctionReference<
  "mutation",
  "internal",
  Record<string, never>,
  string
>;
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
// Holds the next approved place before it runs, while a test races it.
let holding: { began: () => void; opened: Promise<void> } | undefined;
// A schema whose output its own input check refuses.
const named = z
  .object({ name: z.string() })
  .transform(({ name }) => ({ item: name }));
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
  placeNamed: createTool({ inputSchema: named, mutation: placeRef }),
  lookupNamed: createTool({
    inputSchema: named,
    execute: async (_ctx, { item }) => `found ${item}`,
  }),
  boom: createTool({
    inputSchema: z.object({}),
    execute: async (): Promise<string> => {
      ran.push("boom");
      throw new Error("boom failed");
    },
  }),
  approvedPlace: around(
    createTool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      mutation: placeRef,
    }),
    async (call) => {
      const held = holding;
      holding = undefined;
      if (held) {
        held.began();
        await held.opened;
      }
      return call();
    },
  ),
  approvedWho: createTool({
    inputSchema: z.object({}),
    needsApproval: true,
    mutation: whoRef,
  }),
  // A client tool: the app answers its call with addToolOutput.
  ask: tool({ inputSchema: z.object({}) }),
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
const approver = new Agent(components.agent, {
  ...chat.options,
  name: "approver",
  onSaveMessages: makeFunctionReference<"mutation">(
    "chat:approverHeard",
  ) as unknown as FunctionReference<
    "mutation",
    "internal",
    typeof vOnSaveMessagesArgs.type
  >,
});
type Job = (ctx: ActionCtx, ids: Ids) => Promise<void>;
// The test job's attempts, queued before the send: each thread runs its own,
// so a retry left scheduled by an earlier test runs nothing of this one's.
// Like the default job, each records its return, and leaves its own failure
// to retryGeneration.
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
        runTurnJob(ctx, chat.component, ids, false, async () => {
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
    // Places an order and returns 900 KB, near a document's size limit.
    bulky: app.internalMutation({
      args: { item: v.string() },
      handler: async (ctx, order) => {
        await ctx.db.insert("orders", order);
        return "x".repeat(900_000);
      },
    }),
    who: app.internalMutation({
      args: {},
      handler: async (ctx) =>
        (await ctx.auth.getUserIdentity())?.subject ?? "anonymous",
    }),
    approverHeard: app.internalMutation({
      args: vOnSaveMessagesArgs,
      handler: async (ctx, report) => {
        await ctx.db.insert("heard", {
          hook: "approver",
          statuses: report.messages.map((m) => m.status),
        });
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

async function sent(
  generate = respond,
  users: { owner?: string; sender?: string } = {},
) {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, { userId: users.owner }),
  );
  jobs.set(threadId, job);
  const { messageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, {
      threadId,
      userId: users.sender,
      prompt: "Go.",
      generate,
    }),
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

test("a retry replays a saved tool error as an error: stopWhen and onStepEnd see the step it saved, and the model gets the saved error", async () => {
  const seen: string[][] = [];
  const run = (model: MockModel) => async (ctx: ActionCtx, ids: Ids) => {
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      {
        ...turnOf(ids),
        model,
        stopWhen: [hasSuccessfulToolCall("boom"), stepCountIs(3)],
        onStepEnd: (step) => {
          seen.push(step.content.map((part) => part.type));
        },
      },
      deltas,
    );
    await r.consumeStream();
  };
  const again = scripted("Sorry, boom is down.");
  job.push(
    run(
      scripted(toolStep([{ id: "b1", tool: "boom" }]), new Error("overloaded")),
    ),
    async (ctx, ids) => {
      seen.length = 0;
      await run(again)(ctx, ids);
    },
  );
  const s = await sent(custom);
  await s.drain();
  const retried = await s.retry();
  await s.drain();
  const prompt = (
    again as unknown as {
      doStreamCalls: { prompt: { role: string; content: unknown }[] }[];
    }
  ).doStreamCalls[0]?.prompt;
  expect({
    retried,
    seen,
    ran,
    sent: prompt
      ?.filter((message) => message.role === "tool")
      .flatMap((message) => message.content as { output: unknown }[])
      .map((part) => part.output),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    seen: [["tool-call", "tool-error"], ["text"]],
    ran: ["boom"],
    sent: [{ type: "error-text", value: "Error: boom failed" }],
    last: ["assistant", "success", "Sorry, boom is down."],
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
test.each(["lookupNamed", "placeNamed"])(
  "a replayed %s call whose schema transforms its input sends the next real step the prompt the live run sent",
  async (tool) => {
    const prompts: unknown[] = [];
    const next = (then: Step) =>
      mockModel({
        doStream: async (options) => {
          prompts.push(options.prompt);
          return scripted(then).doStream(options);
        },
      }) as MockModel;
    job.push(async (ctx, ids) => {
      const first = scripted(
        toolStep([{ id: "c1", tool, input: { name: "book" } }]),
      );
      const second = next(new Error("socket hang up"));
      let call = 0;
      const model = mockModel({
        doStream: (options) =>
          (call++ === 0 ? first : second).doStream(options),
      }) as MockModel;
      await text(ctx, ids, model).catch(() => {});
      throw new Error("crashed");
    });
    job.push(async (ctx, ids) => {
      await text(ctx, ids, next("Done."));
    });
    const s = await sent(custom);
    await s.drain();
    await s.retry();
    await s.drain();
    expect(prompts[1]).toEqual(prompts[0]);
  },
);
test.each([
  ["place", { item: "book" }],
  ["placeNamed", { name: "book" }],
])(
  "a replayed %s call its repair fixed replays as repaired, without repairing it again",
  async (tool, repairedInput) => {
    const prompts: unknown[] = [];
    let repairs = 0;
    const repairToolCall: ToolCallRepairFunction<ToolSet> = async ({
      toolCall,
    }) => {
      if (repairs++) throw new Error("repaired again");
      return { ...toolCall, input: JSON.stringify(repairedInput) };
    };
    const next = (then: Step) =>
      mockModel({
        doStream: async (options) => {
          prompts.push(options.prompt);
          return scripted(then).doStream(options);
        },
      }) as MockModel;
    const run = async (ctx: ActionCtx, ids: Partial<Ids>, model: MockModel) =>
      (
        await chat.streamText(
          ctx,
          { threadId: ids.threadId },
          { ...turnOf(ids), model, repairToolCall },
          deltas,
        )
      ).consumeStream();
    job.push(async (ctx, ids) => {
      const first = scripted(
        toolStep([{ id: "c1", tool, input: { title: "book" } }]),
      );
      const second = next(new Error("socket hang up"));
      let call = 0;
      const model = mockModel({
        doStream: (options) =>
          (call++ === 0 ? first : second).doStream(options),
      }) as MockModel;
      await run(ctx, ids, model).catch(() => {});
      throw new Error("crashed");
    });
    job.push(async (ctx, ids) => {
      await run(ctx, ids, next("Done."));
    });
    const s = await sent(custom);
    await s.drain();
    await s.retry();
    await s.drain();
    expect(repairs).toBe(1);
    expect(prompts[1]).toEqual(prompts[0]);
  },
);
test("a replayed call its repair left invalid sends the next real step the prompt the live run sent", async () => {
  const prompts: unknown[] = [];
  const repairToolCall: ToolCallRepairFunction<ToolSet> = async ({
    toolCall,
  }) => ({ ...toolCall, input: JSON.stringify({ title: "still" }) });
  const next = (then: Step) =>
    mockModel({
      doStream: async (options) => {
        prompts.push(options.prompt);
        return scripted(then).doStream(options);
      },
    }) as MockModel;
  const run = async (ctx: ActionCtx, ids: Partial<Ids>, model: MockModel) =>
    (
      await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        { ...turnOf(ids), model, repairToolCall },
        deltas,
      )
    ).consumeStream();
  job.push(async (ctx, ids) => {
    const first = scripted(
      toolStep([{ id: "c1", tool: "place", input: { title: "book" } }]),
    );
    const second = next(new Error("socket hang up"));
    let call = 0;
    const model = mockModel({
      doStream: (options) => (call++ === 0 ? first : second).doStream(options),
    }) as MockModel;
    await run(ctx, ids, model).catch(() => {});
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    await run(ctx, ids, next("Done."));
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect(prompts[1]).toEqual(prompts[0]);
});
test("a crashed step's two repaired mutation calls both replay as repaired, without repairing either again", async () => {
  const crashed = gate();
  let crashAfter: string | undefined;
  const repaired: string[] = [];
  const repairToolCall: ToolCallRepairFunction<ToolSet> = async ({
    toolCall,
  }) => {
    repaired.push(toolCall.toolCallId);
    const { title } = JSON.parse(toolCall.input) as { title: string };
    return { ...toolCall, input: JSON.stringify({ item: title }) };
  };
  const tools = {
    hold: around(
      createTool({
        inputSchema: z.object({ item: z.string() }),
        mutation: placeRef,
      }),
      async (call, { item }) => {
        const out = await call();
        if (item === crashAfter) {
          crashAfter = undefined;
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
    const doStream = model.doStream.bind(model);
    model.doStream = (o) => (prompts.push(o.prompt), doStream(o));
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      { ...turnOf(ids), model, tools, repairToolCall },
      deltas,
    );
    await r.consumeStream();
  };
  const step0: LanguageModelV4Content[] = ["h1", "h2"].map((id) => ({
    type: "tool-call",
    toolCallId: id,
    toolName: "hold",
    input: JSON.stringify({ title: id }),
  }));
  const done: LanguageModelV4Content[] = [{ type: "text", text: "Done." }];
  job.push((ctx, ids) => run(ctx, ids, [step0, done]));
  const live = await sent(custom);
  await live.drain();
  const asLive = prompts.at(-1);
  crashAfter = "h2";
  job.push(async (ctx, ids) => {
    void run(ctx, ids, [step0]).catch(() => {});
    await crashed.opened;
    throw new Error("job died mid-tool");
  });
  job.push((ctx, ids) => run(ctx, ids, [done]));
  const s = await sent(custom);
  await s.drain();
  repaired.length = 0;
  await s.retry();
  await s.drain();
  expect({
    orders: (await s.orders()).map((o) => o.item),
    repaired,
    prompt: prompts.at(-1),
  }).toEqual({ orders: ["h1", "h2"], repaired: [], prompt: asLive });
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

test("a job that swallows a failed next step whose failure report also failed leaves the turn failed, and a retry answers it", async () => {
  let down = false;
  const drop = createTool({
    inputSchema: z.object({}),
    execute: async () => {
      down = true;
      return "dropped";
    },
  });
  job.push(async (ctx, ids) => {
    const cut: ActionCtx = {
      ...ctx,
      runMutation: ((ref, args) =>
        down
          ? Promise.reject(new Error("Connection lost"))
          : ctx.runMutation(ref, args)) as ActionCtx["runMutation"],
    };
    const r = await chat.streamText(
      cut,
      { threadId: ids.threadId },
      {
        ...turnOf(ids),
        model: scripted(toolStep([{ id: "d1", tool: "drop" }]), "unused"),
        tools: { drop },
      },
    );
    await Promise.resolve(r.text).catch(() => {});
    down = false;
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, scripted("Done."));
  });
  const s = await sent(custom);
  await s.drain();
  expect((await s.rows()).at(-1)?.[1]).toBe("failed");
  expect(await s.retry()).toBe(true);
  await s.drain();
  expect((await s.rows()).at(-1)).toEqual(["assistant", "success", "Done."]);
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

test("a new turn at a prompt replaces the finished answer a plain generation saved there", async () => {
  const s = await sent();
  steps.push(answer("Mars."));
  await s.drain();
  await s.t.action(async (ctx) => {
    await chat.generateText(
      ctx,
      { threadId: s.ids.threadId },
      {
        promptMessageId: s.ids.promptMessageId,
        model: mockModel({ content: [{ type: "text", text: "Plain." }] }),
      },
    );
  });
  await s.regenerate();
  steps.push(answer("Venus."));
  await s.drain();
  expect(await s.rows()).toEqual([
    ["user", "success", "Go."],
    ["assistant", "success", "Venus."],
  ]);
});

test("a new turn at a prompt replaces a plain generation's finished answer when it is sent: stopped before its job runs, it leaves the prompt alone", async () => {
  const s = await sent();
  steps.push(answer("Mars."));
  await s.drain();
  await s.t.action((ctx) => text(ctx, s.ids, scripted("Plain.")));
  await s.regenerate();
  await s.stop();
  await s.drain();
  expect(await s.rows()).toEqual([["user", "success", "Go."]]);
});

test.each(["a turn at its reply", "a turn at a client tool's output"] as const)(
  "a plain generation with regenerate: true replaces its finished answer with what %s wrote, and their streams",
  async (at) => {
    const t = createTest();
    const threadId = await t.mutation((ctx) =>
      createThread(ctx, components.agent, {}),
    );
    const { messageId: promptMessageId } = await t.mutation((ctx) =>
      chat.saveMessage(ctx, { threadId, prompt: "Go." }),
    );
    const plain = (model: MockModel) =>
      t.action(async (ctx) => {
        const result = await chat.streamText(
          ctx,
          { threadId },
          { promptMessageId, model, regenerate: true },
          { saveStreamDeltas: true },
        );
        await result.consumeStream();
      });
    const docs = async () =>
      (
        await t.query((ctx) =>
          ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
            threadId,
            order: "asc",
          }),
        )
      ).page as MessageDoc[];
    if (at === "a turn at a client tool's output") {
      await plain(scripted(toolStep([{ id: "c1", tool: "ask" }])));
      await t.mutation((ctx) =>
        chat.addToolOutput(ctx, {
          threadId,
          tool: "ask",
          toolCallId: "c1",
          output: "yes",
          generate: respond,
        }),
      );
    } else {
      await plain(scripted("Mars."));
      const reply = (await docs()).at(-1)!;
      await t.mutation((ctx) =>
        chat.saveMessages(ctx, {
          threadId,
          promptMessageId: reply._id,
          messages: [],
          generate: respond,
        }),
      );
    }
    steps.push(answer("Venus."));
    await t.finishAllScheduledFunctions(() => {});
    await plain(scripted("Jupiter."));
    await t.finishAllScheduledFunctions(() => {});
    const streams = await t.query((ctx) =>
      ctx.runQuery(components.agent.streams.list, {
        threadId,
        statuses: ["streaming", "finished", "aborted"],
      }),
    );
    expect({
      rows: (await docs()).map((m) => [m.message?.role, m.status, m.text]),
      streams: streams.length,
    }).toEqual({
      rows: [
        ["user", "success", "Go."],
        ["assistant", "success", "Jupiter."],
      ],
      streams: 1,
    });
  },
);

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

const approvalsOf = (docs: MessageDoc[]) =>
  docs
    .flatMap((m): { type: string; approvalId?: string }[] =>
      Array.isArray(m.message?.content) ? (m.message.content as never) : [],
    )
    .filter((p) => p.type === "tool-approval-request")
    .map((p) => p.approvalId!);
const approvalOf = (docs: MessageDoc[]) => approvalsOf(docs)[0];
const asking = toolStep([
  { id: "a1", tool: "approvedPlace", input: { item: "book" } },
]);
async function waiting(
  generate = respond,
  users?: { owner?: string; sender?: string },
) {
  if (generate === respond) steps.push(asking);
  const s = await sent(generate, users);
  await s.drain();
  const approvalId = approvalOf(await s.docs());
  const approve = (job: GenerateAction | undefined = respond, by = chat) =>
    s.t.mutation((ctx) =>
      by.approveToolCall(ctx, {
        threadId: s.ids.threadId,
        approvalId,
        generate: job,
      }),
    );
  return { ...s, approvalId, approve };
}

test("the default job: an approval continues the waiting turn through approveToolCall with the same job", async () => {
  const s = await waiting();
  const whileWaiting = await s.retry();
  await s.approve();
  steps.push(answer("Done."));
  await s.drain();
  expect({
    whileWaiting,
    orders: (await s.orders()).length,
    last: (await s.rows()).at(-1),
    retry: await s.retry(),
  }).toEqual({
    whileWaiting: false,
    orders: 1,
    last: ["assistant", "success", "Done."],
    retry: false,
  });
});

test("a plain generation's client tool call at a waiting turn's prompt doesn't hold the turn's decided approval", async () => {
  const s = await waiting();
  await s.t.action(async (ctx) => {
    const r = await chat.streamText(
      ctx,
      { threadId: s.ids.threadId },
      {
        promptMessageId: s.ids.promptMessageId,
        model: scripted(toolStep([{ id: "q", tool: "ask" }])),
        tools: { ask: tool({ inputSchema: z.object({}) }) },
      },
    );
    await r.consumeStream();
  });
  await s.approve();
  steps.push(answer("Done."));
  await s.drain();
  expect((await s.rows()).at(-1)).toEqual(["assistant", "success", "Done."]);
});

test("the app's stop of a continuation's stream stops the turn, and its ending goes to the approving Agent's hook", async () => {
  const s = await waiting();
  await s.approve(respond, approver);
  const began = gate();
  const release = gate();
  steps.push({ text: "Half", held: release.opened, began: began.open });
  const running = s.drain();
  await began.opened;
  await s.streaming();
  await s.stop();
  release.open();
  await running;
  const reply = (await s.docs()).at(-1)!;
  const endings = await s.t.run((ctx) => ctx.db.query("heard").collect());
  expect({
    reply: [reply.status, reply.error],
    endings: endings
      .filter((h) => h.statuses.includes("failed"))
      .map((h) => h.hook),
    retry: await s.retry(),
  }).toEqual({
    reply: ["failed", "Stopped by user"],
    endings: ["approver"],
    retry: false,
  });
});

test("a plain continuation after a durable one crashed past its approved call does not run the call again", async () => {
  const s = await waiting();
  steps.push(new Error("socket hang up"));
  const restore = crashOnce();
  const { messageId } = await s.approve();
  await s.drain();
  restore();
  await s.t.action((ctx) =>
    text(
      ctx,
      { threadId: s.ids.threadId, promptMessageId: messageId },
      scripted("Done."),
    ),
  );
  expect((await s.orders()).length).toBe(1);
});

test("approving a stopped turn's request with generate throws: the turn was stopped", async () => {
  const s = await waiting();
  await s.stop();
  const error = await s.approve().then(
    () => "approved",
    (e: Error) => e.message,
  );
  await s.drain();
  expect({ error, orders: (await s.orders()).length }).toEqual({
    error: expect.stringContaining("The turn was stopped"),
    orders: 0,
  });
});

test("a fork's copy of a waiting turn's request is plain: its approval and its deletion leave the source turn alone", async () => {
  const s = await waiting();
  const fork = await s.t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await s.t.action((ctx) =>
    ctx.runAction(components.agent.messages.cloneThread, {
      sourceThreadId: s.ids.threadId,
      targetThreadId: fork,
    }),
  );
  const forkDocs = async () =>
    (
      await s.t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId: fork,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
  const forkApproval = approvalOf(await forkDocs());
  const { messageId: decision } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, { threadId: fork, approvalId: forkApproval }),
  );
  await s.t.action((ctx) =>
    text(
      ctx,
      { threadId: fork, promptMessageId: decision },
      scripted("Forked."),
    ),
  );
  const request = (await forkDocs()).find((m) =>
    (m.message?.content as { type: string }[]).some?.(
      (p) => p.type === "tool-approval-request",
    ),
  )!;
  await s.t.mutation((ctx) =>
    ctx.runMutation(components.agent.messages.deleteByIds, {
      messageIds: [request._id],
    }),
  );
  await s.approve();
  steps.push(answer("Done."));
  await s.drain();
  expect({
    last: (await s.rows()).at(-1),
    orders: (await s.orders()).length,
  }).toEqual({ last: ["assistant", "success", "Done."], orders: 2 });
});

test("a send at a failed continuation's decision replaces it: the original prompt's retry starts nothing", async () => {
  const s = await waiting();
  steps.push(new Error("socket hang up"));
  const { messageId: decision } = await s.approve();
  await s.drain();
  await s.regenerate(decision);
  steps.push(answer("From the decision."));
  await s.drain();
  const again = await s.retry();
  expect({
    again,
    answers: (await s.rows()).filter(
      (r) => r[0] === "assistant" && r[1] === "success" && r[2],
    ),
  }).toEqual({
    again: false,
    answers: [["assistant", "success", "From the decision."]],
  });
});

async function askingTwo() {
  steps.push(
    toolStep([
      { id: "a1", tool: "approvedPlace", input: { item: "book" } },
      { id: "a2", tool: "approvedPlace", input: { item: "pen" } },
    ]),
  );
  const s = await sent();
  await s.drain();
  const decide = (approvalId: string, generate?: GenerateAction) =>
    s.t.mutation((ctx) =>
      chat.approveToolCall(ctx, {
        threadId: s.ids.threadId,
        approvalId,
        generate,
      }),
    );
  return { ...s, ids: s.ids, approvals: approvalsOf(await s.docs()), decide };
}

test("deleting a decision leaves its call undecided and the turn waiting on its request", async () => {
  const s = await askingTwo();
  const [first, second] = s.approvals;
  const { messageId } = await s.decide(first);
  await s.t.mutation((ctx) => chat.deleteMessage(ctx, { messageId }));
  await s.decide(second, respond);
  steps.push(answer("Continued."));
  await s.drain();
  const before = (await s.rows()).at(-1);
  await s.decide(first);
  await s.drain();
  expect({
    before,
    after: (await s.rows()).at(-1),
    orders: (await s.orders()).length,
  }).toEqual({
    before: ["tool", "success", undefined],
    after: ["assistant", "success", "Continued."],
    orders: 2,
  });
});

test("generate on any decision of the step counts: the last one, without it, continues the turn", async () => {
  const s = await askingTwo();
  const [first, second] = s.approvals;
  await s.decide(first, respond);
  await s.decide(second);
  steps.push(answer("Continued."));
  await s.drain();
  expect({
    last: (await s.rows()).at(-1),
    orders: (await s.orders()).length,
  }).toEqual({ last: ["assistant", "success", "Continued."], orders: 2 });
});

test("a plain step's approvals, each decided with generate, wait for the last decision before a job answers", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(async (ctx) => {
    const r = await chat.streamText(
      ctx,
      { threadId },
      {
        prompt: "Go.",
        model: scripted(
          toolStep([
            { id: "a1", tool: "approvedPlace", input: { item: "book" } },
            { id: "a2", tool: "approvedPlace", input: { item: "pen" } },
          ]),
        ),
      },
    );
    await r.consumeStream();
  });
  const docs = async () =>
    (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
  const decide = (approvalId: string) =>
    t.mutation((ctx) =>
      chat.approveToolCall(ctx, { threadId, approvalId, generate: respond }),
    );
  const drain = () => t.finishAllScheduledFunctions(() => {});
  const [first, second] = approvalsOf(await docs());
  steps.push(answer("Placed both."));
  await decide(first);
  await drain();
  await decide(second);
  await drain();
  const orders = await t.run((ctx) => ctx.db.query("orders").collect());
  expect({
    rows: (await docs()).map((m) => [m.message?.role, m.status, m.text]),
    orders: orders.map((o) => o.item).sort(),
  }).toEqual({
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
      ["tool", "success", undefined],
      ["assistant", "success", "Placed both."],
    ],
    orders: ["book", "pen"],
  });
});

test("a continuation gets its own retries after the first segment used them", async () => {
  const s = await sent();
  for (let i = 0; i < 2; i++) {
    steps.push(new Error("socket hang up"));
    const restore = crashOnce();
    await s.drain();
    restore();
    expect(await s.retry()).toBe(true);
  }
  steps.push(asking);
  await s.drain();
  const approvalId = approvalOf(await s.docs());
  await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId,
      generate: respond,
    }),
  );
  steps.push(new Error("socket hang up"));
  const restore = crashOnce();
  await s.drain();
  restore();
  const again = await s.retry();
  steps.push(answer("Done."));
  await s.drain();
  expect({ again, last: (await s.rows()).at(-1) }).toEqual({
    again: true,
    last: ["assistant", "success", "Done."],
  });
});

test("a step ending in a client tool's call answers the turn; addToolOutput with generate starts a new turn at the output", async () => {
  steps.push(toolStep([{ id: "c1", tool: "ask" }]));
  const s = await sent();
  await s.drain();
  const stopped = await s.stop();
  await s.t.mutation((ctx) =>
    chat.addToolOutput(ctx, {
      threadId: s.ids.threadId,
      tool: "ask",
      toolCallId: "c1",
      output: "yes",
      generate: respond,
    }),
  );
  const from = calls(chat.options.languageModel as MockModel);
  steps.push(answer("Thanks."));
  await s.drain();
  expect({
    stopped,
    last: (await s.rows()).at(-1),
    request: requests(from),
  }).toEqual({
    stopped: false,
    last: ["assistant", "success", "Thanks."],
    request: [["user:Go.", "assistant:c1", "tool:c1"]],
  });
});

test("a toolApproval that asks approval for a client tool's call fails the generation, which saves no request nothing could answer", async () => {
  const t = createTest();
  const policies = [
    { ask: "user-approval" as const },
    () => "user-approval" as const,
  ];
  const outcomes = [];
  for (const toolApproval of policies) {
    const threadId = await t.mutation((ctx) =>
      createThread(ctx, components.agent, {}),
    );
    const outcome = await t.action((ctx) =>
      chat
        .generateText(
          ctx,
          { threadId },
          {
            prompt: "Ask.",
            model: mockModel({
              contentSteps: [
                [
                  {
                    type: "tool-call",
                    toolCallId: "k1",
                    toolName: "ask",
                    input: "{}",
                  },
                ],
              ],
            }),
            toolApproval,
          },
        )
        .then(
          () => "answered",
          (error: unknown) => String(error),
        ),
    );
    const docs = (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
    outcomes.push({
      outcome,
      rows: docs.map((doc) => [doc.message?.role, doc.status]),
    });
  }
  const refused = {
    outcome: expect.stringContaining(
      "The tool ask has no execute, so a call to it can't wait for approval",
    ),
    rows: [
      ["user", "success"],
      ["assistant", "failed"],
    ],
  };
  expect(outcomes).toEqual([refused, refused]);
});

test("a turn's continuations run as its send's userId: an approval's, and a new turn at a client tool's output", async () => {
  const users = { owner: "alice", sender: "bob" };
  const replies = async (s: { docs: () => Promise<MessageDoc[]> }) =>
    (await s.docs())
      .filter((m) => m.message?.role === "assistant")
      .map((m) => m.userId);
  const approved = await waiting(respond, users);
  await approved.approve();
  steps.push(answer("Done."));
  await approved.drain();
  steps.push(toolStep([{ id: "c1", tool: "ask" }]));
  const asked = await sent(respond, users);
  await asked.drain();
  await asked.t.mutation((ctx) =>
    chat.addToolOutput(ctx, {
      threadId: asked.ids.threadId,
      tool: "ask",
      toolCallId: "c1",
      output: "yes",
      generate: respond,
    }),
  );
  steps.push(answer("Thanks."));
  await asked.drain();
  expect({
    approved: await replies(approved),
    asked: await replies(asked),
  }).toEqual({
    approved: ["bob", "bob"],
    asked: ["bob", "bob"],
  });
});

const results = async (s: { docs: () => Promise<MessageDoc[]> }) =>
  (await s.docs()).flatMap((m) =>
    Array.isArray(m.message?.content)
      ? m.message.content.filter((p) => p.type === "tool-result")
      : [],
  ).length;

test("a plain continuation of an approved mutation tool's call while the turn's job waits is refused, and the job saves the call once", async () => {
  const s = await waiting();
  const { messageId } = await s.approve();
  const hold = gate();
  const began = gate();
  holding = { began: began.open, opened: hold.opened };
  steps.push(answer("Placed."));
  const job = s.drain();
  await began.opened;
  const plain = await s.t
    .action((ctx) =>
      text(
        ctx,
        { threadId: s.ids.threadId, promptMessageId: messageId },
        scripted("Placed too."),
      ),
    )
    .then(
      () => "ran",
      (e: Error) => e.message,
    );
  hold.open();
  await job;
  expect({
    plain,
    orders: (await s.orders()).length,
    results: await results(s),
  }).toEqual({
    plain: "No output generated. Check the stream for errors.",
    orders: 1,
    results: 1,
  });
});

test("a new turn at an approval's decision replaces the continuation that answered it", async () => {
  const s = await waiting();
  const { messageId: decision } = await s.approve();
  steps.push(answer("Done."));
  await s.drain();
  await s.regenerate(decision);
  steps.push(answer("Again."));
  await s.drain();
  expect({
    rows: (await s.docs()).map((m) => [
      m.message?.role,
      m.text ??
        (m.message?.content as { type: string }[]).map((p) => p.type).join(),
    ]),
    orders: (await s.orders()).length,
  }).toEqual({
    rows: [
      ["user", "Go."],
      ["assistant", "tool-call,tool-approval-request"],
      ["tool", "tool-approval-response,tool-result"],
      ["assistant", "Again."],
    ],
    orders: 1,
  });
});

test("a send at a crashed continuation's decision, after its approved call ran, does not run the call again", async () => {
  const s = await waiting();
  steps.push(new Error("socket hang up"));
  const restore = crashOnce();
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  await s.drain();
  restore();
  await s.t.mutation((ctx) =>
    chat.saveMessages(ctx, {
      threadId: s.ids.threadId,
      promptMessageId: messageId,
      messages: [],
      generate: respond,
    }),
  );
  steps.push(answer("Again."));
  await s.drain();
  expect({
    orders: (await s.orders()).length,
    results: await results(s),
    last: (await s.rows()).at(-1),
  }).toEqual({
    orders: 1,
    results: 1,
    last: ["assistant", "success", "Again."],
  });
});

test("after a newer send replaced the waiting turn, its two approvals with generate, one at a time: the last one starts the turn, and each call runs once", async () => {
  const s = await askingTwo();
  const [first, second] = s.approvals;
  await s.t.mutation((ctx) =>
    chat.saveMessage(ctx, {
      threadId: s.ids.threadId,
      prompt: "Something else.",
      generate: respond,
    }),
  );
  steps.push(answer("Other."));
  await s.drain();
  await s.decide(first, respond);
  await s.drain();
  const afterFirst = (await s.orders()).length;
  await s.decide(second, respond);
  steps.push(answer("After second."));
  await s.drain();
  expect({
    afterFirst,
    orders: (await s.orders()).map((o) => o.item),
    results: await results(s),
    answers: (await s.rows()).filter((r) => r[0] === "assistant" && r[2]),
  }).toEqual({
    afterFirst: 0,
    orders: ["book", "pen"],
    results: 2,
    answers: [
      ["assistant", "success", "After second."],
      ["assistant", "success", "Other."],
    ],
  });
});

test("two client tool calls answered one at a time with generate: the last output starts the turn", async () => {
  steps.push(
    toolStep([
      { id: "c1", tool: "ask" },
      { id: "c2", tool: "ask" },
    ]),
  );
  const s = await sent();
  await s.drain();
  const out = (toolCallId: string) =>
    s.t.mutation((ctx) =>
      chat.addToolOutput(ctx, {
        threadId: s.ids.threadId,
        tool: "ask",
        toolCallId,
        output: "yes",
        generate: respond,
      }),
    );
  const from = calls(chat.options.languageModel as MockModel);
  await out("c1");
  await s.drain();
  const afterFirst = calls(chat.options.languageModel as MockModel) - from;
  await out("c2");
  steps.push(
    toolStep([{ id: "p1", tool: "place", input: { item: "book" } }]),
    answer("Placed."),
  );
  await s.drain();
  expect({
    afterFirst,
    orders: (await s.orders()).length,
    request: requests(from)[0],
    last: (await s.rows()).at(-1),
  }).toEqual({
    afterFirst: 0,
    orders: 1,
    request: ["user:Go.", "assistant:c1:c2", "tool:c1:c2"],
    last: ["assistant", "success", "Placed."],
  });
});

test("a plain generation's step with a local and a provider-executed approval: the turn starts at the provider approval's decision, and the call runs once", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go." }),
  );
  await t.action((ctx) =>
    text(
      ctx,
      { threadId, promptMessageId: messageId },
      scripted([
        { type: "stream-start", warnings: [] },
        {
          type: "tool-call",
          toolCallId: "a1",
          toolName: "approvedPlace",
          input: '{"item":"book"}',
        },
        {
          type: "tool-call",
          toolCallId: "m1",
          toolName: "mcp_tool",
          input: "{}",
          providerExecuted: true,
        },
        { type: "tool-approval-request", approvalId: "p1", toolCallId: "m1" },
        {
          type: "finish",
          finishReason: { unified: "tool-calls", raw: "" },
          usage,
        },
      ]),
    ),
  );
  const docs = async () =>
    (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
  const orders = async () =>
    (await t.run((ctx) => ctx.db.query("orders").collect())).map((o) => o.item);
  const drain = () => t.finishAllScheduledFunctions(() => {});
  const approve = (approvalId: string) =>
    t.mutation((ctx) =>
      chat.approveToolCall(ctx, { threadId, approvalId, generate: respond }),
    );
  const local = approvalsOf(await docs()).find((id) => id !== "p1")!;
  steps.push(answer("Done."));
  await approve(local);
  await drain();
  const afterLocal = await orders();
  await approve("p1");
  await drain();
  expect({
    afterLocal,
    orders: await orders(),
    results: await results({ docs }),
    last: (await docs()).at(-1)?.text,
  }).toEqual({
    afterLocal: [],
    orders: ["book"],
    results: 1,
    last: "Done.",
  });
});

/** A turn waiting on its request, then replaced by a send at a new prompt. */
async function replacedWhileWaiting() {
  const s = await waiting();
  await s.t.mutation((ctx) =>
    chat.saveMessage(ctx, {
      threadId: s.ids.threadId,
      prompt: "Something else.",
      generate: respond,
    }),
  );
  steps.push(answer("Other."));
  await s.drain();
  return s;
}

test("a plain generation at a replaced turn's request's decision, after the decision's turn crashed past its approved call, does not run the call again", async () => {
  const s = await replacedWhileWaiting();
  steps.push(new Error("socket hang up"));
  const restore = crashOnce();
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  await s.drain();
  restore();
  await s.t.action((ctx) =>
    text(
      ctx,
      { threadId: s.ids.threadId, promptMessageId: messageId },
      scripted("Done."),
    ),
  );
  expect({
    orders: (await s.orders()).length,
    results: await results(s),
  }).toEqual({ orders: 1, results: 1 });
});

test("a send at a replaced turn's request's decision, after the decision's turn failed, answers it and runs the approved call once", async () => {
  const s = await replacedWhileWaiting();
  steps.push(new Error("socket hang up"));
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  await s.drain();
  await s.t.mutation((ctx) =>
    chat.saveMessages(ctx, {
      threadId: s.ids.threadId,
      promptMessageId: messageId,
      messages: [],
      generate: respond,
    }),
  );
  steps.push(answer("From the decision."));
  await s.drain();
  expect({
    orders: (await s.orders()).length,
    results: await results(s),
    answers: (await s.rows()).filter(
      (r) => r[0] === "assistant" && r[1] === "success" && r[2],
    ),
  }).toEqual({
    orders: 1,
    results: 1,
    answers: [
      ["assistant", "success", "From the decision."],
      ["assistant", "success", "Other."],
    ],
  });
});

test("a send at a replaced turn's request's decision, after the decision's turn answered, saves the approved call's result once", async () => {
  const s = await replacedWhileWaiting();
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  steps.push(answer("Placed."));
  await s.drain();
  await s.t.mutation((ctx) =>
    chat.saveMessages(ctx, {
      threadId: s.ids.threadId,
      promptMessageId: messageId,
      messages: [],
      generate: respond,
    }),
  );
  steps.push(answer("Again."));
  await s.drain();
  expect({
    orders: (await s.orders()).length,
    results: await results(s),
    // The order's newest reply: rows are listed by order, so "Other." at the
    // later order comes last.
    reply: (await s.rows()).filter((r) => r[0] === "assistant" && r[2]).at(-2),
  }).toEqual({
    orders: 1,
    results: 1,
    reply: ["assistant", "success", "Again."],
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

test("a plain start() generation's step saves made at once each save their step (#608)", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId: promptMessageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go." }),
  );
  const answered = await t.action(async (ctx) => {
    const { args, save } = await chat.start(
      ctx,
      {
        promptMessageId,
        model: scripted(
          toolStep([{ id: "p0", tool: "place", input: { item: "book" } }]),
          "Done.",
        ),
      },
      { threadId },
    );
    const steps: StepResult<ToolSet>[] = [];
    const r = streamText({
      ...args,
      onStepEnd: (step) => {
        steps.push(step);
      },
    });
    const text = await r.text;
    await Promise.all(
      steps.map((step) => save({ step }, step.finishReason === "tool-calls")),
    );
    return text;
  });
  const rows = (
    await t.query((ctx) =>
      ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      }),
    )
  ).page.map((m) => [m.message?.role, m.status]);
  expect({ answered, rows }).toEqual({
    answered: "Done.",
    rows: [
      ["user", "success"],
      ["assistant", "success"],
      ["tool", "success"],
      ["assistant", "success"],
    ],
  });
});

test("a plain start() generation's step save that commits but whose reply is lost can be saved again by the app: the retry returns what committed (#608)", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId: promptMessageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go." }),
  );
  const answered = await t.action(async (ctx) => {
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
    const { args, save } = await chat.start(
      lossy,
      {
        promptMessageId,
        model: scripted(
          toolStep([{ id: "p0", tool: "place", input: { item: "book" } }]),
          "Done.",
        ),
      },
      { threadId },
    );
    loseOnce = true;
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

test("calls approved one at a time with generate keep their request's step, and a later step's call reusing an id runs", async () => {
  const seen: string[] = [];
  const keyed = (needsApproval: boolean) =>
    around(
      createTool({
        inputSchema: z.object({ item: z.string() }),
        needsApproval,
        mutation: placeRef,
      }),
      (call, { item }) => {
        seen.push(item);
        return Promise.resolve(call());
      },
    );
  const own = { approvedPlace: keyed(true), place: keyed(false) };
  const attempt = (model: MockModel) => async (ctx: ActionCtx, ids: Ids) => {
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      { ...turnOf(ids), tools: own, model },
    );
    await r.consumeStream();
  };
  job.push(
    attempt(
      scripted(
        toolStep([
          { id: "a1", tool: "approvedPlace", input: { item: "book" } },
          { id: "a2", tool: "approvedPlace", input: { item: "pen" } },
        ]),
      ),
    ),
    attempt(
      scripted(
        toolStep([{ id: "a1", tool: "place", input: { item: "cup" } }]),
        "Done.",
      ),
    ),
  );
  const s = await sent(custom);
  await s.drain();
  for (const approvalId of approvalsOf(await s.docs())) {
    await s.t.mutation((ctx) =>
      chat.approveToolCall(ctx, {
        threadId: s.ids.threadId,
        approvalId,
        generate: custom,
      }),
    );
  }
  await s.drain();
  expect({
    items: seen,
    orders: (await s.orders()).map((o) => o.item),
    last: (await s.rows()).at(-1),
  }).toEqual({
    items: ["book", "pen", "cup"],
    orders: ["book", "pen", "cup"],
    last: ["assistant", "success", "Done."],
  });
});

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

test("a retry of a turn its last save answered leaves no stream open", async () => {
  let replayed!: () => void;
  const replay = new Promise<void>((resolve) => (replayed = resolve));
  const run = (model: MockModel) => async (ctx: ActionCtx, ids: Ids) => {
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      {
        ...turnOf(ids),
        model,
        // Delays prepareStep past the AI SDK's `start` part, as in Convex's
        // runtime.
        onStart: () => new Promise((resolve) => setTimeout(resolve)),
      },
      deltas,
    );
    await r.consumeStream();
  };
  job.push(run(scripted("Hello.")), async (ctx, ids) => {
    await run(scripted())(ctx, ids);
    replayed();
  });
  const s = await sent(custom);
  const restore = crashOnce();
  await s.drain();
  restore();
  expect(await s.retry()).toBe(true);
  await replay;
  const open = await s.t.query((ctx) =>
    listStreams(ctx, components.agent, { threadId: s.ids.threadId }),
  );
  expect({ open, rows: await s.rows() }).toEqual({
    open: [],
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Hello."],
    ],
  });
  await s.drain();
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

test("a step's saved result deleted, then a retry whose tool needs approval: the replayed call isn't asked for approval or run", async () => {
  const again = scripted("Done.");
  const died = diesAfter("book");
  const asking = createTool({
    inputSchema: z.object({}),
    needsApproval: true,
    execute: async () => {
      ran.push("lookup");
      return "found";
    },
  });
  job.push(
    async (ctx, ids) => {
      void died
        .run(
          ctx,
          ids,
          scripted(
            toolStep([{ id: "l0", tool: "lookup" }]),
            toolStep([{ id: "p1", tool: "hold", input: { item: "book" } }]),
          ),
        )
        .catch(() => {});
      await died.began;
      throw new Error("job died mid-tool");
    },
    async (ctx, ids) => {
      const r = await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        {
          ...turnOf(ids),
          model: again,
          tools: { ...tools, lookup: asking },
          stopWhen: stepCountIs(6),
        },
        deltas,
      );
      await r.consumeStream();
    },
  );
  const s = await sent(custom);
  await s.drain();
  const result = (await s.docs()).find((d) => d.message?.role === "tool")!;
  await s.t.mutation((ctx) =>
    ctx.runMutation(components.agent.messages.deleteByIds, {
      messageIds: [result._id],
    }),
  );
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    calls: calls(again),
    lookups: ran.filter((name) => name === "lookup").length,
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    calls: 1,
    lookups: 1,
    last: ["assistant", "success", "Done."],
  });
});

test("after a newer send replaced the waiting turn, its approved calls record under the step that asked for them, so the new turn's call reusing an id runs", async () => {
  const s = await askingTwo();
  const [first, second] = s.approvals;
  await s.t.mutation((ctx) =>
    chat.saveMessage(ctx, {
      threadId: s.ids.threadId,
      prompt: "Something else.",
      generate: respond,
    }),
  );
  steps.push(answer("Other."));
  await s.drain();
  await s.decide(first);
  await s.decide(second, respond);
  steps.push(
    toolStep([{ id: "a1", tool: "place", input: { item: "cup" } }]),
    answer("Done."),
  );
  await s.drain();
  expect({
    orders: (await s.orders()).map((o) => o.item),
    done: (await s.rows()).filter(([, , text]) => text === "Done.").length,
  }).toEqual({ orders: ["book", "pen", "cup"], done: 1 });
});

test("a continuation that dies after running its claimed approved call, before saving its result, gives the call's recorded result on retry", async () => {
  const s = await waiting();
  const real = chat.component;
  const messages = new Proxy(real.messages, {
    get: (target, key) =>
      key === "answerApprovals"
        ? (real.messages as Record<string, unknown>).missing
        : (target as Record<string | symbol, unknown>)[key],
  });
  chat.component = new Proxy(real, {
    get: (target, key) =>
      key === "messages"
        ? messages
        : (target as Record<string | symbol, unknown>)[key],
  });
  try {
    await s.approve();
    await s.drain();
  } finally {
    chat.component = real;
  }
  const retried = await s.retry();
  steps.push(answer("Done."));
  await s.drain();
  expect({
    retried,
    orders: (await s.orders()).map((o) => o.item),
    results: await results(s),
    outputs: (await s.docs()).flatMap((m) =>
      Array.isArray(m.message?.content)
        ? m.message.content.flatMap((p) =>
            p.type === "tool-result" ? [p.output] : [],
          )
        : [],
    ),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: ["book"],
    results: 1,
    outputs: [{ type: "text", value: "placed book" }],
    last: ["assistant", "success", "Done."],
  });
});

test("a continuation that dies after its approved mutation committed, then a retry without the tool, gives the call's recorded result", async () => {
  const run =
    (model: MockModel, toolSet: ToolSet = tools) =>
    async (ctx: ActionCtx, ids: Ids) => {
      const r = await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        { ...turnOf(ids), model, tools: toolSet, stopWhen: stepCountIs(3) },
        deltas,
      );
      await r.consumeStream();
    };
  const { approvedPlace: _, ...withoutPlace } = tools;
  job.push(
    run(scripted(asking)),
    run(scripted(answer("Never."))),
    run(scripted(answer("Done.")), withoutPlace),
  );
  const s = await waiting(custom);
  const real = chat.component;
  const messages = new Proxy(real.messages, {
    get: (target, key) =>
      key === "answerApprovals"
        ? (real.messages as Record<string, unknown>).missing
        : (target as Record<string | symbol, unknown>)[key],
  });
  chat.component = new Proxy(real, {
    get: (target, key) =>
      key === "messages"
        ? messages
        : (target as Record<string | symbol, unknown>)[key],
  });
  try {
    await s.approve(custom);
    await s.drain();
  } finally {
    chat.component = real;
  }
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    orders: (await s.orders()).map((o) => o.item),
    outputs: (await s.docs()).flatMap((m) =>
      Array.isArray(m.message?.content)
        ? m.message.content.flatMap((p) =>
            p.type === "tool-result" ? [p.output] : [],
          )
        : [],
    ),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: ["book"],
    outputs: [{ type: "text", value: "placed book" }],
    last: ["assistant", "success", "Done."],
  });
});

test("a continuation that dies after its approved mutation committed, then a retry whose tool lost its execute, gives the call's recorded result", async () => {
  const run =
    (model: MockModel, toolSet: ToolSet = tools) =>
    async (ctx: ActionCtx, ids: Ids) => {
      const r = await chat.streamText(
        ctx,
        { threadId: ids.threadId },
        { ...turnOf(ids), model, tools: toolSet, stopWhen: stepCountIs(3) },
        deltas,
      );
      await r.consumeStream();
    };
  const clientPlace = {
    ...tools,
    approvedPlace: tool({ inputSchema: z.object({ item: z.string() }) }),
  };
  job.push(
    run(scripted(asking)),
    run(scripted(answer("Never."))),
    run(scripted(answer("Done.")), clientPlace),
  );
  const s = await waiting(custom);
  const real = chat.component;
  const messages = new Proxy(real.messages, {
    get: (target, key) =>
      key === "answerApprovals"
        ? (real.messages as Record<string, unknown>).missing
        : (target as Record<string | symbol, unknown>)[key],
  });
  chat.component = new Proxy(real, {
    get: (target, key) =>
      key === "messages"
        ? messages
        : (target as Record<string | symbol, unknown>)[key],
  });
  try {
    await s.approve(custom);
    await s.drain();
  } finally {
    chat.component = real;
  }
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    orders: (await s.orders()).map((o) => o.item),
    outputs: (await s.docs()).flatMap((m) =>
      Array.isArray(m.message?.content)
        ? m.message.content.flatMap((p) =>
            p.type === "tool-result" ? [p.output] : [],
          )
        : [],
    ),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: ["book"],
    outputs: [{ type: "text", value: "placed book" }],
    last: ["assistant", "success", "Done."],
  });
});

test("a failed row at the request's order doesn't keep the last decision with generate from starting the turn", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go." }),
  );
  await t.action((ctx) =>
    text(
      ctx,
      { threadId, promptMessageId: messageId },
      scripted(
        toolStep([
          { id: "a1", tool: "approvedPlace", input: { item: "book" } },
        ]),
      ),
    ),
  );
  // What a plain generation's step that failed after streaming a call leaves.
  await t.mutation((ctx) =>
    ctx.runMutation(components.agent.messages.addMessages, {
      threadId,
      promptMessageId: messageId,
      messages: [
        {
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                toolCallId: "c9",
                toolName: "place",
                input: { item: "pen" },
              },
            ],
          },
          status: "failed",
          error: "socket hang up",
        },
      ],
    }),
  );
  const docs = async () =>
    (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
  const [approvalId] = approvalsOf(await docs());
  steps.push(answer("Done."));
  await t.mutation((ctx) =>
    chat.approveToolCall(ctx, { threadId, approvalId, generate: respond }),
  );
  await t.finishAllScheduledFunctions(() => {});
  expect({
    orders: (await t.run((ctx) => ctx.db.query("orders").collect())).map(
      (o) => o.item,
    ),
    last: (await docs()).at(-1)?.text,
  }).toEqual({ orders: ["book"], last: "Done." });
});

test("a step that asked for an approval and then errored leaves the turn live with its step open: a retry runs it again", async () => {
  const s = await sent();
  steps.push([
    { type: "stream-start", warnings: [] },
    {
      type: "tool-call",
      toolCallId: "a1",
      toolName: "approvedPlace",
      input: JSON.stringify({ item: "book" }),
    },
    { type: "error", error: new Error("overloaded") },
  ]);
  await s.drain();
  const retried = await s.retry();
  steps.push(answer("Done."));
  await s.drain();
  expect({
    retried,
    orders: (await s.orders()).length,
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: 0,
    last: ["assistant", "success", "Done."],
  });
});

test("a stop of the turn running a replaced turn's approved call refuses the call, though the key is the replaced turn's", async () => {
  const s = await replacedWhileWaiting();
  const hold = gate();
  const began = gate();
  holding = { began: began.open, opened: hold.opened };
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  steps.push(answer("unused"));
  const running = s.drain();
  await began.opened;
  const decision = (await s.docs()).find((d) => d._id === messageId)!;
  await s.t.mutation((ctx) =>
    abortStream(ctx, components.agent, {
      threadId: s.ids.threadId,
      order: decision.order,
      reason: "Stopped by user",
    }),
  );
  hold.open();
  await running;
  expect((await s.orders()).length).toBe(0);
});

test("a turn's job that claimed an approved mutation tool's call and died before it ran: the retry runs it once", async () => {
  const s = await waiting();
  const began = gate();
  holding = { began: began.open, opened: forever };
  job.push(async (ctx, ids) => {
    void text(ctx, ids, scripted("unused")).catch(() => {});
    await began.opened;
    throw new Error("job died mid-tool");
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, scripted("Placed."));
  });
  await s.approve(custom);
  await s.drain();
  const retried = await s.retry();
  await s.drain();
  const refusedResult = (await s.docs()).some((d) =>
    JSON.stringify(d.message ?? {}).includes(
      "started by an earlier generation",
    ),
  );
  expect({
    retried,
    orders: (await s.orders()).map((o) => o.item),
    refusedResult,
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: ["book"],
    refusedResult: false,
    last: ["assistant", "success", "Placed."],
  });
});

test("a retry after a second approval at the order saved its approved call's result continues from its own request, though both requests' calls share an id", async () => {
  const s = await waiting();
  steps.push(
    toolStep([{ id: "a1", tool: "approvedPlace", input: { item: "pen" } }]),
  );
  await s.approve();
  await s.drain();
  const [, second] = approvalsOf(await s.docs());
  steps.push(new Error("socket hang up"));
  const restore = crashOnce();
  try {
    await s.t.mutation((ctx) =>
      chat.approveToolCall(ctx, {
        threadId: s.ids.threadId,
        approvalId: second,
        generate: respond,
      }),
    );
    await s.drain();
  } finally {
    restore();
  }
  const retried = await s.retry();
  steps.push(answer("Done."));
  await s.drain();
  expect({
    retried,
    orders: (await s.orders()).map((o) => o.item),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: ["book", "pen"],
    last: ["assistant", "success", "Done."],
  });
});

test("an earlier claimant's refused run of an approved mutation call, after a retry took the call over, saved its mutation and died, leaves the next retry the recorded result", async () => {
  const s = await waiting();
  const hold = gate();
  const began = gate();
  holding = { began: began.open, opened: hold.opened };
  let first: Promise<unknown> | undefined;
  job.push(
    async (ctx, ids) => {
      first = text(ctx, ids, scripted("unused")).catch(() => {});
      await began.opened;
      throw new Error("job died mid-tool");
    },
    async (ctx, ids) => {
      await text(ctx, ids, scripted("unused"));
    },
    async (ctx, ids) => {
      await text(ctx, ids, scripted("Placed."));
    },
  );
  await s.approve(custom);
  await s.drain();
  const real = chat.component;
  const messages = new Proxy(real.messages, {
    get: (target, key) =>
      key === "answerApprovals"
        ? (real.messages as Record<string, unknown>).missing
        : (target as Record<string | symbol, unknown>)[key],
  });
  chat.component = new Proxy(real, {
    get: (target, key) =>
      key === "messages"
        ? messages
        : (target as Record<string | symbol, unknown>)[key],
  });
  try {
    await s.retry();
    await s.drain();
  } finally {
    chat.component = real;
  }
  hold.open();
  await first;
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    orders: (await s.orders()).map((o) => o.item),
    outputs: (await s.docs()).flatMap((m) =>
      Array.isArray(m.message?.content)
        ? m.message.content.flatMap((p) =>
            p.type === "tool-result" ? [p.output] : [],
          )
        : [],
    ),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    orders: ["book"],
    outputs: [{ type: "text", value: "placed book" }],
    last: ["assistant", "success", "Placed."],
  });
});

test("a plain continuation's approved mutation tool runs as the signed-in caller", async () => {
  const t = createTest().withIdentity({ subject: "alice" });
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId: promptMessageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Who?" }),
  );
  const docs = async () =>
    (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
  await t.action((ctx) =>
    text(
      ctx,
      { threadId, promptMessageId },
      scripted(toolStep([{ id: "w1", tool: "approvedWho" }])),
    ),
  );
  const approvalId = approvalOf(await docs());
  const { messageId } = await t.mutation((ctx) =>
    chat.approveToolCall(ctx, { threadId, approvalId }),
  );
  await t.action((ctx) =>
    text(ctx, { threadId, promptMessageId: messageId }, scripted("Done.")),
  );
  const outputs = (await docs()).flatMap((m) =>
    Array.isArray(m.message?.content)
      ? m.message.content.flatMap((p) =>
          p.type === "tool-result" ? [p.output] : [],
        )
      : [],
  );
  expect(outputs).toEqual([{ type: "text", value: "alice" }]);
});

/** A turn's generation with `bulky`, a mutation tool that returns 900 KB. */
function bulkyRun(stopWhen?: (event: { steps: any[] }) => boolean) {
  const bulky = createTool({
    inputSchema: z.object({ item: z.string() }),
    mutation: bulkyRef,
  });
  return async (ctx: ActionCtx, ids: Ids, model: MockModel) => {
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      {
        ...turnOf(ids),
        model,
        tools: { ...tools, bulky },
        stopWhen: stopWhen ?? stepCountIs(6),
      },
      deltas,
    );
    await r.consumeStream();
  };
}
const threeBulky = toolStep(
  ["b1", "b2", "b3"].map((id) => ({ id, tool: "bulky", input: { item: id } })),
);

test("a step whose three mutation tool results total 2.7 MB saves one tool message per result, each value in file storage", async () => {
  job.push((ctx, ids) => bulkyRun()(ctx, ids, scripted(threeBulky, "Done.")));
  const s = await sent(custom);
  await s.drain();
  const docs = await s.docs();
  expect({
    rows: await s.rows(),
    orders: (await s.orders()).length,
    // Each saved value is empty: its text is in the file its URL names.
    values: docs
      .filter((d) => d.message?.role === "tool")
      .map((d) => {
        const content = d.message!.content as {
          output?: { value?: unknown };
        }[];
        return content.map((part) => part.output?.value);
      }),
    files: docs.map((d) => d.fileIds?.length ?? 0),
  }).toEqual({
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
      ["tool", "success", undefined],
      ["tool", "success", undefined],
      ["assistant", "success", "Done."],
    ],
    orders: 3,
    values: [[""], [""], [""]],
    files: [0, 0, 1, 1, 1, 0],
  });
});

test("a retry replays a saved step whose mutation tool results were moved to file storage: stopWhen gets each result whole and no mutation runs again", async () => {
  const lengths: number[][] = [];
  const stopWhen = ({ steps }: { steps: any[] }) => {
    lengths.push(
      steps.map((step) =>
        step.toolResults.reduce(
          (sum: number, result: { output: unknown }) =>
            sum + String(result.output).length,
          0,
        ),
      ),
    );
    return steps.length >= 6;
  };
  job.push(
    (ctx, ids) =>
      bulkyRun(stopWhen)(
        ctx,
        ids,
        scripted(threeBulky, new Error("socket hang up")),
      ),
    async (ctx, ids) => {
      lengths.length = 0;
      await bulkyRun(stopWhen)(ctx, ids, scripted("Done."));
    },
  );
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect({
    lengths,
    orders: (await s.orders()).length,
    last: (await s.rows()).at(-1),
  }).toEqual({
    // The AI SDK asks stopWhen after the replayed step, which has tool
    // calls, and not after the answer.
    lengths: [[2_700_000]],
    orders: 3,
    last: ["assistant", "success", "Done."],
  });
});

test("a retry that can't read a saved step's stored tool result fails the generation its begin opened", async () => {
  const finalized: unknown[] = [];
  let thrown: unknown;
  job.push(
    (ctx, ids) =>
      bulkyRun()(ctx, ids, scripted(threeBulky, new Error("socket hang up"))),
    async (ctx, ids) => {
      // The mutations the retry runs after its begin: finalizeGeneration in
      // component/messages.ts is the one that takes a `generation` and a
      // `result`.
      const runMutation = ctx.runMutation.bind(ctx);
      ctx.runMutation = (async (fn: never, a: Record<string, unknown>) => {
        if (a.generation !== undefined && a.result !== undefined) {
          finalized.push(a.result);
        }
        return runMutation(fn, a as never);
      }) as typeof ctx.runMutation;
      // File storage answers the retry's read of the stored value with an
      // error.
      ctx.storage.get = async () => {
        throw new Error("A stored tool result could not be read");
      };
      await bulkyRun()(ctx, ids, scripted("unused")).catch((error: unknown) => {
        thrown = error;
      });
    },
  );
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect({ thrown: String(thrown), finalized }).toMatchObject({
    thrown: expect.stringContaining("A stored tool result could not be read"),
    finalized: [{ status: "failed" }],
  });
});
