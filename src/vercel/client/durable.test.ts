import { beforeEach, expect, test, vi } from "vitest";
import { v } from "convex/values";
import {
  defineSchema,
  defineTable,
  makeFunctionReference,
  type ApiFromModules,
  type FunctionReference,
} from "convex/server";
import { defineTestApp } from "convex-test";
import { APICallError, type LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { stepCountIs, streamText } from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  abortStream,
  Agent,
  createThread,
  createTool,
  mockModel,
  type GenerateAction,
  type GenerateActionArgs,
} from "../index.js";
import type { MessageDoc } from "../../validators.js";
import type { ActionCtx } from "./types.js";

type MockModel = ReturnType<typeof mockModel>;
type Ids = GenerateActionArgs;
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
const failing = () => scripted(new Error("socket hang up"));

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
const ran: string[] = [];
const tools = {
  place: createTool({
    inputSchema: z.object({ item: z.string() }),
    mutation: async (ctx, { item }): Promise<string> =>
      ctx.runMutation(placeRef, { item }),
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
// The custom job's attempts, queued before the send: each thread runs its own,
// so a retry left scheduled by an earlier test runs nothing of this one's.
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
    custom: chat.generateAction({
      handler: async (ctx, ids) => {
        await jobs.get(ids.threadId)?.shift()?.(ctx as ActionCtx, ids);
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
async function text(ctx: ActionCtx, ids: Partial<Ids>, model: MockModel) {
  const r = await chat.streamText(
    ctx,
    { threadId: ids.threadId },
    { promptMessageId: ids.promptMessageId, turn: ids.turn, model },
    deltas,
  );
  await r.consumeStream();
  return r.text;
}
const plain = ({ turn: _turn, ...ids }: Ids) => ids;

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
    drain: () => t.finishAllScheduledFunctions(() => {}).catch(() => {}),
    retry: () => t.mutation((ctx) => chat.retryGeneration(ctx, ids)),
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

test("a custom start() job: a crash after a saved step, then a retry, saves and reports that step once", async () => {
  let reported = 0;
  const attempt = (model: MockModel) => async (ctx: ActionCtx, ids: Ids) => {
    const { args, save } = await chat.start(
      ctx,
      { promptMessageId: ids.promptMessageId, turn: ids.turn, model },
      {
        threadId: ids.threadId,
        usageHandler: async () => {
          reported++;
        },
      },
    );
    const r = streamText({
      ...args,
      onStepEnd: (step) => save({ step }, step.finishReason === "tool-calls"),
    });
    await r.consumeStream();
    await r.text;
  };
  const again = scripted("Found it.");
  job.push(
    attempt(
      scripted(
        toolStep([{ id: "l1", tool: "lookup" }]),
        new Error("socket hang up"),
      ),
    ),
    attempt(again),
  );
  const s = await sent(custom);
  const restore = crashOnce();
  await s.drain();
  restore();
  await s.retry();
  await s.drain();
  expect({
    calls: calls(again),
    reported,
    rows: await s.rows(),
  }).toEqual({
    calls: 1,
    reported: 2,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
      ["assistant", "success", "Found it."],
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
          promptMessageId: ids.promptMessageId,
          turn: ids.turn,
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

test("on a retry the handle's done generation replays, and a plain one runs again", async () => {
  const seen: Record<string, string> = {};
  const aAgain = scripted("A again.");
  const bAgain = scripted("B's own answer.");
  // A plain generation at its own prompt: the turn's prompt has one answer.
  let b: Ids | undefined;
  const own = async (ctx: ActionCtx, ids: Ids) => {
    b ??= {
      ...ids,
      promptMessageId: (
        await chat.saveMessage(ctx, { threadId: ids.threadId, prompt: "B?" })
      ).messageId,
    };
    return plain(b);
  };
  job.push(async (ctx, ids) => {
    const holdA = gate();
    const a = text(
      ctx,
      ids,
      scripted({ text: "A's answer.", held: holdA.opened }),
    );
    await wait(20);
    void text(
      ctx,
      await own(ctx, ids),
      scripted({ text: "B half", held: forever }),
    ).catch(() => {});
    await wait(20);
    holdA.open();
    await a;
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    const answering = text(ctx, await own(ctx, ids), bAgain).then(
      (t) => (seen.B = t),
    );
    await wait(20);
    seen.A = await text(ctx, ids, aAgain);
    await answering;
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect({
    seen,
    aCalls: calls(aAgain),
    bCalls: calls(bAgain),
  }).toEqual({
    seen: { A: "A's answer.", B: "B's own answer." },
    aCalls: 0,
    bCalls: 1,
  });
});

test("a second generation given the handle while the first is open is refused", async () => {
  const errors: string[] = [];
  job.push(async (ctx, ids) => {
    const holdA = gate();
    const a = text(ctx, ids, scripted({ text: "A.", held: holdA.opened }));
    await wait(20);
    await text(ctx, ids, scripted("B.")).catch((e: Error) =>
      errors.push(e.message),
    );
    holdA.open();
    await a;
  });
  const s = await sent(custom);
  await s.drain();
  expect({
    refused: errors.map((e) => e.includes("one generation at a time")),
    rows: await s.rows(),
  }).toEqual({
    refused: [true],
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "A."],
    ],
  });
});

test("a done generation's replay returns what the SDK returned, without running its tools again, errors included", async () => {
  const out: unknown[] = [];
  const summary = async (ctx: ActionCtx, ids: Ids, model: MockModel) => {
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      { ...ids, model },
      deltas,
    );
    await r.consumeStream();
    return {
      text: await r.text,
      usage: (await r.totalUsage).inputTokens,
      finish: (await r.steps).map((step) => step.finishReason),
      response: (await r.response).messages,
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
          "Done.",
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
    replayed: out[0],
    ran: ["lookup", "boom"],
  });
});

test("a fallback given the handle after the first generation's stream failed takes over its reply", async () => {
  let fallbackError: string | undefined;
  job.push(async (ctx, ids) => {
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      { ...ids, model: failing() },
      deltas,
    );
    await r.consumeStream({ onError: () => {} });
    await text(ctx, ids, scripted("Fallback.")).catch(
      (e: Error) => (fallbackError = e.message),
    );
  });
  const s = await sent(custom);
  await s.drain();
  expect({ fallbackError, rows: await s.rows() }).toEqual({
    fallbackError: undefined,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Fallback."],
    ],
  });
});

test("a note saved without the handle after a retryable failure does not answer the turn", async () => {
  job.push(async (ctx, ids) => {
    await text(ctx, ids, failing()).catch(() => {});
    await chat.saveMessage(ctx, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      message: { role: "assistant", content: "The model was unavailable." },
    });
  });
  const s = await sent(custom);
  await s.drain();
  const again = await s.retry();
  await s.drain();
  expect(again).toBe(true);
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

test("an answer saved with the handle after a retryable failure answers the turn", async () => {
  job.push(async (ctx, ids) => {
    await text(ctx, ids, failing()).catch(() => {});
    await chat.saveMessage(ctx, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      message: { role: "assistant", content: "Sorry, try later." },
      turn: ids.turn,
    });
    // A plain generation at its own prompt: the turn's prompt has one answer.
    const { messageId } = await chat.saveMessage(ctx, {
      threadId: ids.threadId,
      prompt: "Again?",
    });
    await text(
      ctx,
      { ...plain(ids), promptMessageId: messageId },
      failing(),
    ).catch(() => {});
  });
  const s = await sent(custom);
  await s.drain();
  const retry = await s.retry();
  expect({ retry, rows: await s.rows() }).toEqual({
    retry: false,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "failed", undefined],
      ["assistant", "success", "Sorry, try later."],
      ["user", "success", "Again?"],
      ["assistant", "failed", undefined],
    ],
  });
});

test("a note saved with the handle while the generation runs does not answer its later failure", async () => {
  job.push(async (ctx, ids) => {
    const began = gate();
    const release = gate();
    const model = mockModel({
      doStream: async () => {
        began.open();
        await release.opened;
        throw new Error("socket hang up");
      },
    }) as MockModel;
    const running = text(ctx, ids, model).catch(() => {});
    await began.opened;
    await chat.saveMessage(ctx, {
      threadId: ids.threadId,
      message: { role: "assistant", content: "Looking that up..." },
      turn: ids.turn,
    });
    release.open();
    await running;
  });
  const s = await sent(custom);
  await s.drain();
  const again = await s.retry();
  await s.drain();
  expect(again).toBe(true);
});

test("a note saved with the handle, then a rethrow: the retry's answer is the turn's last word", async () => {
  job.push(async (ctx, ids) => {
    try {
      await text(ctx, ids, failing());
    } catch (e) {
      await chat.saveMessage(ctx, {
        threadId: ids.threadId,
        message: { role: "assistant", content: "Hit a snag, retrying." },
        turn: ids.turn,
      });
      throw e;
    }
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, scripted("Real answer."));
  });
  const s = await sent(custom);
  await s.drain();
  const again = await s.retry();
  await s.drain();
  expect({
    retried: again,
    rows: await s.rows(),
    retry: await s.retry(),
  }).toEqual({
    retried: true,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Hit a snag, retrying."],
      ["assistant", "success", "Real answer."],
    ],
    retry: false,
  });
});

test("a handle used in another thread reads as missing: it neither replays nor writes the turn", async () => {
  const other: unknown[] = [];
  job.push(async (ctx, ids) => {
    await text(ctx, ids, scripted("A's answer."));
    throw new Error("crashed after answering");
  });
  job.push(async (ctx, ids) => {
    const b = await createThread(ctx, components.agent, {});
    for (const args of [{ turn: ids.turn }, ids]) {
      other.push(
        await chat
          .generateText(ctx, { threadId: b }, {
            ...args,
            model: scripted("B's answer."),
          } as never)
          .then(
            (r) => r.text,
            (e: Error) => e.message,
          ),
      );
    }
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect({ other, rows: await s.rows() }).toEqual({
    other: ["The turn ended or was retried", "The turn ended or was retried"],
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "A's answer."],
    ],
  });
});

test("a replayed step keeps its reasoning signature for the next real step", async () => {
  const prompts: unknown[] = [];
  const signed: LanguageModelV4StreamPart[] = [
    { type: "stream-start", warnings: [] },
    { type: "reasoning-start", id: "0" },
    { type: "reasoning-delta", id: "0", delta: "I should look." },
    {
      type: "reasoning-delta",
      id: "0",
      delta: "",
      providerMetadata: { anthropic: { signature: "sig-1" } },
    },
    { type: "reasoning-end", id: "0" },
    { type: "tool-call", toolCallId: "c1", toolName: "lookup", input: "{}" },
    { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
  ];
  const next = mockModel({
    doStream: async (options) => {
      prompts.push(options.prompt);
      return scripted("Found.").doStream(options);
    },
  }) as MockModel;
  job.push(async (ctx, ids) => {
    await text(ctx, ids, scripted(signed, new Error("socket hang up"))).catch(
      () => {},
    );
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, next);
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  const assistant = (
    prompts[0] as {
      role: string;
      content: { type: string; providerOptions?: unknown }[];
    }[]
  ).find((m) => m.role === "assistant");
  expect(
    assistant?.content.find((p) => p.type === "reasoning")?.providerOptions,
  ).toEqual({ anthropic: { signature: "sig-1" } });
});

test("a replayed step keeps a provider-executed tool's result for the next real step", async () => {
  const prompts: unknown[] = [];
  const searched: LanguageModelV4StreamPart[] = [
    { type: "stream-start", warnings: [] },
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
    const first = scripted(searched);
    const second = next(new Error("socket hang up"));
    let call = 0;
    const model = mockModel({
      doStream: (options) => (call++ === 0 ? first : second).doStream(options),
    }) as MockModel;
    await text(ctx, ids, model).catch(() => {});
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, next("Found."));
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect(prompts[1]).toEqual(prompts[0]);
});

const cited: LanguageModelV4StreamPart = {
  type: "source",
  sourceType: "url",
  id: "src1",
  url: "https://example.com/a",
  title: "A",
};

test("a step cut off after its mutation tool ran is saved on a retry with the sources its model streamed", async () => {
  const began = gate();
  let attempt = 0;
  const heldTools = {
    hold: createTool({
      inputSchema: z.object({ item: z.string() }),
      mutation: async (ctx, { item }): Promise<string> => {
        const out = await ctx.runMutation(placeRef, { item });
        if (++attempt === 1) {
          began.open();
          await forever;
        }
        return out;
      },
    }),
  };
  const run = (ctx: ActionCtx, ids: Ids, model: MockModel) =>
    chat
      .streamText(
        ctx,
        { threadId: ids.threadId },
        {
          promptMessageId: ids.promptMessageId,
          turn: ids.turn,
          model,
          tools: heldTools,
        },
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

test("a done step's replay returns the sources the SDK returned", async () => {
  const out: unknown[] = [];
  const srcs = async (ctx: ActionCtx, ids: Ids, model: MockModel) => {
    const r = await chat.streamText(
      ctx,
      { threadId: ids.threadId },
      { ...ids, model },
      deltas,
    );
    await r.consumeStream();
    return (await r.sources).map((x) => (x as { url?: string }).url);
  };
  job.push(async (ctx, ids) => {
    out.push(
      await srcs(
        ctx,
        ids,
        scripted([
          { type: "stream-start", warnings: [] },
          cited,
          ...answer("Cited.").slice(1),
        ]),
      ),
    );
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    out.push(await srcs(ctx, ids, scripted("unused")));
  });
  const s = await sent(custom);
  await s.drain();
  await s.retry();
  await s.drain();
  expect(out).toEqual([["https://example.com/a"], ["https://example.com/a"]]);
});

test("a non-retryable model error thrown out of the job is the turn's answer", async () => {
  job.push(async (ctx, ids) => {
    await chat.generateText(
      ctx,
      { threadId: ids.threadId },
      {
        ...ids,
        model: mockModel({
          doGenerate: async () => {
            throw new APICallError({
              message: "Bad request: context too long",
              url: "https://example.invalid",
              requestBodyValues: {},
              statusCode: 400,
              isRetryable: false,
            });
          },
        }),
      },
    );
  });
  const s = await sent(custom);
  await s.drain();
  expect(await s.retry()).toBe(false);
});

test("a non-retryable model error in a turn's generateObject or streamObject is the turn's answer", async () => {
  const badRequest = () =>
    new APICallError({
      message: "Bad request: context too long",
      url: "https://example.invalid",
      requestBodyValues: {},
      statusCode: 400,
      isRetryable: false,
    });
  const model = mockModel({
    doGenerate: async () => {
      throw badRequest();
    },
    doStream: async () => {
      throw badRequest();
    },
  });
  const schema = z.object({ a: z.string() });
  job.push(async (ctx, ids) => {
    await chat
      .generateObject(
        ctx,
        { threadId: ids.threadId },
        { ...ids, schema, model },
      )
      .catch(() => {});
  });
  const object = await sent(custom);
  await object.drain();
  job = [];
  job.push(async (ctx, ids) => {
    const r = await chat.streamObject(
      ctx,
      { threadId: ids.threadId },
      { ...ids, schema, model },
    );
    await r.object.catch(() => {});
  });
  const stream = await sent(custom);
  await stream.drain();
  expect([await object.retry(), await stream.retry()]).toEqual([false, false]);
});

test("the default job hands customCtx the thread's userId and the generation's args, as asTextAction does", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, { userId: "user-1" }),
  );
  steps.push(answer("Hi."));
  const { messageId } = await t.mutation((ctx) =>
    scoped.saveMessage(ctx, {
      threadId,
      prompt: "Go.",
      generate: makeFunctionReference<"action">(
        "chat:scopedRespond",
      ) as unknown as GenerateAction,
    }),
  );
  await t.finishAllScheduledFunctions(() => {}).catch(() => {});
  const turn = (scopedSaw.at(-1) as { llmArgs: { turn: string } }).llmArgs.turn;
  expect(scopedSaw.at(-1)).toEqual({
    target: { userId: "user-1", threadId },
    llmArgs: { promptMessageId: messageId, turn },
  });
});

test("a turn runs as its send's userId, not the thread's: customCtx's target and the reply row", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, { userId: "alice" }),
  );
  steps.push(answer("Hi."));
  await t.mutation((ctx) =>
    scoped.saveMessage(ctx, {
      threadId,
      userId: "bob",
      prompt: "Go.",
      generate: makeFunctionReference<"action">(
        "chat:scopedRespond",
      ) as unknown as GenerateAction,
    }),
  );
  await t.finishAllScheduledFunctions(() => {}).catch(() => {});
  const { page } = await t.query((ctx) =>
    ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    }),
  );
  expect({
    target: (scopedSaw.at(-1) as { target: unknown }).target,
    users: page.map((m) => [m.message?.role, m.userId]),
  }).toEqual({
    target: { userId: "bob", threadId },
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
  await wait(100);
  await s.t.mutation((ctx) =>
    ctx.runMutation(components.agent.streams.abortByOrder, {
      threadId: s.ids.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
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
  await s.t.mutation((ctx) =>
    abortStream(ctx, components.agent, {
      threadId: s.ids.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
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
  let saveError: string | undefined;
  job.push(async (ctx, ids) => {
    void chat
      .streamText(
        ctx,
        { threadId: ids.threadId },
        { ...ids, model: scripted({ text: "Old.", held: release.opened }) },
      )
      .then((r) => r.text)
      .catch((e: Error) => (saveError = e.message));
    await wait(30);
    landed.open();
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
  await wait(50);
  const row = (await s.rows()).at(-1);
  begun.open();
  await next;
  expect({ saveError, row }).toEqual({
    saveError: "The turn ended or was retried",
    row: ["assistant", "pending", undefined],
  });
});

test("a custom job that never passes its handle warns, and its turn ends unanswered", async () => {
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  job.push(async () => {});
  const s = await sent(custom);
  await s.drain();
  const warned = warn.mock.calls.some((c) =>
    String(c[0]).includes("without passing `turn`"),
  );
  warn.mockRestore();
  expect({ warned, retry: await s.retry() }).toEqual({
    warned: true,
    retry: false,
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
    GenerateActionArgs,
    null
  >;
  const scoped = new Agent<{ orgId: string }>(components.agent, {
    name: "scoped",
    languageModel: scripted(),
  });
  const withCtx = () =>
    scoped.generateAction({ customCtx: () => ({ orgId: "org" }) });
  // @ts-expect-error the job has no way to build the custom ctx
  const withoutCtx = () => scoped.generateAction({ handler: async () => {} });
  expect([ok, notAJob, typeof withCtx, typeof withoutCtx]).toEqual([
    null,
    null,
    "function",
    "function",
  ]);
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
  const again = () =>
    s.t.mutation((ctx) =>
      chat.saveMessages(ctx, {
        threadId: s.ids.threadId,
        promptMessageId: s.ids.promptMessageId,
        messages: [],
        generate: respond,
      }),
    );
  await again();
  steps.push(toolStep([{ id: "l1", tool: "lookup" }]), answer("Venus."));
  await s.drain();
  await again();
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
  await s.t.mutation((ctx) =>
    chat.saveMessages(ctx, {
      threadId: s.ids.threadId,
      promptMessageId: s.ids.promptMessageId,
      messages: [],
      generate: respond,
    }),
  );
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
  await s.t.mutation((ctx) =>
    chat.saveMessages(ctx, {
      threadId: s.ids.threadId,
      promptMessageId: s.ids.promptMessageId,
      messages: [],
      generate: respond,
    }),
  );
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

test("a turn at a row of the replaced answer is replaced with it", async () => {
  const s = await sent();
  steps.push(answer("Mars."));
  await s.drain();
  const [, mars] = await s.docs();
  const again = (promptMessageId: string) =>
    s.t.mutation((ctx) =>
      chat.saveMessages(ctx, {
        threadId: s.ids.threadId,
        promptMessageId,
        messages: [],
        generate: respond,
      }),
    );
  await again(mars._id);
  steps.push(answer("More."));
  await s.drain();
  await again(s.ids.promptMessageId);
  steps.push(answer("Venus."));
  await s.drain();
  expect(await s.rows()).toEqual([
    ["user", "success", "Go."],
    ["assistant", "success", "Venus."],
  ]);
});
