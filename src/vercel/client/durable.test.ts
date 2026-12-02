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
import { generateText, stepCountIs, streamText, tool } from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  abortStream,
  Agent,
  createThread,
  createTool,
  mockModel,
  vOnSaveMessagesArgs,
  type GenerateAction,
  type GenerateActionArgs,
} from "../index.js";
import type { MessageDoc } from "../../validators.js";
import type { ActionCtx } from "./types.js";
import { GENERATION, STEP_KEY } from "./durable.js";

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
const ran: string[] = [];
// Holds the next approved place before it runs, while a test races it.
let holding: { began: () => void; opened: Promise<void> } | undefined;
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
  approvedPlace: createTool({
    inputSchema: z.object({ item: z.string() }),
    needsApproval: true,
    mutation: async (ctx, { item }): Promise<string> => {
      const held = holding;
      holding = undefined;
      if (held) {
        held.began();
        await held.opened;
      }
      return ctx.runMutation(placeRef, { item });
    },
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
      plain(ids),
      scripted({ text: "B half", held: forever }),
    ).catch(() => {});
    await wait(20);
    holdA.open();
    await a;
    throw new Error("crashed");
  });
  job.push(async (ctx, ids) => {
    const b = text(ctx, plain(ids), bAgain).then((t) => (seen.B = t));
    await wait(20);
    seen.A = await text(ctx, ids, aAgain);
    await b;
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
    await text(ctx, plain(ids), failing()).catch(() => {});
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

const approvalOf = (docs: MessageDoc[]) =>
  docs
    .flatMap((m): { type: string; approvalId?: string }[] =>
      Array.isArray(m.message?.content) ? (m.message.content as never) : [],
    )
    .find((p) => p.type === "tool-approval-request")!.approvalId!;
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
  return { ...s, approvalId: approvalOf(await s.docs()) };
}

test("the default job: an approval continues the waiting turn through approveToolCall with the same job", async () => {
  const s = await waiting();
  const whileWaiting = await s.retry();
  await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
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

test("the app's stop of a continuation's stream stops the turn, and its ending goes to the approving Agent's hook", async () => {
  const s = await waiting();
  await s.t.mutation((ctx) =>
    approver.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  const began = gate();
  const release = gate();
  steps.push({ text: "Half", held: release.opened, began: began.open });
  const running = s.drain();
  await began.opened;
  await wait(30);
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
  expect((await s.orders()).length).toBe(1);
});

test("approving a stopped turn's request with generate throws: the turn was stopped", async () => {
  const s = await waiting();
  await s.t.mutation((ctx) =>
    abortStream(ctx, components.agent, {
      threadId: s.ids.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
  const error = await s.t
    .mutation((ctx) =>
      chat.approveToolCall(ctx, {
        threadId: s.ids.threadId,
        approvalId: s.approvalId,
        generate: respond,
      }),
    )
    .then(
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
  await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  steps.push(answer("Done."));
  await s.drain();
  expect({
    last: (await s.rows()).at(-1),
    orders: (await s.orders()).length,
  }).toEqual({ last: ["assistant", "success", "Done."], orders: 2 });
});

test("a continuation's answer saved with the handle at its own prompt answers the turn", async () => {
  job.push(async (ctx, ids) => {
    await text(ctx, ids, scripted(asking));
  });
  job.push(async (ctx, ids) => {
    await text(ctx, ids, failing()).catch(() => {});
    await chat.saveMessage(ctx, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      message: { role: "assistant", content: "Sorry, try later." },
      turn: ids.turn,
    });
  });
  const s = await waiting(custom);
  await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: custom,
    }),
  );
  await s.drain();
  expect({
    retry: await s.retry(),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retry: false,
    last: ["assistant", "success", "Sorry, try later."],
  });
});

test("a send at a failed continuation's decision replaces it: the original prompt's retry starts nothing", async () => {
  const s = await waiting();
  steps.push(new Error("socket hang up"));
  const { messageId: decision } = await s.t.mutation((ctx) =>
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
      promptMessageId: decision,
      messages: [],
      generate: respond,
    }),
  );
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

const approvalsOf = (docs: MessageDoc[]) =>
  docs
    .flatMap((m): { type: string; approvalId?: string }[] =>
      Array.isArray(m.message?.content) ? (m.message.content as never) : [],
    )
    .filter((p) => p.type === "tool-approval-request")
    .map((p) => p.approvalId!);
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
  const stopped = await s.t.mutation((ctx) =>
    ctx.runMutation(components.agent.streams.abortByOrder, {
      threadId: s.ids.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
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

test("a turn's continuations run as its send's userId: an approval's, and a new turn at a client tool's output", async () => {
  const users = { owner: "alice", sender: "bob" };
  const replies = async (s: { docs: () => Promise<MessageDoc[]> }) =>
    (await s.docs())
      .filter((m) => m.message?.role === "assistant")
      .map((m) => m.userId);
  const approved = await waiting(respond, users);
  await approved.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: approved.ids.threadId,
      approvalId: approved.approvalId,
      generate: respond,
    }),
  );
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

/** Races the turn's job, held inside its approved call, with `race`. */
async function racing(
  race: (s: Awaited<ReturnType<typeof waiting>>, decision: string) => unknown,
) {
  const s = await waiting();
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  const hold = gate();
  const began = gate();
  holding = { began: began.open, opened: hold.opened };
  steps.push(answer("Placed."));
  const job = s.drain();
  await began.opened;
  await s.t.action((ctx) =>
    text(
      ctx,
      { threadId: s.ids.threadId, promptMessageId: messageId },
      scripted("Placed too."),
    ),
  );
  await race(s, messageId);
  hold.open();
  await job;
  return { orders: (await s.orders()).length, results: await results(s) };
}

test("an approved mutation tool's call a plain continuation ran while the turn's job waited is saved once", async () => {
  expect(await racing(() => {})).toEqual({ orders: 1, results: 1 });
});

test("a save of only an approved call's result another row saved saves nothing", async () => {
  let saved: unknown;
  const outcome = await racing(async (s, decision) => {
    saved = await s.t.mutation(async (ctx) => {
      const { messages } = await chat.saveMessages(ctx, {
        threadId: s.ids.threadId,
        promptMessageId: decision,
        messages: [
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "a1",
                toolName: "approvedPlace",
                output: { type: "text", value: "placed book" },
              },
            ],
          },
        ],
      });
      return messages.length;
    });
  });
  expect({ saved, ...outcome }).toEqual({ saved: 0, orders: 1, results: 1 });
});

test("a custom job's own save of its first step after an approval keeps the approved call's result", async () => {
  const s = await waiting();
  job.push(async (ctx, { threadId, promptMessageId, turn }) => {
    const { args, save } = await chat.start(
      ctx,
      { promptMessageId, turn, model: scripted("Done.") },
      { threadId },
    );
    await generateText({
      ...args,
      onStepFinish: (step: never) => save({ step }),
    } as never);
  });
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: custom,
    }),
  );
  await s.drain();
  const saved = await results(s);
  await s.t.action((ctx) =>
    text(
      ctx,
      { threadId: s.ids.threadId, promptMessageId: messageId },
      scripted("Done again."),
    ),
  );
  expect({
    saved,
    orders: (await s.orders()).length,
    results: await results(s),
  }).toEqual({ saved: 1, orders: 1, results: 1 });
});

test("a plain agent.start job's own save of its first step after a plain approval saves its step alone, as before", async () => {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId: promptMessageId } = await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go." }),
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
      scripted(
        toolStep([
          { id: "a1", tool: "approvedPlace", input: { item: "book" } },
        ]),
      ),
    ),
  );
  const approvalId = approvalOf(await docs());
  const { messageId } = await t.mutation((ctx) =>
    chat.approveToolCall(ctx, { threadId, approvalId }),
  );
  await t.action(async (ctx) => {
    const { args, save } = await chat.start(
      ctx,
      {
        promptMessageId: messageId,
        model: mockModel({ contentSteps: [[{ type: "text", text: "Done." }]] }),
      },
      { threadId },
    );
    await generateText({
      ...args,
      onStepFinish: (step: never) => save({ step }),
    } as never);
  });
  const rows = (await docs()).map((m) => [
    m.message?.role,
    m.status,
    ...(Array.isArray(m.message?.content)
      ? m.message.content.map((p) => p.type)
      : [typeof m.message?.content]),
  ]);
  const orders = await t.run((ctx) => ctx.db.query("orders").collect());
  expect({ orders: orders.length, rows }).toEqual({
    orders: 1,
    rows: [
      ["user", "success", "string"],
      ["assistant", "success", "tool-call", "tool-approval-request"],
      ["tool", "success", "tool-approval-response"],
      ["assistant", "success", "text"],
    ],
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

test("a plain generation's two approvals with generate, one at a time: the last one starts the turn, and each call runs once", async () => {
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
          { id: "a2", tool: "approvedPlace", input: { item: "pen" } },
        ]),
      ),
    ),
  );
  const s = {
    docs: async () =>
      (
        await t.query((ctx) =>
          ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
            threadId,
            order: "asc",
          }),
        )
      ).page as MessageDoc[],
    orders: async () =>
      (await t.run((ctx) => ctx.db.query("orders").collect())).map(
        (o) => o.item,
      ),
    drain: () => t.finishAllScheduledFunctions(() => {}).catch(() => {}),
  };
  const [first, second] = approvalsOf(await s.docs());
  const from = calls(chat.options.languageModel as MockModel);
  await t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId,
      approvalId: first,
      generate: respond,
    }),
  );
  await s.drain();
  const afterFirst = {
    orders: await s.orders(),
    modelCalls: calls(chat.options.languageModel as MockModel) - from,
  };
  await t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId,
      approvalId: second,
      generate: respond,
    }),
  );
  steps.push(answer("Done."));
  await s.drain();
  expect({
    afterFirst,
    orders: await s.orders(),
    results: await results(s),
    request: requests(from),
    last: (await s.docs()).at(-1)?.text,
  }).toEqual({
    afterFirst: { orders: [], modelCalls: 0 },
    orders: ["book", "pen"],
    results: 2,
    request: [["user:Go.", "assistant:a1:a2", "tool:a1:a2"]],
    last: "Done.",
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

test("a decision with generate on a request a regenerate at the prompt replaced starts the turn, though the new reply sits between them", async () => {
  const s = await waiting();
  await s.t.mutation((ctx) =>
    chat.saveMessages(ctx, {
      threadId: s.ids.threadId,
      promptMessageId: s.ids.promptMessageId,
      messages: [],
      generate: respond,
    }),
  );
  steps.push(answer("Regenerated."));
  await s.drain();
  await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: respond,
    }),
  );
  steps.push(answer("Placed."));
  await s.drain();
  expect({
    orders: (await s.orders()).map((o) => o.item),
    last: (await s.rows()).at(-1),
  }).toEqual({
    orders: ["book"],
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
  const drain = () => t.finishAllScheduledFunctions(() => {}).catch(() => {});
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

/** Places the item unless the prompt already holds place's result. */
function placesOnce(item: string) {
  let n = 0;
  return mockModel({
    doStream: async (options) => {
      n++;
      const placed = JSON.stringify(options.prompt).includes(
        '"toolName":"place"',
      );
      const parts = placed
        ? answer("Placed.")
        : toolStep([{ id: `fresh${n}`, tool: "place", input: { item } }]);
      return {
        stream: new ReadableStream<LanguageModelV4StreamPart>({
          start(c) {
            parts.forEach((p) => c.enqueue(p));
            c.close();
          },
        }),
      };
    },
  }) as MockModel;
}
/** A custom job's attempt: agent.start, then the AI SDK's own streamText. */
const startAttempt =
  (model: MockModel, saves: (stepNumber: number) => boolean) =>
  async (ctx: ActionCtx, ids: Ids) => {
    const { args, save } = await chat.start(
      ctx,
      { promptMessageId: ids.promptMessageId, turn: ids.turn, model },
      { threadId: ids.threadId },
    );
    const r = streamText({
      ...args,
      onStepEnd: (step) =>
        saves(step.stepNumber)
          ? save({ step }, step.finishReason === "tool-calls")
          : undefined,
    });
    await r.consumeStream();
    await r.text;
  };

test("a custom start() job: a crash after step 1's mutation tool ran, before its save, then a retry, runs it once", async () => {
  const second = placesOnce("book");
  job.push(
    // The first attempt saves step 0, then crashes before saving step 1.
    startAttempt(
      scripted(
        toolStep([{ id: "l1", tool: "lookup" }]),
        toolStep([{ id: "p1", tool: "place", input: { item: "book" } }]),
        new Error("socket hang up"),
      ),
      (stepNumber) => stepNumber === 0,
    ),
    startAttempt(second, () => true),
  );
  const s = await sent(custom);
  const restore = crashOnce();
  await s.drain();
  restore();
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    secondModelCalls: calls(second),
    orders: (await s.orders()).length,
  }).toEqual({ retried: true, secondModelCalls: 1, orders: 1 });
});

test("a custom start() continuation: a crash after its first step's mutation tool ran, before its save, then a retry, runs it once", async () => {
  const s = await waiting();
  const second = placesOnce("pen");
  job.push(
    startAttempt(
      scripted(
        toolStep([{ id: "p1", tool: "place", input: { item: "pen" } }]),
        new Error("socket hang up"),
      ),
      () => false,
    ),
    startAttempt(second, () => true),
  );
  const restore = crashOnce();
  await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, {
      threadId: s.ids.threadId,
      approvalId: s.approvalId,
      generate: custom,
    }),
  );
  await s.drain();
  restore();
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    secondModelCalls: calls(second),
    orders: (await s.orders()).map((o) => o.item).sort(),
  }).toEqual({ retried: true, secondModelCalls: 1, orders: ["book", "pen"] });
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
        place: createTool({
          inputSchema: z.object({ item: z.string() }),
          mutation: async (ctx, { item }): Promise<string> => {
            const held = ctx as {
              [GENERATION]?: unknown;
              [STEP_KEY]?: unknown;
            };
            inherited.push(held[GENERATION], held[STEP_KEY]);
            return ctx.runMutation(placeRef, { item });
          },
        }),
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
          promptMessageId: ids.promptMessageId,
          turn: ids.turn,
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
