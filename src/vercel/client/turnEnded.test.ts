import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { defineSchema, makeFunctionReference } from "convex/server";
import { defineTestApp } from "convex-test";
import { APICallError, type LanguageModelV4StreamPart } from "@ai-sdk/provider";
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
  type OnSaveMessagesArgs,
} from "../index.js";

const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 1, text: 1, reasoning: 0 },
};
const answer = (text: string): LanguageModelV4StreamPart[] => [
  { type: "stream-start", warnings: [] },
  { type: "text-start", id: "t" },
  { type: "text-delta", id: "t", delta: text },
  { type: "text-end", id: "t" },
  { type: "finish", finishReason: { unified: "stop", raw: "stop" }, usage },
];
const refund: LanguageModelV4StreamPart[] = [
  { type: "stream-start", warnings: [] },
  { type: "tool-call", toolCallId: "r1", toolName: "refund", input: "{}" },
  { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
];
let steps: (LanguageModelV4StreamPart[] | Error)[] = [];
let effects: string[] = [];
let reports: OnSaveMessagesArgs[] = [];
let otherReports: OnSaveMessagesArgs[] = [];
const endings = (from = reports) =>
  from.flatMap((r) => ("ended" in r && r.ended ? [r.ended] : []));

const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
const component = app.components.agent;
const options = {
  languageModel: mockModel({
    doStream: async () => {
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
  tools: {
    refund: createTool({
      inputSchema: z.object({}),
      needsApproval: true,
      execute: async () => {
        effects.push("refund");
        return "refunded";
      },
    }),
  },
};
const heard = new Agent(component, {
  ...options,
  name: "heard",
  onSaveMessages: makeFunctionReference<"mutation">("shop:hook") as never,
});
const quiet = new Agent(component, { ...options, name: "quiet" });
const decided = new Agent(component, {
  ...options,
  name: "decided",
  tools: {
    ask: createTool({ inputSchema: z.object({}) }),
    lookup: createTool({
      inputSchema: z.object({}),
      execute: async () => {
        effects.push("lookup");
        return "found";
      },
    }),
  },
  onSaveMessages: makeFunctionReference<"mutation">("shop:hook") as never,
});
const other = new Agent(component, {
  ...options,
  name: "other",
  onSaveMessages: makeFunctionReference<"mutation">("shop:otherHook") as never,
});
const { createTest } = app.defineModules({
  shop: {
    heard: heard.generateAction(),
    quiet: quiet.generateAction(),
    other: other.generateAction(),
    approved: decided.generateAction({ toolApproval: () => "approved" }),
    denied: decided.generateAction({
      toolApproval: () => ({ type: "denied", reason: "No." }),
    }),
    hook: app.internalMutation({
      args: vOnSaveMessagesArgs,
      handler: async (_ctx, args) => {
        reports.push(args);
      },
    }),
    otherHook: app.internalMutation({
      args: vOnSaveMessagesArgs,
      handler: async (_ctx, args) => {
        otherReports.push(args);
      },
    }),
    // A job that returns without recording its return.
    noop: app.internalAction({ handler: async () => null }),
  },
});
const job = (name: string) =>
  makeFunctionReference<"action">(`shop:${name}`) as unknown as GenerateAction;

/**
 * Until restored, the heard Agent's jobs die without recording their return,
 * and with what else `also` names missing, as in a crash.
 */
function crashing(also: { messages?: string[]; generations?: string[] } = {}) {
  const real = heard.component;
  const without = <T extends object>(module: T, ...names: string[]) =>
    new Proxy(module, {
      get: (target, key) =>
        (target as Record<string | symbol, unknown>)[
          names.includes(key as string) ? "missing" : key
        ],
    });
  const hidden = {
    generations: without(
      real.generations,
      "returned",
      ...(also.generations ?? []),
    ),
    messages: without(real.messages, ...(also.messages ?? [])),
  };
  heard.component = new Proxy(real, {
    get: (target, key) =>
      (hidden as Record<string | symbol, unknown>)[key] ??
      (target as Record<string | symbol, unknown>)[key],
  });
  return () => (heard.component = real);
}

// convex-test schedules a removed function. Convex throws this error instead.
function removed(...names: string[]) {
  const { Convex: real } = globalThis as any;
  const asyncSyscall = async (op: string, args: string) => {
    const handle: string | undefined = JSON.parse(args).functionHandle;
    if (names.some((name) => handle?.endsWith(`;shop:${name}`))) {
      throw new Error("Function handle not found");
    }
    return real.asyncSyscall(op, args);
  };
  vi.stubGlobal(
    "Convex",
    new Proxy(real, {
      get: (target, key) =>
        key === "asyncSyscall" ? asyncSyscall : target[key],
    }),
  );
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(console, "warn").mockImplementation(() => {});
  steps = [];
  effects = [];
  reports = [];
  otherReports = [];
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function sent(agent: Agent = heard, name: string = agent.options.name!) {
  const t = createTest();
  const generate = job(name);
  const threadId = await t.mutation((ctx) => createThread(ctx, component, {}));
  const send = (prompt: string) =>
    t.mutation(
      async (ctx) =>
        (await agent.saveMessage(ctx, { threadId, prompt, generate }))
          .messageId,
    );
  const promptMessageId = await send("Refund me.");
  return {
    t,
    threadId,
    promptMessageId,
    send,
    drain: () => t.finishAllScheduledFunctions(vi.runAllTimers),
    retry: () => t.mutation((ctx) => agent.retryGeneration(ctx, { threadId })),
    regenerate: () =>
      t.mutation((ctx) =>
        agent.saveMessages(ctx, {
          threadId,
          promptMessageId,
          messages: [],
          generate,
        }),
      ),
    decide: (withGenerate: boolean) =>
      t.mutation(async (ctx) => {
        const { page } = await ctx.runQuery(
          component.messages.listMessagesByThreadId,
          { threadId, order: "desc" },
        );
        const { approvalId } = page
          .flatMap((m) =>
            Array.isArray(m.message?.content)
              ? (m.message.content as { type: string; approvalId: string }[])
              : [],
          )
          .find((part) => part.type === "tool-approval-request")!;
        return agent.approveToolCall(ctx, {
          threadId,
          approvalId,
          generate: withGenerate ? generate : undefined,
        });
      }),
  };
}

test("an answered turn reports it once", async () => {
  const s = await sent();
  steps.push(answer("Hello."));
  await s.drain();
  expect(endings()).toEqual([
    {
      promptMessageId: s.promptMessageId,
      outcome: "answered",
      reason: "Answered",
    },
  ]);
});

test("a turn that failed after its automatic runs reports failed once", async () => {
  const s = await sent();
  steps.push(...[1, 2, 3].map((n) => new Error(`down ${n}`)));
  await s.drain();
  expect(endings()).toEqual([
    { promptMessageId: s.promptMessageId, outcome: "failed", reason: "down 3" },
  ]);
});

test("a turn that fails at the retry cap reports exhausted", async () => {
  const s = await sent();
  steps.push(...[1, 2, 3, 4, 5].map((n) => new Error(`down ${n}`)));
  await s.drain();
  await s.retry();
  await s.drain();
  await s.retry();
  await s.drain();
  const retried = await s.retry();
  await s.drain();
  expect({ retried, outcomes: endings().map((e) => e.outcome) }).toEqual({
    retried: false,
    outcomes: ["failed", "failed", "exhausted"],
  });
});

test("a model error no retry may answer reports exhausted", async () => {
  const s = await sent();
  steps.push(
    new APICallError({
      message: "Bad request",
      url: "https://example.com",
      requestBodyValues: {},
      statusCode: 400,
    }),
  );
  await s.drain();
  const retried = await s.retry();
  expect({ retried, endings: endings() }).toEqual({
    retried: false,
    endings: [
      {
        promptMessageId: s.promptMessageId,
        outcome: "exhausted",
        reason: "Bad request",
      },
    ],
  });
});

test("a stopped turn reports stopped with the stop's reason", async () => {
  const s = await sent();
  await s.t.mutation((ctx) =>
    abortStream(ctx, component, {
      threadId: s.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
  await s.drain();
  expect(endings()).toEqual([
    {
      promptMessageId: s.promptMessageId,
      outcome: "stopped",
      reason: "Stopped by user",
    },
  ]);
});

test("a waiting turn replaced by a regenerate or a new message reports replaced", async () => {
  const s = await sent();
  steps.push(refund);
  await s.drain();
  steps.push(refund);
  await s.regenerate();
  await s.drain();
  steps.push(answer("Hello."));
  const next = await s.send("Never mind.");
  await s.drain();
  expect(endings().map((e) => [e.promptMessageId, e.outcome])).toEqual([
    [s.promptMessageId, "replaced"],
    [s.promptMessageId, "replaced"],
    [next, "answered"],
  ]);
});

test("a thread delete reports its open turn deleted", async () => {
  const s = await sent();
  await s.t.mutation((ctx) =>
    heard.deleteThreadAsync(ctx, { threadId: s.threadId }),
  );
  await s.drain();
  expect(endings()).toEqual([
    {
      promptMessageId: s.promptMessageId,
      outcome: "deleted",
      reason: "Thread deleted",
    },
  ]);
});

test("a turn waiting on an approval reports only when its continuation ends", async () => {
  const s = await sent();
  steps.push(refund);
  await s.drain();
  const waiting = endings();
  steps.push(answer("Refunded."));
  await s.decide(true);
  await s.drain();
  expect({ waiting, after: endings() }).toEqual({
    waiting: [],
    after: [
      {
        promptMessageId: s.promptMessageId,
        outcome: "answered",
        reason: "Answered",
      },
    ],
  });
});

test("a decision without generate ends the turn stopped, not answered", async () => {
  const s = await sent();
  steps.push(refund);
  await s.drain();
  await s.decide(false);
  await s.drain();
  expect(endings().map((e) => e.outcome)).toEqual(["stopped"]);
});

test("a turn with no hook reports nothing", async () => {
  const silent = await sent(quiet);
  const witness = await sent();
  steps.push(answer("One."), answer("Two."));
  await silent.drain();
  await witness.drain();
  expect(endings().map((e) => e.promptMessageId)).toEqual([
    witness.promptMessageId,
  ]);
});

test("a thread deleted through another Agent reports to the deleter's hook only", async () => {
  const s = await sent();
  await s.t.mutation((ctx) =>
    other.deleteThreadAsync(ctx, { threadId: s.threadId }),
  );
  await s.drain();
  expect({
    turns: endings(),
    deleter: endings(otherReports).map((e) => e.outcome),
  }).toEqual({ turns: [], deleter: ["deleted"] });
});

test("a job that died after its last save, before recording its return, ends its turn at the thread's next send", async () => {
  const s = await sent();
  steps.push(answer("Hello."));
  const restore = crashing();
  await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  restore();
  // Not drained: `watchJob` would notice the dead job before the send does.
  const before = endings();
  steps.push(answer("Next."), answer("Hello."));
  const next = await s.send("Next?");
  await s.drain();
  expect({
    before,
    after: Object.fromEntries(
      endings().map((e) => [e.promptMessageId, e.outcome]),
    ),
  }).toEqual({
    before: [],
    after: { [next]: "answered", [s.promptMessageId]: "answered" },
  });
});

test("a job that died after a transient failure, before recording its return, runs again at the thread's next send", async () => {
  const s = await sent();
  steps.push(new Error("socket hang up"));
  const restore = crashing();
  await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  restore();
  // Not drained: `watchJob` would notice the dead job before the send does.
  const before = endings();
  steps.push(answer("Next."), answer("Hello."));
  const next = await s.send("Next?");
  await s.drain();
  expect({
    before,
    after: Object.fromEntries(
      endings().map((e) => [e.promptMessageId, e.outcome]),
    ),
    unused: steps.length,
  }).toEqual({
    before: [],
    after: { [next]: "answered", [s.promptMessageId]: "answered" },
    unused: 0,
  });
});

test("a job that died after a transient failure, before recording its return, runs again by itself when its job is checked", async () => {
  const s = await sent();
  steps.push(new Error("socket hang up"));
  const restore = crashing();
  await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  restore();
  const before = endings();
  steps.push(answer("Hello."));
  // No send follows: `watchJob` reads the job's failed state 10 seconds
  // after it was due, and the turn runs again.
  await s.drain();
  expect({ before, after: endings().map((e) => e.outcome) }).toEqual({
    before: [],
    after: ["answered"],
  });
});

test.each([
  { gone: ["heard"], told: ["failed", "answered"] },
  { gone: ["heard", "hook"], told: ["answered"] },
])(
  "a crashed turn ends failed at the next send, which is answered, after a deploy removed $gone",
  async ({ gone, told }) => {
    const s = await sent();
    steps.push(new Error("socket hang up"));
    const restore = crashing({ messages: ["finalizeGeneration"] });
    await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
    restore();
    removed(...gone);
    steps.push(answer("Still here."));
    await s.t.mutation((ctx) =>
      other.saveMessage(ctx, {
        threadId: s.threadId,
        prompt: "Hello?",
        generate: job("other"),
      }),
    );
    await s.drain();
    const { page } = await s.t.query((ctx) =>
      ctx.runQuery(component.messages.listMessagesByThreadId, {
        threadId: s.threadId,
        order: "asc",
      }),
    );
    expect({
      replies: page
        .filter((m) => m.message?.role === "assistant")
        .map((m) => [m.status, m.text ?? m.error]),
      told: [...endings(), ...endings(otherReports)].map((e) => e.outcome),
    }).toEqual({
      replies: [
        ["failed", "Crashed"],
        ["success", "Still here."],
      ],
      told,
    });
  },
);

test("a job still queued an hour after it was due is checked once it runs, and its crash runs again", async () => {
  const held: (() => void)[] = [];
  // The scheduler is backed up: what the send queues to start at once, its
  // job included, stays pending past its due time.
  const later = globalThis.setTimeout;
  const backedUp = vi.spyOn(globalThis, "setTimeout").mockImplementation(((
    start: () => void,
    ms: number,
  ) => {
    if (ms > 0) return later(start, ms);
    held.push(start);
    return 0;
  }) as typeof setTimeout);
  const s = await sent();
  backedUp.mockRestore();
  for (let i = 0; i < 75; i++) await vi.advanceTimersByTimeAsync(60_000);
  steps.push(new Error("socket hang up"), answer("Hello."));
  const restore = crashing();
  held.forEach((start) => start());
  await s.t.finishInProgressScheduledFunctions();
  restore();
  for (let i = 0; i < 12; i++) await vi.advanceTimersByTimeAsync(10_000);
  expect(endings().map((e) => e.outcome)).toEqual(["answered"]);
});

test("a job that returned without recording its return ends its turn when its job is checked", async () => {
  await sent(heard, "noop");
  for (let i = 0; i < 6; i++) await vi.advanceTimersByTimeAsync(10_000);
  expect(endings().map((e) => e.outcome)).toEqual(["failed"]);
});

test("a continuation's job that crashed before its begin runs again at the thread's next send", async () => {
  const s = await sent();
  steps.push(refund);
  await s.drain();
  const restore = crashing({ generations: ["begin"] });
  await s.decide(true);
  await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  restore();
  // Not drained: `watchJob` would notice the dead job before the send does.
  const before = endings();
  steps.push(answer("Next."), answer("Refunded."));
  const next = await s.send("Next?");
  await s.drain();
  expect({
    before,
    after: Object.fromEntries(
      endings().map((e) => [e.promptMessageId, e.outcome]),
    ),
    unused: steps.length,
  }).toEqual({
    before: [],
    after: { [next]: "answered", [s.promptMessageId]: "answered" },
    unused: 0,
  });
});

test("a retry that finds the job succeeded reports to the retrying Agent's hook", async () => {
  const s = await sent(heard, "noop");
  // Not drained: `watchJob` would end the turn before the retry does.
  await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  const retried = await s.t.mutation((ctx) =>
    other.retryGeneration(ctx, { threadId: s.threadId }),
  );
  await s.drain();
  // The run the retry started returns without recording too, and its check
  // ends it.
  expect({
    retried,
    turns: endings().map((e) => e.outcome),
    retrier: endings(otherReports).map((e) => e.outcome),
  }).toEqual({ retried: true, turns: ["failed"], retrier: ["failed"] });
});

test("deleting a failed reply during its automatic retry delay ends the turn deleted, and nothing runs again", async () => {
  const s = await sent();
  steps.push(new Error("socket hang up"), answer("Hello."));
  await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  const replies = () =>
    s.t.query(async (ctx) =>
      (
        await ctx.runQuery(component.messages.listMessagesByThreadId, {
          threadId: s.threadId,
          order: "asc",
        })
      ).page.filter((m) => m.message?.role === "assistant"),
    );
  const [failed] = await replies();
  await s.t.mutation((ctx) =>
    heard.deleteMessage(ctx, { messageId: failed._id }),
  );
  await s.drain();
  expect({
    failed: failed.status,
    endings: endings(),
    unused: steps.length,
    replies: await replies(),
  }).toEqual({
    failed: "failed",
    endings: [
      {
        promptMessageId: s.promptMessageId,
        outcome: "deleted",
        reason: "Message deleted",
      },
    ],
    unused: 1,
    replies: [],
  });
});

const call = (toolName: string): LanguageModelV4StreamPart[] => [
  { type: "stream-start", warnings: [] },
  { type: "tool-call", toolCallId: "c1", toolName, input: "{}" },
  { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
];

test.each([
  ["approved", ["lookup"]],
  ["denied", []],
])(
  "a turn whose last step's call a policy %s reports answered",
  async (name, ran) => {
    const s = await sent(decided, name);
    steps.push(call("lookup"));
    await s.drain();
    const afterJob = endings().map((e) => e.outcome);
    steps.push(answer("Next."));
    await s.send("Next.");
    await s.drain();
    expect({
      effects,
      afterJob,
      outcomes: endings().map((e) => e.outcome),
    }).toEqual({
      effects: ran,
      afterJob: ["answered"],
      outcomes: ["answered", "answered"],
    });
  },
);

test("a client tool's call a policy approved takes its output, which starts the next turn", async () => {
  const s = await sent(decided, "approved");
  steps.push(call("ask"));
  await s.drain();
  const afterJob = endings().map((e) => e.outcome);
  steps.push(answer("Thanks."));
  await s.t.mutation((ctx) =>
    decided.addToolOutput(ctx, {
      threadId: s.threadId,
      tool: "ask",
      toolCallId: "c1",
      output: "yes",
      generate: job("approved"),
    }),
  );
  await s.drain();
  expect({ afterJob, outcomes: endings().map((e) => e.outcome) }).toEqual({
    afterJob: ["answered"],
    outcomes: ["answered", "answered"],
  });
});

test("a failed step's approval request can't be decided, and its turn runs again", async () => {
  const s = await sent();
  steps.push([
    { type: "stream-start", warnings: [] },
    { type: "tool-call", toolCallId: "r1", toolName: "refund", input: "{}" },
    { type: "error", error: new Error("overloaded") },
  ]);
  await s.t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  const refused = await s.decide(true).then(
    () => "accepted",
    (e: Error) => e.message,
  );
  steps.push(refund);
  await s.drain();
  steps.push(answer("Refunded."));
  await s.decide(true);
  await s.drain();
  expect({
    refused,
    effects,
    endings: endings().map((e) => [e.promptMessageId, e.outcome]),
  }).toEqual({
    refused: expect.stringContaining("is in a failed step"),
    effects: ["refund"],
    endings: [[s.promptMessageId, "answered"]],
  });
});
