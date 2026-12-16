import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { ConvexError, v } from "convex/values";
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
import { convertUint8ArrayToBase64 } from "@ai-sdk/provider-utils";
import { stepCountIs } from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  abortStream,
  Agent,
  createThread,
  createTool,
  mockModel,
  type GenerateAction,
} from "../index.js";
import type { MessageDoc } from "../../validators.js";
import type { ActionCtx } from "./types.js";
import { limitDocumentSize } from "./setup.test.js";
import { STARTED_ELSEWHERE } from "./approvalClaims.js";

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
const call = (
  toolName: string,
  input: object = {},
  toolCallId = `${toolName}1`,
): LanguageModelV4StreamPart[] => [
  { type: "stream-start", warnings: [] },
  {
    type: "tool-call",
    toolCallId,
    toolName,
    input: JSON.stringify(input),
  },
  { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
];
// A step's parts, an error the model call throws, a stream that sends
// some parts and then errors, as a dropped connection does, or parts the
// model picks from its prompt.
type Step =
  | LanguageModelV4StreamPart[]
  | Error
  | { parts: LanguageModelV4StreamPart[]; cut: Error }
  | ((prompt: LanguageModelV4Prompt) => Promise<LanguageModelV4StreamPart[]>);
let steps: Step[] = [];
let modelCalls = 0;
let lookups = 0;
// Armed, the next lookup's output fails its generation after the tool ran:
// its step is cut off before its save.
let cutAfterLookup = false;
// How many context reads throw next, as a failed search does.
let contextFails = 0;
/** Each request to the payment API: the key it sent and the amount. */
let charges: [string, number][] = [];
let cutAfterCharge = false;
let repairs = 0;
/** What transfers sent, which a transfer over 100 in all needs approval for. */
let spent = 0;
let transfers = 0;
// The planned job's step limit, read as each of its attempts starts.
let stepLimit = 3;

const app = defineTestApp({
  schema: defineSchema({ orders: defineTable({ item: v.string() }) }),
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
const chat = new Agent(components.agent, {
  name: "chat",
  languageModel: mockModel({
    doStream: async ({ prompt }) => {
      modelCalls++;
      const queued = steps.shift() ?? new Error("no step queued");
      const step = typeof queued === "function" ? await queued(prompt) : queued;
      if (step instanceof Error) throw step;
      const parts = [...(Array.isArray(step) ? step : step.parts)];
      return {
        stream: new ReadableStream<LanguageModelV4StreamPart>({
          async pull(c) {
            const part = parts.shift();
            if (part) c.enqueue(part);
            else if (Array.isArray(step)) c.close();
            else c.error(step.cut);
          },
        }),
      };
    },
  }),
  tools: {
    place: createTool({
      inputSchema: z.object({ item: z.string() }),
      mutation: placeRef,
    }),
    approvedLookup: createTool({
      inputSchema: z.object({}),
      needsApproval: true,
      execute: async () => {
        lookups++;
        return "found";
      },
    }),
    approvedPlace: createTool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      mutation: placeRef,
    }),
    charge: createTool({
      inputSchema: z.object({ amount: z.number() }),
      execute: async (_ctx, { amount }, { idempotencyKey }) => {
        charges.push([await idempotencyKey(), amount]);
        return "charged";
      },
      toModelOutput: () => {
        if (cutAfterCharge) {
          cutAfterCharge = false;
          throw new Error("cut off");
        }
        return { type: "text", value: "charged" };
      },
    }),
    limitedCharge: createTool({
      inputSchema: z.object({ amount: z.number() }),
      needsApproval: async () => charges.length > 0,
      execute: async (_ctx, { amount }, { idempotencyKey }) => {
        charges.push([await idempotencyKey(), amount]);
        return "charged";
      },
      toModelOutput: () => {
        if (cutAfterCharge) {
          cutAfterCharge = false;
          throw new Error("cut off");
        }
        return { type: "text", value: "charged" };
      },
    }),
    approvedCharge: createTool({
      inputSchema: z.object({ amount: z.number() }),
      needsApproval: true,
      execute: async (_ctx, { amount }, { idempotencyKey }) => {
        charges.push([await idempotencyKey(), amount]);
        return "charged";
      },
    }),
    transfer: createTool({
      inputSchema: z.object({ amount: z.number() }),
      needsApproval: async (_ctx, { amount }) => spent + amount > 100,
      execute: async (_ctx, { amount }) => {
        transfers++;
        spent += amount;
        return "sent";
      },
    }),
    lookup: createTool({
      inputSchema: z.object({}),
      execute: async () => {
        lookups++;
        return "found";
      },
      toModelOutput: () => {
        if (cutAfterLookup) {
          cutAfterLookup = false;
          throw new Error("cut off");
        }
        return { type: "text", value: "found" };
      },
    }),
  },
  stopWhen: stepCountIs(3),
  contextHandler: async (_ctx, { allMessages }) => {
    if (contextFails > 0) {
      contextFails--;
      throw new Error("embedding fetch failed");
    }
    return allMessages;
  },
});
const { createTest } = app.defineModules({
  chat: {
    respond: chat.generateAction(),
    manual: chat.generateAction({ retryFailures: false }),
    repaired: chat.generateAction({
      repairToolCall: async ({ toolCall }) => ({
        ...toolCall,
        toolName: "lookup",
      }),
    }),
    planned: chat.generateAction({
      prepareCall: async () => ({ stopWhen: stepCountIs(stepLimit) }),
    }),
    // Its policy asks for approval of any lookup after the first.
    policed: chat.generateAction({
      toolApproval: {
        lookup: () => (lookups > 0 ? "user-approval" : undefined),
      },
    }),
    unset: chat.generateAction({ toolApproval: { approvedCharge: undefined } }),
    repairedCharge: chat.generateAction({
      repairToolCall: async ({ toolCall }) => ({
        ...toolCall,
        toolName: "charge",
        input: JSON.stringify({ amount: ++repairs }),
      }),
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
  makeFunctionReference<"action">(`chat:${name}`) as unknown as GenerateAction;

beforeEach(() => {
  vi.useFakeTimers();
  limitDocumentSize();
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(console, "warn").mockImplementation(() => {});
  steps = [];
  modelCalls = 0;
  lookups = 0;
  cutAfterLookup = false;
  contextFails = 0;
  charges = [];
  cutAfterCharge = false;
  repairs = 0;
  spent = 0;
  transfers = 0;
  stepLimit = 3;
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

async function sent(name = "respond") {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.mutation((ctx) =>
    chat.saveMessage(ctx, { threadId, prompt: "Go.", generate: job(name) }),
  );
  const assistantDocs = async () =>
    (
      (
        await t.query((ctx) =>
          ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
            threadId,
            order: "asc",
          }),
        )
      ).page as MessageDoc[]
    ).filter((m) => m.message?.role === "assistant");
  /** A storage URL's bytes, as the deployment serves them. */
  const served = async (url: string) => {
    const sha256 = decodeURIComponent(url.split("/api/storage/")[1] ?? "");
    const bytes = await t.run(async (ctx) => {
      const [file] = (await ctx.db.system.query("_storage").collect()).filter(
        (f) => f.sha256 === sha256,
      );
      return file && (await (await ctx.storage.get(file._id))?.arrayBuffer());
    });
    return bytes && new Uint8Array(bytes);
  };
  // A replayed step's generated file is downloaded from its URL.
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const bytes = await served(
      String(input instanceof Request ? input.url : input),
    );
    return bytes ? new Response(bytes) : new Response(null, { status: 404 });
  });
  const approvalId = async () => {
    const docs = (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId,
          order: "asc",
        }),
      )
    ).page as MessageDoc[];
    const request = docs
      .flatMap((m): { type: string; approvalId?: string }[] =>
        Array.isArray(m.message?.content) ? (m.message.content as never) : [],
      )
      .find((p) => p.type === "tool-approval-request")!;
    return request.approvalId!;
  };
  return {
    t,
    threadId,
    /** Runs what is due now, and nothing that waits for a delay. */
    now: () => t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1)),
    /** Runs what is due once `ms` pass, and nothing later. */
    after: async (ms: number) => {
      vi.advanceTimersByTime(ms);
      await t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
    },
    /** Runs everything, however far in the future. */
    drain: () => t.finishAllScheduledFunctions(vi.runAllTimers),
    approvalId,
    approve: async () => {
      const id = await approvalId();
      await t.mutation((ctx) =>
        chat.approveToolCall(ctx, {
          threadId,
          approvalId: id,
          generate: job(name),
        }),
      );
    },
    replies: async () =>
      (
        (
          await t.query((ctx) =>
            ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
              threadId,
              order: "asc",
            }),
          )
        ).page as MessageDoc[]
      )
        .filter((m) => m.message?.role === "assistant")
        .map((m) => [m.status, m.text]),
    orders: () => t.run((ctx) => ctx.db.query("orders").collect()),
    /** Each generated file the replies hold, and whether a reply owns it. */
    files: async () =>
      Promise.all(
        (await assistantDocs()).flatMap((doc) =>
          (Array.isArray(doc.message?.content)
            ? (doc.message.content as { type: string; data?: unknown }[])
            : []
          )
            .filter((part) => part.type === "file")
            .map(async ({ data }) => {
              const bytes =
                typeof data === "string" && data.startsWith("https://")
                  ? await served(data)
                  : undefined;
              return {
                picture:
                  !!bytes && convertUint8ArrayToBase64(bytes) === picture,
                owned: (doc.fileIds ?? []).length,
              };
            }),
        ),
      ),
    /** The files nothing owns, which an app's cleanup would delete. */
    unused: async () =>
      (
        await t.query((ctx) =>
          ctx.runQuery(components.agent.files.getFilesToDelete, {
            paginationOpts: { cursor: null, numItems: 10 },
            lastTouchedBefore: Date.now(),
          }),
        )
      ).page.length,
    retry: () => t.mutation((ctx) => chat.retryGeneration(ctx, { threadId })),
    failReply: async () => {
      const [reply] = (
        await t.query((ctx) =>
          ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
            threadId,
            order: "asc",
            statuses: ["pending"],
          }),
        )
      ).page;
      await t.mutation((ctx) =>
        chat.finalizeMessage(ctx, {
          messageId: reply._id,
          result: { status: "failed", error: "Cancelled" },
        }),
      );
    },
    stop: () =>
      t.mutation((ctx) =>
        abortStream(ctx, components.agent, {
          threadId,
          order: 0,
          reason: "Stopped by user",
        }),
      ),
  };
}

test("a model stream that broke partway runs again, its reply failed until then", async () => {
  const s = await sent();
  steps.push(
    {
      parts: answer("Half an answer").slice(0, 3),
      cut: new Error("terminated"),
    },
    answer("Hello."),
  );
  await s.now();
  const between = await s.replies();
  await s.drain();
  expect({ between, after: await s.replies(), modelCalls }).toEqual({
    between: [["failed", "Half an "]],
    after: [["success", "Hello."]],
    modelCalls: 2,
  });
});

test("a failed context read runs again by itself after the delay", async () => {
  const s = await sent();
  contextFails = 1;
  steps.push(answer("Hello."));
  await s.now();
  const between = await s.replies();
  await s.drain();
  expect({ between, after: await s.replies(), modelCalls }).toEqual({
    between: [["failed", undefined]],
    after: [["success", "Hello."]],
    modelCalls: 1,
  });
});

test("a mutation tool runs once across an automatic retry", async () => {
  const s = await sent();
  steps.push(
    call("place", { item: "book" }),
    new Error("socket hang up"),
    answer("Placed."),
  );
  await s.drain();
  expect({
    modelCalls,
    orders: (await s.orders()).length,
    replies: await s.replies(),
  }).toEqual({
    modelCalls: 3,
    orders: 1,
    replies: [
      ["success", undefined],
      ["success", "Placed."],
    ],
  });
});

test("a mutation tool runs once when the app fails the reply during its step", async () => {
  const s = await sent();
  // As a model does: it calls the tool until its prompt has the result.
  const placeOnce = async (prompt: LanguageModelV4Prompt) =>
    prompt.some((m) => m.role === "tool")
      ? answer("Placed.")
      : call("place", { item: "book" });
  steps.push(
    async (prompt) => {
      await s.failReply();
      return placeOnce(prompt);
    },
    placeOnce,
    placeOnce,
  );
  await s.drain();
  expect({ modelCalls, orders: (await s.orders()).length }).toEqual({
    modelCalls: 2,
    orders: 1,
  });
});

test("a replayed call that ran isn't asked for approval again when its needsApproval now says yes", async () => {
  const s = await sent();
  spent = 50;
  steps.push(
    call("transfer", { amount: 40 }),
    new Error("socket hang up"),
    answer("Sent."),
  );
  await s.drain();
  expect({ transfers, last: (await s.replies()).at(-1) }).toEqual({
    transfers: 1,
    last: ["success", "Sent."],
  });
});

test("a replayed call that ran isn't asked for approval again when the call's toolApproval now says yes", async () => {
  const s = await sent("policed");
  steps.push(call("lookup"), new Error("socket hang up"), answer("Found."));
  await s.drain();
  expect({ lookups, last: (await s.replies()).at(-1) }).toEqual({
    lookups: 1,
    last: ["success", "Found."],
  });
});

test("a toolApproval entry left undefined still asks the tool's needsApproval", async () => {
  const s = await sent("unset");
  steps.push(call("approvedCharge", { amount: 9 }));
  await s.drain();
  expect({ charges, asked: !!(await s.approvalId()) }).toEqual({
    charges: [],
    asked: true,
  });
});

test("a plain call's toolApproval entry left undefined still asks the tool's needsApproval", async () => {
  const s = await sent();
  steps.push(call("approvedCharge", { amount: 9 }));
  const approvals = await s.t.action(async (ctx) => {
    const result = await chat.streamText(
      ctx as unknown as ActionCtx,
      { threadId: s.threadId },
      { prompt: "Pay.", toolApproval: { approvedCharge: undefined } },
    );
    await result.consumeStream();
    return (await result.steps).flatMap((step) =>
      step.content.filter((part) => part.type === "tool-approval-request"),
    ).length;
  });
  expect({ charges, approvals }).toEqual({ charges: [], approvals: 1 });
});

test("a retry that returns with its step still open leaves the turn failed, for retryGeneration", async () => {
  const s = await sent("planned");
  steps.push(call("lookup"), new Error("socket hang up"), answer("Found."));
  await s.now();
  stepLimit = 1;
  await s.drain();
  const failed = (await s.replies()).at(-1)![0];
  stepLimit = 3;
  const retried = await s.retry();
  await s.drain();
  expect({ failed, retried, last: (await s.replies()).at(-1) }).toEqual({
    failed: "failed",
    retried: true,
    last: ["success", "Found."],
  });
});

test("a retry after a saved step's tool result was deleted doesn't run that call again", async () => {
  const s = await sent("manual");
  let prompt: LanguageModelV4Prompt = [];
  steps.push(call("lookup"), new Error("socket hang up"), async (p) => {
    prompt = p;
    return answer("Found.");
  });
  await s.drain();
  const { page } = await s.t.query((ctx) =>
    ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
      threadId: s.threadId,
      order: "asc",
    }),
  );
  const result = page.find((m) => m.message?.role === "tool")!;
  await s.t.mutation((ctx) =>
    chat.deleteMessage(ctx, { messageId: result._id }),
  );
  const retried = await s.retry();
  await s.drain();
  expect({
    retried,
    lookups,
    output: prompt
      .flatMap((m) => (m.role === "tool" ? m.content : []))
      .map((p) => p.type === "tool-result" && p.output.type),
    last: (await s.replies()).at(-1),
  }).toEqual({
    retried: true,
    lookups: 1,
    output: ["error-text"],
    last: ["success", "Found."],
  });
});

test("a step cut off after an execute tool ran waits for retryGeneration", async () => {
  const s = await sent();
  cutAfterLookup = true;
  steps.push(call("lookup"), answer("Found."));
  await s.drain();
  const before = { modelCalls, lookups, replies: await s.replies() };
  const retried = await s.retry();
  await s.drain();
  expect({ before, retried, replies: await s.replies() }).toEqual({
    before: { modelCalls: 1, lookups: 1, replies: [["failed", undefined]] },
    retried: true,
    replies: [["success", "Found."]],
  });
});

test("the reply fails after the last automatic retry, and retryGeneration still runs it", async () => {
  const s = await sent();
  steps.push(...[1, 2, 3].map((n) => new Error(`down ${n}`)), answer("Hello."));
  await s.drain();
  const failed = { modelCalls, replies: await s.replies() };
  const retried = await s.retry();
  await s.drain();
  expect({ failed, retried, modelCalls, replies: await s.replies() }).toEqual({
    failed: { modelCalls: 3, replies: [["failed", undefined]] },
    retried: true,
    modelCalls: 4,
    replies: [["success", "Hello."]],
  });
});

test("retryGeneration during the delay runs the job at once, and only once", async () => {
  const s = await sent();
  steps.push(new Error("socket hang up"), answer("Hello."), answer("Twice."));
  await s.now();
  const retried = await s.retry();
  await s.now();
  const soon = await s.replies();
  await s.drain();
  expect({ retried, soon, modelCalls }).toEqual({
    retried: true,
    soon: [["success", "Hello."]],
    modelCalls: 2,
  });
});

test("retryGeneration during the delay doesn't use up the next automatic run", async () => {
  const s = await sent();
  steps.push(new Error("down 1"), new Error("down 2"), answer("Hello."));
  await s.now();
  const retried = await s.retry();
  await s.now();
  const waiting = { modelCalls, replies: await s.replies() };
  await s.after(10_000);
  expect({ retried, waiting, modelCalls, replies: await s.replies() }).toEqual({
    retried: true,
    waiting: { modelCalls: 2, replies: [["failed", undefined]] },
    modelCalls: 3,
    replies: [["success", "Hello."]],
  });
});

test("a stop during the delay keeps the text and the job never runs again", async () => {
  const s = await sent();
  steps.push(
    {
      parts: answer("Half an answer").slice(0, 3),
      cut: new Error("terminated"),
    },
    answer("Hello."),
  );
  await s.now();
  await s.stop();
  await s.drain();
  expect({ modelCalls, replies: await s.replies() }).toEqual({
    modelCalls: 1,
    replies: [["failed", "Half an "]],
  });
});

test("a ConvexError, like AI Budget's refusal, waits for retryGeneration", async () => {
  const refused = await sent();
  steps.push(new ConvexError({ kind: "AIBudgetLimit", reason: "Over" }));
  steps.push(answer("Hello."));
  await refused.drain();
  const before = modelCalls;
  const retried = await refused.retry();
  await refused.drain();
  expect({
    before,
    retried,
    replies: await refused.replies(),
  }).toEqual({
    before: 1,
    retried: true,
    replies: [["success", "Hello."]],
  });
});

test("retryFailures: false leaves a failure to retryGeneration", async () => {
  const s = await sent("manual");
  steps.push(new Error("socket hang up"), answer("Hello."));
  await s.drain();
  const afterFailure = modelCalls;
  const retried = await s.retry();
  await s.drain();
  expect({ afterFailure, retried, replies: await s.replies() }).toEqual({
    afterFailure: 1,
    retried: true,
    replies: [["success", "Hello."]],
  });
});

test("a repaired call of an execute tool waits for retryGeneration", async () => {
  const s = await sent("repaired");
  cutAfterLookup = true;
  steps.push(call("lookUp"), call("lookUp"), answer("Found."));
  await s.drain();
  expect({ modelCalls, lookups }).toEqual({ modelCalls: 1, lookups: 1 });
});

test("a timeout runs again by itself, even after a step that ran an execute tool", async () => {
  const s = await sent();
  steps.push(
    call("lookup"),
    new DOMException("The operation timed out.", "TimeoutError"),
    answer("Found."),
  );
  await s.drain();
  expect({ modelCalls, lookups, replies: await s.replies() }).toEqual({
    modelCalls: 3,
    lookups: 1,
    replies: [
      ["success", undefined],
      ["success", "Found."],
    ],
  });
});

/**
 * Until restored, a job dies where its generation fails, reporting nothing:
 * no return, no failure, and its stream left streaming, as in a crash.
 */
function crashing(
  also: {
    messages?: string[];
    threads?: string[];
    /** Functions that work this many times before the crash. */
    streams?: Record<string, number>;
  } = {},
) {
  const real = chat.component;
  const left = { ...also.streams };
  const without = <T extends object>(module: T, ...names: string[]) =>
    new Proxy(module, {
      get: (target, key) =>
        (target as Record<string | symbol, unknown>)[
          names.includes(key as string) ? "missing" : key
        ],
    });
  const hidden = {
    generations: without(real.generations, "returned"),
    messages: without(
      real.messages,
      "finalizeGeneration",
      ...(also.messages ?? []),
    ),
    streams: new Proxy(without(real.streams, "fail", "finish"), {
      get: (target, key) =>
        typeof key === "string" && key in left && left[key]-- <= 0
          ? undefined
          : (target as Record<string | symbol, unknown>)[key],
    }),
    threads: without(real.threads, ...(also.threads ?? [])),
  };
  chat.component = new Proxy(real, {
    get: (target, key) =>
      (hidden as Record<string | symbol, unknown>)[key] ??
      (target as Record<string | symbol, unknown>)[key],
  });
  return () => (chat.component = real);
}

test("a job that crashed mid-stream runs again by itself", async () => {
  const s = await sent();
  steps.push(
    {
      parts: answer("Half an answer").slice(0, 3),
      cut: new Error("terminated"),
    },
    answer("Hello."),
  );
  const restore = crashing();
  await s.now();
  restore();
  await s.drain();
  expect({ modelCalls, replies: await s.replies() }).toEqual({
    modelCalls: 2,
    replies: [["success", "Hello."]],
  });
});

test("a job that crashed after a mutation tool ran runs again, the mutation once", async () => {
  const s = await sent();
  steps.push(
    call("place", { item: "book" }),
    { parts: answer("Placed.").slice(0, 3), cut: new Error("terminated") },
    answer("Placed."),
  );
  const restore = crashing();
  await s.now();
  restore();
  await s.drain();
  expect({
    orders: (await s.orders()).length,
    last: (await s.replies()).at(-1),
  }).toEqual({ orders: 1, last: ["success", "Placed."] });
});

test.each(["an execute tool ran in its step", "it set retryFailures: false"])(
  "a crash ends the reply failed and waits for retryGeneration when %s",
  async (why) => {
    const manual = why.startsWith("it set");
    const s = await sent(manual ? "manual" : "respond");
    cutAfterLookup = !manual;
    steps.push(
      manual
        ? { parts: answer("Half").slice(0, 3), cut: new Error("cut") }
        : call("lookup"),
    );
    const restore = crashing();
    await s.now();
    restore();
    const ran = { lookups, modelCalls };
    steps.push(answer("Found."));
    await s.drain();
    expect({
      lookups,
      modelCalls,
      last: (await s.replies()).at(-1)![0],
    }).toEqual({ ...ran, last: "failed" });
    steps = manual ? steps : [call("lookup"), answer("Found.")];
    expect(await s.retry()).toBe(true);
    await s.drain();
    expect((await s.replies()).at(-1)).toEqual(["success", "Found."]);
  },
);

test("a rerun that crashed before it began its reply is noticed too", async () => {
  const s = await sent();
  steps.push(
    {
      parts: answer("Half an answer").slice(0, 3),
      cut: new Error("terminated"),
    },
    answer("Hello."),
  );
  let restore = crashing();
  await s.now();
  restore();
  restore = crashing({ threads: ["getThread"] });
  await s.after(10 * 60_000);
  await s.after(2_000);
  restore();
  await s.drain();
  expect({ modelCalls, replies: await s.replies() }).toEqual({
    modelCalls: 2,
    replies: [["success", "Hello."]],
  });
});

test("a crash after an approved execute tool ran waits for retryGeneration", async () => {
  const s = await sent();
  steps.push(call("approvedLookup"));
  await s.drain();
  await s.approve();
  const restore = crashing({ messages: ["answerApprovals"] });
  await s.now();
  restore();
  steps.push(answer("Done."));
  await s.drain();
  const crashed = { lookups, modelCalls, last: (await s.replies()).at(-1)![0] };
  expect(await s.retry()).toBe(true);
  await s.drain();
  expect({ crashed, lookups, last: (await s.replies()).at(-1) }).toEqual({
    crashed: { lookups: 1, modelCalls: 1, last: "failed" },
    lookups: 1,
    last: ["success", "Done."],
  });
});

const startedElsewhere = { type: "error-text", value: STARTED_ELSEWHERE };
const docsOf = async (s: Awaited<ReturnType<typeof sent>>) =>
  (
    await s.t.query((ctx) =>
      ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
        threadId: s.threadId,
        order: "asc",
      }),
    )
  ).page as MessageDoc[];
type AnyPart = { type: string; output?: unknown };
const savedResults = async (s: Awaited<ReturnType<typeof sent>>) =>
  (await docsOf(s))
    .flatMap((m): AnyPart[] =>
      Array.isArray(m.message?.content) ? (m.message.content as never) : [],
    )
    .filter((p) => p.type === "tool-result")
    .map((p) => p.output);
const givenResults = (prompt: LanguageModelV4Prompt) =>
  prompt.flatMap((m) =>
    Array.isArray(m.content)
      ? (m.content as AnyPart[]).flatMap((p) =>
          p.type === "tool-result" ? [p.output] : [],
        )
      : [],
  );

test("a durable turn's retry after a crash past its approved execute call saves the stand-in result, and a later turn's model gets it", async () => {
  const s = await sent();
  steps.push(call("approvedLookup"));
  await s.drain();
  await s.approve();
  const restore = crashing({ messages: ["answerApprovals"] });
  await s.now();
  restore();
  let retryGot: unknown[] = [];
  steps.push(async (prompt) => {
    retryGot = givenResults(prompt);
    return answer("Done.");
  });
  await s.drain();
  expect(await s.retry()).toBe(true);
  await s.drain();
  const saved = await savedResults(s);
  let laterGot: unknown[] = [];
  steps.push(async (prompt) => {
    laterGot = givenResults(prompt);
    return answer("Later.");
  });
  await s.t.mutation((ctx) =>
    chat.saveMessage(ctx, {
      threadId: s.threadId,
      prompt: "Again.",
      generate: job("respond"),
    }),
  );
  await s.drain();
  expect({ lookups, retryGot, saved, laterGot }).toEqual({
    lookups: 1,
    retryGot: [startedElsewhere],
    saved: [startedElsewhere],
    laterGot: [startedElsewhere],
  });
});

test("a plain continuation of a durable turn's request, after an earlier one died past its approved execute call, saves the stand-in result", async () => {
  const s = await sent();
  steps.push(call("approvedLookup"));
  await s.drain();
  const approvalId = await s.approvalId();
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, { threadId: s.threadId, approvalId }),
  );
  const continueAt = () =>
    s.t.action(async (ctx) => {
      const result = await chat.streamText(
        ctx as unknown as ActionCtx,
        { threadId: s.threadId },
        { promptMessageId: messageId },
      );
      await result.consumeStream();
    });
  const restore = crashing({ messages: ["answerApprovals"] });
  await continueAt().catch(() => {});
  restore();
  steps.push(answer("Done."));
  await continueAt();
  expect({ lookups, saved: await savedResults(s) }).toEqual({
    lookups: 1,
    saved: [startedElsewhere],
  });
});

test("a continuation after a deploy made an approved mutation tool an execute tool saves the stand-in result, not running it again", async () => {
  const s = await sent();
  steps.push(call("approvedPlace", { item: "book" }));
  await s.drain();
  const approvalId = await s.approvalId();
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, { threadId: s.threadId, approvalId }),
  );
  let executed = 0;
  const redeployed = new Agent(components.agent, {
    name: "chat",
    languageModel: chat.options.languageModel,
    tools: {
      approvedPlace: createTool({
        inputSchema: z.object({ item: z.string() }),
        needsApproval: true,
        execute: async () => {
          executed++;
          return "placed";
        },
      }),
    },
  });
  const continueWith = (agent: Agent) =>
    s.t.action(async (ctx) => {
      const result = await agent.streamText(
        ctx as unknown as ActionCtx,
        { threadId: s.threadId },
        { promptMessageId: messageId },
      );
      await result.consumeStream();
    });
  const restore = crashing({ messages: ["answerApprovals"] });
  await continueWith(chat).catch(() => {});
  restore();
  steps.push(answer("Done."));
  await continueWith(redeployed);
  expect({
    orders: (await s.orders()).length,
    executed,
    saved: await savedResults(s),
  }).toEqual({ orders: 1, executed: 0, saved: [startedElsewhere] });
});

test("a retry runs the charge its crashed step started with the same key and input", async () => {
  const s = await sent();
  cutAfterCharge = true;
  steps.push(call("charge", { amount: 5 }));
  const restore = crashing();
  await s.now();
  restore();
  await s.drain();
  // Asked again, the model would charge another amount under another id.
  const next = async (prompt: LanguageModelV4Prompt) =>
    prompt.some((m) => m.role === "tool")
      ? answer("Paid.")
      : call("charge", { amount: 7 }, "charge2");
  steps.push(next, next);
  expect(await s.retry()).toBe(true);
  await s.drain();
  expect(charges).toEqual([
    [expect.any(String), 5],
    [charges[0][0], 5],
  ]);
});

test("a retry never asks approval for a charge its crashed step started", async () => {
  const s = await sent();
  cutAfterCharge = true;
  steps.push(call("limitedCharge", { amount: 5 }));
  const restore = crashing();
  await s.now();
  restore();
  await s.drain();
  steps.push(answer("Paid."));
  expect(await s.retry()).toBe(true);
  await s.drain();
  expect((await s.replies()).at(-1)).toEqual(["success", "Paid."]);
  expect(charges).toEqual([
    [expect.any(String), 5],
    [charges[0][0], 5],
  ]);
});

test("a retry runs a repaired charge with that repair's input", async () => {
  const s = await sent("repairedCharge");
  cutAfterCharge = true;
  steps.push(call("pay", { amount: 5 }));
  const restore = crashing();
  await s.now();
  restore();
  await s.drain();
  steps.push(answer("Paid."));
  expect(await s.retry()).toBe(true);
  await s.drain();
  expect(charges).toEqual([
    [expect.any(String), 1],
    [charges[0][0], 1],
  ]);
});

test("each charge has its own key: in a step, in a later step that reuses its id, and in another turn", async () => {
  const s = await sent();
  const charging = (...calls: [string, number][]) =>
    [
      { type: "stream-start", warnings: [] },
      ...calls.map(([toolCallId, amount]) => ({
        type: "tool-call",
        toolCallId,
        toolName: "charge",
        input: JSON.stringify({ amount }),
      })),
      {
        type: "finish",
        finishReason: { unified: "tool-calls", raw: "" },
        usage,
      },
    ] as LanguageModelV4StreamPart[];
  steps.push(charging(["a", 1], ["b", 2]), charging(["a", 3]), answer("Paid."));
  await s.drain();
  steps.push(charging(["a", 4]), answer("Paid again."));
  await s.t.mutation((ctx) =>
    chat.saveMessage(ctx, {
      threadId: s.threadId,
      prompt: "Again.",
      generate: job("respond"),
    }),
  );
  await s.drain();
  expect(charges.map(([, amount]) => amount)).toEqual([1, 2, 3, 4]);
  expect(new Set(charges.map(([key]) => key)).size).toBe(4);
});

test("a plain generation's charge has no key, and the tool's error says why", async () => {
  const s = await sent();
  const threadId = await s.t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  steps.push(call("charge", { amount: 1 }), answer("Sorry."));
  const errors = await s.t.action(async (ctx) => {
    const result = await chat.streamText(
      ctx as unknown as ActionCtx,
      { threadId },
      { prompt: "Pay." },
    );
    await result.consumeStream();
    return (await result.steps).flatMap((step) =>
      step.content.flatMap((part) =>
        part.type === "tool-error" ? [String(part.error)] : [],
      ),
    );
  });
  expect({ charges, errors }).toEqual({
    charges: [],
    errors: [expect.stringContaining("idempotencyKey needs a durable")],
  });
});

test("an approved charge's key is its approval's, in a plain continuation too", async () => {
  const s = await sent();
  steps.push(call("approvedCharge", { amount: 9 }));
  await s.drain();
  const approvalId = await s.approvalId();
  const { messageId } = await s.t.mutation((ctx) =>
    chat.approveToolCall(ctx, { threadId: s.threadId, approvalId }),
  );
  steps.push(answer("Paid."));
  await s.t.action(async (ctx) => {
    const result = await chat.streamText(
      ctx as unknown as ActionCtx,
      { threadId: s.threadId },
      { promptMessageId: messageId },
    );
    await result.consumeStream();
  });
  expect(charges).toEqual([[`${s.threadId}:${approvalId}`, 9]]);
});

test("a charge's key never answers a mutation call whose id ends like it", async () => {
  const s = await sent();
  steps.push(
    [
      { type: "stream-start", warnings: [] },
      call("charge", { amount: 1 }, "a")[1],
      call("place", { item: "book" }, "a:key")[1],
      {
        type: "finish",
        finishReason: { unified: "tool-calls", raw: "" },
        usage,
      },
    ],
    answer("Done."),
  );
  await s.drain();
  expect({
    charges: charges.length,
    orders: (await s.orders()).length,
  }).toEqual({ charges: 1, orders: 1 });
});

// A generated picture past the 1 MiB a document holds, once base64 encoded.
const picture = convertUint8ArrayToBase64(
  Uint8Array.from({ length: 800_000 }, (_, i) => i % 251),
);
const pictured = (
  parts: LanguageModelV4StreamPart[],
): LanguageModelV4StreamPart[] => [
  parts[0],
  {
    type: "file",
    mediaType: "image/png",
    data: { type: "data", data: picture },
  },
  ...parts.slice(1),
];

test("a step's generated file past a document's size is saved in file storage", async () => {
  const s = await sent();
  steps.push(pictured(answer("Here.")));
  await s.now();
  expect({ replies: await s.replies(), files: await s.files() }).toEqual({
    replies: [["success", "Here."]],
    files: [{ picture: true, owned: 1 }],
  });
});

test("a mutation tool runs once in a step with a generated file past a document's size, and its retry replays the file", async () => {
  const s = await sent();
  const placeOnce = async (prompt: LanguageModelV4Prompt) =>
    prompt.some((m) => m.role === "tool")
      ? answer("Placed.")
      : pictured(call("place", { item: "book" }));
  steps.push(async (prompt) => {
    await s.failReply();
    return placeOnce(prompt);
  }, placeOnce);
  await s.now();
  await s.after(2_000);
  expect({
    modelCalls,
    orders: (await s.orders()).length,
    replies: await s.replies(),
    files: await s.files(),
  }).toEqual({
    modelCalls: 2,
    orders: 1,
    replies: [
      ["success", undefined],
      ["success", "Placed."],
    ],
    files: [{ picture: true, owned: 1 }],
  });
});

test("a crashed step's generated file past a document's size is kept for retryGeneration, which replays it with its charge's key", async () => {
  const s = await sent();
  cutAfterCharge = true;
  // It crashes after its stream's first write, before the next has the file.
  const [start, ...rest] = pictured(call("charge", { amount: 5 }));
  steps.push([start, ...answer("Painting.").slice(1, 4), ...rest]);
  const restore = crashing({ streams: { addDelta: 1 } });
  await s.now();
  restore();
  // Its stream times out, and a day passes.
  await s.after(10 * 60_000);
  vi.advanceTimersByTime(25 * 60 * 60_000);
  const unused = await s.unused();
  const next = async (prompt: LanguageModelV4Prompt) =>
    prompt.some((m) => m.role === "tool")
      ? answer("Paid.")
      : call("charge", { amount: 7 }, "charge2");
  steps.push(next, next);
  expect(await s.retry()).toBe(true);
  await s.now();
  const after = {
    charges,
    last: (await s.replies()).at(-1),
    files: await s.files(),
  };
  // Its thread's deletion lets the file go.
  await s.t.mutation((ctx) => chat.deleteThreadAsync(ctx, s));
  await s.after(1);
  expect({ unused, ...after, deleted: await s.unused() }).toEqual({
    unused: 0,
    deleted: 1,
    charges: [
      [expect.any(String), 5],
      [charges[0]?.[0], 5],
    ],
    last: ["success", "Paid."],
    files: [{ picture: true, owned: 1 }],
  });
});

test("a step with many generated files, each small, runs its mutation tool and saves its reply", async () => {
  const s = await sent();
  // Twenty pictures under 64 KiB each, past 1 MiB together once base64 encoded.
  const many = (parts: LanguageModelV4StreamPart[]) => [
    parts[0],
    ...Array.from(
      { length: 20 },
      (_, n): LanguageModelV4StreamPart => ({
        type: "file",
        mediaType: "image/png",
        data: {
          type: "data",
          data: convertUint8ArrayToBase64(
            Uint8Array.from({ length: 60_000 }, (_, i) => (i * n) % 251),
          ),
        },
      }),
    ),
    ...parts.slice(1),
  ];
  steps.push(many(call("place", { item: "book" })), answer("Placed."));
  await s.now();
  expect({
    orders: (await s.orders()).length,
    replies: await s.replies(),
  }).toEqual({
    orders: 1,
    replies: [
      ["success", undefined],
      ["success", "Placed."],
    ],
  });
});
