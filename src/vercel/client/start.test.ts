import { omitUndefined } from "../../shared.js";
import { describe, expect, it, test } from "vitest";
import { z } from "zod";
import { generateText, stepCountIs, wrapLanguageModel } from "ai";
import { MockEmbeddingModelV4 } from "ai/test";
import { getFunctionAddress } from "convex/server";
import { resolveUsageModel } from "./start.js";
import { Agent, createThread, createTool } from "../index.js";
import { components, initConvexTest } from "./setup.test.js";
import { mockModel, type MockLanguageModel } from "./mockModel.js";
import type { ActionCtx, Config } from "./types.js";

describe("resolveUsageModel", () => {
  it("prefers a step model while object results retain the active model", () => {
    const activeModel = { provider: "fallback", model: "fallback-model" };
    const stepModel = { provider: "router", model: "routed-model" };

    expect(resolveUsageModel({ step: { model: stepModel } }, activeModel)).toBe(
      stepModel,
    );
    expect(resolveUsageModel({ object: {} }, activeModel)).toBe(activeModel);
  });
});

function recordCalls(ctx: ActionCtx) {
  const calls: string[] = [];
  const record = <F extends (ref: never, args: never) => Promise<unknown>>(
    kind: string,
    run: F,
  ) =>
    ((ref: never, args: never) => {
      const { reference } = getFunctionAddress(ref) as { reference: string };
      const name = `${kind} ${reference.split("/").slice(-2).join(":")}`;
      if (calls.at(-1) !== name || !name.endsWith("addDelta")) calls.push(name);
      return run(ref, args);
    }) as F;
  return {
    calls,
    ctx: {
      ...ctx,
      runQuery: record("query", ctx.runQuery),
      runMutation: record("mutation", ctx.runMutation),
      runAction: record("action", ctx.runAction),
    },
  };
}

// Runs a tool step and an answer step on a thread owned by "u1", without
// passing its userId, and reports the userId each consumer saw.
async function generate(options: {
  config?: Partial<Config>;
  saveMessages?: "none";
  stream?: boolean;
}) {
  const seen: Record<string, (string | undefined)[]> = {};
  const see = (who: string, userId: string | undefined) => {
    (seen[who] ??= []).push(userId);
  };
  const whoAmI = createTool({
    description: "whoAmI",
    inputSchema: z.object({}),
    execute: async (ctx) => {
      see("tool", ctx.userId);
      return "ok";
    },
  });
  const contextHandler = options.config?.contextHandler;
  const agent = new Agent(components.agent, {
    name: "user-id",
    languageModel: mockModel({
      contentSteps: [
        [
          {
            type: "tool-call",
            toolCallId: "c1",
            toolName: "whoAmI",
            input: "{}",
          },
        ],
        [{ type: "text", text: "done" }],
      ],
    }),
    tools: { whoAmI },
    stopWhen: stepCountIs(2),
    usageHandler: async (_ctx, { userId }) => see("usage", userId),
    rawRequestResponseHandler: async (_ctx, { userId }) =>
      see("rawRequestResponse", userId),
    ...(options.config?.embeddingModel && {
      embeddingModel: options.config.embeddingModel,
    }),
    ...(contextHandler && {
      contextHandler: async (ctx, args) => {
        see("context", args.userId);
        return contextHandler(ctx, args);
      },
    }),
  });
  const t = initConvexTest();
  return t.action(async (ctx) => {
    const threadId = await createThread(ctx, components.agent, {
      userId: "u1",
    });
    const recorded = recordCalls(ctx);
    const storageOptions = options.saveMessages
      ? { saveMessages: options.saveMessages }
      : undefined;
    if (options.stream) {
      const result = await agent.streamText(
        recorded.ctx,
        { threadId },
        { prompt: "hi" },
        omitUndefined({ saveStreamDeltas: { throttleMs: 0 }, storageOptions }),
      );
      await result.consumeStream();
    } else {
      await agent.generateText(
        recorded.ctx,
        { threadId },
        { prompt: "hi" },
        omitUndefined({ storageOptions }),
      );
    }
    const { page } = await ctx.runQuery(
      components.agent.messages.listMessagesByThreadId,
      { threadId, order: "asc" },
    );
    const streams = await ctx.runQuery(components.agent.streams.list, {
      threadId,
      statuses: ["streaming", "finished", "aborted"],
    });
    return {
      calls: recorded.calls,
      seen,
      messageUserIds: page.map((m) => m.userId),
      streamUserIds: streams.map((s) => s.userId),
    };
  });
}

describe("a generation takes its userId from the thread it saves to", () => {
  test("generateText gets it back from its first save", async () => {
    const r = await generate({});
    expect(r.calls).toEqual([
      "query messages:listMessagesByThreadId",
      "mutation messages:addMessages",
      "mutation messages:addMessages",
      "mutation messages:addMessages",
    ]);
    expect(r.seen).toEqual({
      tool: ["u1"],
      usage: ["u1", "u1"],
      rawRequestResponse: ["u1", "u1"],
    });
    expect(r.messageUserIds).toEqual(["u1", "u1", "u1", "u1"]);
  });

  test("streamText gets it back from its first save", async () => {
    const r = await generate({ stream: true });
    expect(r.calls.slice(0, 3)).toEqual([
      "query messages:listMessagesByThreadId",
      "mutation messages:addMessages",
      "mutation streams:addDelta",
    ]);
    expect(r.calls).not.toContain("query threads:getThread");
    expect(r.seen.tool).toEqual(["u1"]);
    expect(new Set(r.messageUserIds)).toEqual(new Set(["u1"]));
    expect(r.streamUserIds).toEqual(["u1"]);
  });

  test("a context handler gets it before anything is saved", async () => {
    const r = await generate({
      config: { contextHandler: async (_ctx, { allMessages }) => allMessages },
    });
    expect(r.calls[0]).toBe("query threads:getThread");
    expect(r.seen.context).toEqual(["u1"]);
    expect(r.seen.tool).toEqual(["u1"]);
  });

  test("embedding usage gets it before anything is saved", async () => {
    const r = await generate({
      config: {
        embeddingModel: new MockEmbeddingModelV4({
          doEmbed: async ({ values }) => ({
            embeddings: values.map(() => Array(128).fill(0.1)),
            usage: { tokens: 1 },
            warnings: [],
          }),
        }),
      },
    });
    expect(r.calls[0]).toBe("query threads:getThread");
    expect(new Set(r.seen.usage)).toEqual(new Set(["u1"]));
    expect(r.seen.usage!.length).toBeGreaterThan(2);
  });

  test("without saved messages it is read from the thread", async () => {
    const r = await generate({ saveMessages: "none" });
    expect(r.calls).toEqual([
      "query threads:getThread",
      "query messages:listMessagesByThreadId",
    ]);
    expect(r.seen).toEqual({
      tool: ["u1"],
      usage: ["u1", "u1"],
      rawRequestResponse: ["u1", "u1"],
    });
  });
});

test("usage and raw request handlers get the prompt message id", async () => {
  const seen: Record<string, string | undefined> = {};
  const agent = new Agent(components.agent, {
    name: "prompt-id",
    languageModel: mockModel({ content: [{ type: "text", text: "done" }] }),
    usageHandler: async (_ctx, { promptMessageId }) => {
      seen.usage = promptMessageId;
    },
    rawRequestResponseHandler: async (_ctx, { promptMessageId }) => {
      seen.rawRequestResponse = promptMessageId;
    },
  });
  const promptMessageId = await initConvexTest().action(async (ctx) => {
    const threadId = await createThread(ctx, components.agent, {});
    return (await agent.generateText(ctx, { threadId }, { prompt: "hi" }))
      .promptMessageId;
  });
  expect(promptMessageId).toBeDefined();
  expect(seen).toEqual({
    usage: promptMessageId,
    rawRequestResponse: promptMessageId,
  });
});

test("tools get the prompt message id", async () => {
  const seen: (string | undefined)[] = [];
  const agent = new Agent(components.agent, {
    name: "prompt-id",
    languageModel: mockModel({
      contentSteps: [
        [
          {
            type: "tool-call",
            toolCallId: "c1",
            toolName: "promptId",
            input: "{}",
          },
        ],
        [{ type: "text", text: "done" }],
      ],
    }),
    tools: {
      promptId: createTool({
        description: "promptId",
        inputSchema: z.object({}),
        execute: async (ctx) => {
          seen.push(ctx.promptMessageId);
          return "ok";
        },
      }),
    },
    stopWhen: stepCountIs(2),
  });
  const promptMessageId = await initConvexTest().action(async (ctx) => {
    const threadId = await createThread(ctx, components.agent, {});
    return (await agent.generateText(ctx, { threadId }, { prompt: "hi" }))
      .promptMessageId;
  });
  expect(promptMessageId).toBeDefined();
  expect(seen).toEqual([promptMessageId]);
});

async function threadRows(ctx: ActionCtx, threadId: string) {
  const { page } = await ctx.runQuery(
    components.agent.messages.listMessagesByThreadId,
    { threadId, order: "asc" },
  );
  return page.map((m) => [m.message?.role, m.status, m.error ?? null]);
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

describe("agent.start", () => {
  test("an abort while a save commits fails the pending message it made", async () => {
    const agent = new Agent(components.agent, {
      name: "start",
      languageModel: mockModel({ content: [{ type: "text", text: "done" }] }),
    });
    const rows = await initConvexTest().action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const abort = new AbortController();
      const intercepted: ActionCtx = {
        ...ctx,
        runMutation: (async (reference, ...rest) => {
          const [mutationArgs] = rest;
          const result = await ctx.runMutation(reference, ...rest);
          // The step save has committed; its reply hasn't arrived.
          if (
            (mutationArgs as { pendingMessageId?: string }).pendingMessageId
          ) {
            abort.abort("Stopped");
            await sleep(50);
          }
          return result;
        }) as ActionCtx["runMutation"],
      };
      const { args, save } = await agent.start(
        intercepted,
        { prompt: "hi", abortSignal: abort.signal },
        { threadId },
      );
      const result = await generateText(args);
      await save({ step: result.steps[0] }, true);
      await sleep(50);
      return threadRows(ctx, threadId);
    });
    expect(rows).toEqual([
      ["user", "success", null],
      ["assistant", "success", null],
      ["assistant", "failed", "Stopped"],
    ]);
  });

  test("args reused for a second AI SDK call run that call's tools once each, saved with their outputs", async () => {
    const ran: string[] = [];
    const place = createTool({
      description: "place",
      inputSchema: z.object({ item: z.string() }),
      execute: async (_ctx, { item }) => {
        ran.push(item);
        return `placed ${item}`;
      },
    });
    const call = (id: string, item: string) => [
      {
        type: "tool-call" as const,
        toolCallId: id,
        toolName: "place",
        input: JSON.stringify({ item }),
      },
    ];
    const agent = new Agent(components.agent, {
      name: "start",
      tools: { place },
      languageModel: mockModel({
        contentSteps: [
          call("c1", "book"),
          [{ type: "text", text: "First." }],
          call("c2", "pen"),
          [{ type: "text", text: "Second." }],
        ],
      }),
    });
    const tools = await initConvexTest().action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { args, save } = await agent.start(
        ctx,
        { prompt: "hi", stopWhen: stepCountIs(2) },
        { threadId },
      );
      for (let i = 0; i < 2; i++) {
        await generateText({
          ...args,
          onStepFinish: (step) =>
            save({ step }, step.finishReason === "tool-calls"),
        });
      }
      const { page } = await ctx.runQuery(
        components.agent.messages.listMessagesByThreadId,
        { threadId, order: "asc" },
      );
      return page
        .filter((m) => m.message?.role === "tool")
        .map((m) => [
          m.status,
          (m.message!.content as { output: { value: unknown } }[])[0].output
            .value,
        ]);
    });
    expect({ ran, tools }).toEqual({
      ran: ["book", "pen"],
      tools: [
        ["success", "placed book"],
        ["success", "placed pen"],
      ],
    });
  });

  test("a model the AI SDK call passes over args.model is the one it calls", async () => {
    const agent = new Agent(components.agent, {
      name: "start",
      languageModel: mockModel({ content: [{ type: "text", text: "done" }] }),
    });
    let middlewareCalls = 0;
    const text = await initConvexTest().action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { args, save } = await agent.start(
        ctx,
        { prompt: "hi" },
        { threadId },
      );
      const result = await generateText({
        ...args,
        model: wrapLanguageModel({
          model: args.model as MockLanguageModel,
          middleware: {
            specificationVersion: "v4",
            wrapGenerate: ({ doGenerate }) => {
              middlewareCalls++;
              return doGenerate();
            },
          },
        }),
        onStepFinish: (step) => save({ step }),
      });
      return result.text;
    });
    expect({ text, middlewareCalls }).toEqual({
      text: "done",
      middlewareCalls: 1,
    });
  });
});

describe("generateObject's save after its generation stopped rejects, as generateText's does", () => {
  const objectText = JSON.stringify({ hello: "world" });
  const schema = z.object({ hello: z.string() });

  test("stopped by its abortSignal while the provider answered", async () => {
    const controller = new AbortController();
    const model = mockModel({ content: [{ type: "text", text: objectText }] });
    const doGenerate = model.doGenerate.bind(model);
    model.doGenerate = async (options) => {
      const result = await doGenerate(options);
      controller.abort(new Error("user stopped"));
      await sleep(5);
      return result;
    };
    const agent = new Agent(components.agent, {
      name: "object",
      languageModel: model,
    });
    const out = await initConvexTest().action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const outcome = await agent
        .generateObject(
          ctx,
          { threadId },
          { schema, prompt: "hi", abortSignal: controller.signal },
        )
        .then(
          (r) => `resolved ${JSON.stringify(r.object)}`,
          (e: Error) => `rejected ${e.message}`,
        );
      return { outcome, rows: await threadRows(ctx, threadId) };
    });
    expect(out).toEqual({
      outcome: "rejected user stopped",
      rows: [
        ["user", "success", null],
        ["assistant", "failed", "user stopped"],
      ],
    });
  });

  test("failed by a second generation at the same prompt", async () => {
    let second: (() => Promise<unknown>) | undefined;
    let first = true;
    const model = mockModel({ content: [{ type: "text", text: objectText }] });
    const doGenerate = model.doGenerate.bind(model);
    model.doGenerate = async (options) => {
      if (first) {
        first = false;
        await second!();
      }
      return doGenerate(options);
    };
    let usageReports = 0;
    const agent = new Agent(components.agent, {
      name: "object",
      languageModel: model,
      usageHandler: async () => {
        usageReports++;
      },
    });
    const out = await initConvexTest().action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { messageId } = await agent.saveMessage(ctx, {
        threadId,
        prompt: "hi",
      });
      const call = () =>
        agent
          .generateObject(
            ctx,
            { threadId },
            { schema, promptMessageId: messageId },
          )
          .then(
            (r) => `resolved ${JSON.stringify(r.object)}`,
            (e: Error) => `rejected ${e.message}`,
          );
      let secondOutcome: unknown;
      second = async () => {
        secondOutcome = await call();
      };
      const firstOutcome = await call();
      return {
        firstOutcome,
        secondOutcome,
        usageReports,
        rows: await threadRows(ctx, threadId),
      };
    });
    expect(out).toEqual({
      firstOutcome: "rejected Restarting",
      secondOutcome: 'resolved {"hello":"world"}',
      usageReports: 2,
      rows: [
        ["user", "success", null],
        ["assistant", "failed", "Restarting"],
        ["assistant", "success", null],
      ],
    });
  });
});

test("a missing model throws before the prompt is saved", async () => {
  const agent = new Agent(components.agent, {
    name: "no-model",
    // Required by the type, but can be missing at runtime.
    languageModel: undefined as never,
  });
  const { error, rows } = await initConvexTest().action(async (ctx) => {
    const threadId = await createThread(ctx, components.agent, {});
    const error = await agent
      .generateText(ctx, { threadId }, { prompt: "hi" })
      .then(
        () => null,
        (e: Error) => e.message,
      );
    return { error, rows: await threadRows(ctx, threadId) };
  });
  expect(error).toContain("model is required");
  expect(rows).toEqual([]);
});

test("a system message in history with allowSystemInMessages: false throws before the prompt is saved", async () => {
  const agent = new Agent(components.agent, {
    name: "no-system",
    languageModel: mockModel({ content: [{ type: "text", text: "ok" }] }),
  });
  const { error, rows } = await initConvexTest().action(async (ctx) => {
    const threadId = await createThread(ctx, components.agent, {});
    await agent.saveMessage(ctx, {
      threadId,
      message: { role: "system", content: "Be brief." },
    });
    const error = await agent
      .generateText(
        ctx,
        { threadId },
        { prompt: "hi", allowSystemInMessages: false },
      )
      .then(
        () => null,
        (e: Error) => e.message,
      );
    return { error, rows: await threadRows(ctx, threadId) };
  });
  expect(error).toContain("require allowSystemInMessages: true");
  expect(rows).toEqual([["system", "success", null]]);
});

test("at a prompt, a context read that throws fails the reply its save started, and the reply's stream", async () => {
  const agent = new Agent(components.agent, {
    name: "no-context",
    languageModel: mockModel({ content: [{ type: "text", text: "ok" }] }),
    contextHandler: async () => {
      throw new Error("No context.");
    },
  });
  const { error, rows, streams } = await initConvexTest().action(
    async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { messageId } = await agent.saveMessage(ctx, {
        threadId,
        prompt: "hi",
      });
      const error = await agent
        .streamText(
          ctx,
          { threadId },
          { promptMessageId: messageId },
          { saveStreamDeltas: true },
        )
        .then(
          () => null,
          (e: Error) => e.message,
        );
      const streams = await ctx.runQuery(components.agent.streams.list, {
        threadId,
        statuses: ["streaming", "finished", "aborted"],
      });
      return {
        error,
        rows: await threadRows(ctx, threadId),
        streams: streams.map((stream) => stream.status),
      };
    },
  );
  expect({ error, rows, streams }).toEqual({
    error: "No context.",
    rows: [
      ["user", "success", null],
      ["assistant", "failed", "No context."],
    ],
    streams: ["aborted"],
  });
});

test("the agent's prepareStep gets the ctx its tools get, and a call's prepareStep replaces it", async () => {
  const seen: unknown[] = [];
  const agent: Agent<{ orgId: string }> = new Agent(components.agent, {
    name: "prepare",
    languageModel: mockModel({ content: [{ type: "text", text: "ok" }] }),
    prepareStep: async (ctx, step) => {
      seen.push({
        orgId: ctx.orgId,
        threadId: ctx.threadId,
        userId: ctx.userId,
        promptMessageId: ctx.promptMessageId,
        agent: ctx.agent === agent,
        stepNumber: step.stepNumber,
      });
      return undefined;
    },
  });
  const turns = await initConvexTest().action(async (actionCtx) => {
    const ctx = { ...actionCtx, orgId: "o1" };
    const threadId = await createThread(ctx, components.agent, {
      userId: "u1",
    });
    const generated = await agent.generateText(
      ctx,
      { threadId },
      { prompt: "hello" },
    );
    const streamed = await agent.streamText(
      ctx,
      { threadId },
      { prompt: "again" },
    );
    await streamed.consumeStream();
    await agent.generateText(
      ctx,
      { threadId },
      {
        prompt: "replaced",
        prepareStep: ({ stepNumber }) => {
          seen.push({ call: stepNumber });
          return undefined;
        },
      },
    );
    return [generated, streamed].map(({ promptMessageId }) => ({
      orgId: "o1",
      threadId,
      userId: "u1",
      promptMessageId,
      agent: true,
      stepNumber: 0,
    }));
  });
  expect(seen).toEqual([...turns, { call: 0 }]);
});

test("generateText treats a prompt from another thread like a missing one", async () => {
  const model = mockModel({
    content: [{ type: "text", text: "ok" }],
  }) as MockLanguageModel;
  const agent = new Agent(components.agent, {
    name: "foreign-prompt",
    languageModel: model,
    contextOptions: {
      recentMessages: 0,
      searchOptions: { textSearch: true, limit: 5 },
    },
  });
  const t = initConvexTest();
  const { threadId, foreign, missing } = await t.action(async (ctx) => {
    const { threadId } = await agent.createThread(ctx);
    await agent.saveMessage(ctx, { threadId, prompt: "zebra stripes" });
    const { threadId: otherThreadId } = await agent.createThread(ctx);
    const { messageId: foreign } = await agent.saveMessage(ctx, {
      threadId: otherThreadId,
      prompt: "zebra secret",
    });
    const { messageId: missing } = await agent.saveMessage(ctx, {
      threadId,
      prompt: "gone",
    });
    await agent.deleteMessage(ctx, { messageId: missing });
    return { threadId, foreign, missing };
  });
  const searched: unknown[] = [];
  const generate = (promptMessageId: string) =>
    t
      .action(async (ctx) => {
        const { text } = await agent.generateText(
          {
            ...ctx,
            runAction: (async (ref: never, args: never) => {
              searched.push(args);
              return ctx.runAction(ref, args);
            }) as typeof ctx.runAction,
          },
          { threadId },
          { promptMessageId },
        );
        return text;
      })
      .catch((e: Error) => `throws: ${e.message}`);

  const outcome = await generate(foreign);
  expect(JSON.stringify(searched)).not.toContain("secret");
  expect(JSON.stringify(model.doGenerateCalls)).not.toContain("secret");
  expect(outcome.replace(foreign, missing)).toEqual(await generate(missing));
});

test("a user-wide search treats another user's prompt like a missing one", async () => {
  const vectorFor = (text: string) =>
    Array.from({ length: 128 }, (_, i) =>
      i === (text.includes("secret") ? 1 : 0) ? 1 : 0,
    );
  const model = mockModel({
    content: [{ type: "text", text: "ok" }],
  }) as MockLanguageModel;
  const agent = new Agent(components.agent, {
    name: "foreign-user-prompt",
    languageModel: model,
    embeddingModel: new MockEmbeddingModelV4({
      modelId: "test-embedding",
      doEmbed: async ({ values }) => ({
        embeddings: values.map(vectorFor),
        warnings: [],
      }),
    }),
    contextOptions: {
      searchOtherThreads: true,
      searchOptions: { textSearch: true, vectorSearch: true, limit: 5 },
    },
  });
  const t = initConvexTest();
  const { foreign, missing } = await t.action(async (ctx) => {
    const { threadId } = await agent.createThread(ctx, { userId: "u" });
    await agent.saveMessage(ctx, { threadId, prompt: "zebra stripes" });
    const { threadId: strangerThreadId } = await agent.createThread(ctx, {
      userId: "stranger",
    });
    const { messageId: foreign } = await agent.saveMessage(ctx, {
      threadId: strangerThreadId,
      prompt: "zebra secret",
    });
    const { messageId: missing } = await agent.saveMessage(ctx, {
      threadId,
      prompt: "gone",
    });
    await agent.deleteMessage(ctx, { messageId: missing });
    return { foreign, missing };
  });
  const searched: { text?: string; embedding?: number[] }[] = [];
  const generate = (promptMessageId: string) =>
    t
      .action(async (ctx) => {
        const { text } = await agent.generateText(
          {
            ...ctx,
            runAction: (async (ref: never, args: never) => {
              searched.push(args);
              return ctx.runAction(ref, args);
            }) as typeof ctx.runAction,
          },
          { userId: "u" },
          { promptMessageId },
        );
        return text;
      })
      .catch((e: Error) => `throws: ${e.message}`);

  const outcome = await generate(foreign);
  expect(searched.map((args) => args.text)).not.toContain("zebra secret");
  expect(searched.map((args) => args.embedding)).not.toContainEqual(
    vectorFor("secret"),
  );
  expect(JSON.stringify(model.doGenerateCalls)).not.toContain("secret");
  expect(outcome).toEqual(await generate(missing));
});

// https://github.com/convex/agent/issues/562
// https://github.com/convex/agent/issues/573
describe("a plain generation at an answered prompt, with regenerate: true", () => {
  const ran: string[] = [];
  const agent = new Agent(components.agent, {
    name: "again",
    languageModel: mockModel(),
    stopWhen: stepCountIs(2),
    tools: {
      look: createTool({
        description: "look",
        inputSchema: z.object({ q: z.string() }),
        execute: async (_ctx, { q }) => `found ${q}`,
      }),
      place: createTool({
        description: "place",
        inputSchema: z.object({ item: z.string() }),
        needsApproval: true,
        execute: async (_ctx, { item }) => {
          ran.push(item);
          return `placed ${item}`;
        },
      }),
    },
  });
  const call = (toolName: string, input: object) => ({
    type: "tool-call" as const,
    toolCallId: toolName,
    toolName,
    input: JSON.stringify(input),
  });
  const answer = (...steps: (string | ReturnType<typeof call>)[]) =>
    mockModel({
      contentSteps: steps.map((step) => [
        typeof step === "string" ? { type: "text", text: step } : step,
      ]),
    }) as MockLanguageModel;
  const requests = (model: MockLanguageModel) =>
    [...model.doGenerateCalls, ...model.doStreamCalls].map(({ prompt }) =>
      prompt.map(({ role, content }) =>
        [
          role,
          ...(typeof content === "string"
            ? [content]
            : content.map((part) => ("text" in part ? part.text : part.type))),
        ].join(" "),
      ),
    );
  const texts = async (ctx: ActionCtx, threadId: string) => {
    const { page } = await ctx.runQuery(
      components.agent.messages.listMessagesByThreadId,
      { threadId, order: "asc" },
    );
    return page.map((m) => `${m.message?.role} ${m.text ?? ""}`.trim());
  };

  test.each(["generateText", "streamText"] as const)(
    "%s replaces its answer: the prompt goes alone, and the next turn reads only the new answer",
    async (method) => {
      const again = answer("Venus");
      const next = answer("Jupiter");
      const rows = await initConvexTest().action(async (ctx) => {
        const threadId = await createThread(ctx, components.agent, {});
        const { messageId } = await agent.saveMessage(ctx, {
          threadId,
          prompt: "Name one planet.",
        });
        const generate = async (args: {
          model: MockLanguageModel;
          promptMessageId?: string;
          prompt?: string;
          regenerate?: boolean;
        }) => {
          if (method === "generateText") {
            await agent.generateText(ctx, { threadId }, args);
          } else {
            const result = await agent.streamText(ctx, { threadId }, args);
            await result.consumeStream();
          }
        };
        await generate({
          promptMessageId: messageId,
          model: answer(call("look", { q: "planets" }), "Mars"),
        });
        await generate({
          promptMessageId: messageId,
          model: again,
          regenerate: true,
        });
        await generate({ prompt: "Another one?", model: next });
        return texts(ctx, threadId);
      });
      expect(requests(again)).toEqual([["user Name one planet."]]);
      expect(requests(next)).toEqual([
        ["user Name one planet.", "assistant Venus", "user Another one?"],
      ]);
      expect(rows).toEqual([
        "user Name one planet.",
        "assistant Venus",
        "user Another one?",
        "assistant Jupiter",
      ]);
    },
  );

  test("continuing an approval again replaces the earlier continuation, and the call runs once", async () => {
    ran.length = 0;
    const again = answer("Placed it again.");
    const t = initConvexTest();
    const { threadId, approvalId } = await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { steps } = await agent.generateText(
        ctx,
        { threadId },
        {
          prompt: "Order a book.",
          model: answer(call("place", { item: "book" })),
        },
      );
      const [approvalId] = steps
        .flatMap((step) => step.content)
        .flatMap((part) =>
          part.type === "tool-approval-request" ? [part.approvalId] : [],
        );
      return { threadId, approvalId };
    });
    const { messageId } = await t.run((ctx) =>
      agent.approveToolCall(ctx, { threadId, approvalId }),
    );
    const rows = await t.action(async (ctx) => {
      for (const model of [answer("Placed it."), again]) {
        await agent.generateText(
          ctx,
          { threadId },
          { promptMessageId: messageId, model, regenerate: true },
        );
      }
      return texts(ctx, threadId);
    });
    expect(ran).toEqual(["book"]);
    expect(requests(again)[0].at(-1)).toBe("tool tool-result");
    expect(rows).toEqual([
      "user Order a book.",
      "assistant",
      "tool",
      "assistant Placed it again.",
    ]);
  });
});
