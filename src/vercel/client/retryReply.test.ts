import { expect, test } from "vitest";
import { isStepCount, Output } from "ai";
import { z } from "zod/v4";
import type { LanguageModelV4Content } from "@ai-sdk/provider";
import { Agent, createThread, createTool, listStreams } from "../index.js";
import { app, components } from "./setup.test.js";
import { mockModel } from "./mockModel.js";
import type { ActionCtx } from "./types.js";
import { stepWaits } from "../../shared.js";

const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 1, text: 1, reasoning: 0 },
};
const { createTest } = app.defineModules({});
const text = (text: string): LanguageModelV4Content[] => [
  { type: "text", text },
];
const call = (toolName: string): LanguageModelV4Content[] => [
  { type: "tool-call", toolCallId: `${toolName}1`, toolName, input: "{}" },
];

const all = async <T>(stream: AsyncIterable<T>) => {
  const parts: T[] = [];
  for await (const part of stream) parts.push(part);
  return parts;
};

/** An agent whose model gives these outputs in order, at a saved prompt. */
async function setup(...outputs: (LanguageModelV4Content[] | Error)[]) {
  const t = createTest();
  const counts = { model: 0, lookup: 0, guarded: 0, usage: 0, slow: 0 };
  // The first slow call hangs, as the call of an action that died does.
  const cut = { started: () => {} };
  const next = () => {
    const output = outputs[counts.model++] ?? new Error("no output queued");
    if (output instanceof Error) throw output;
    return output;
  };
  const finishReason = { unified: "stop" as const, raw: undefined };
  const languageModel = mockModel({
    doGenerate: async () => ({
      content: next(),
      finishReason,
      usage,
      warnings: [],
    }),
    doStream: async () => {
      const content = next();
      return {
        stream: new ReadableStream({
          start(c) {
            c.enqueue({ type: "stream-start", warnings: [] });
            for (const part of content) {
              if (part.type === "tool-call" || part.type === "tool-result") {
                c.enqueue(part);
              }
              if (part.type !== "text") continue;
              c.enqueue({ type: "text-start", id: "t" });
              c.enqueue({ type: "text-delta", id: "t", delta: part.text });
              c.enqueue({ type: "text-end", id: "t" });
            }
            c.enqueue({ type: "finish", finishReason, usage });
            c.close();
          },
        }),
      };
    },
  });
  const make = (name: string) =>
    new Agent(components.agent, {
      name,
      languageModel,
      stopWhen: isStepCount(3),
      callSettings: { maxRetries: 0 },
      usageHandler: async () => {
        counts.usage++;
      },
      tools: {
        lookup: createTool({
          inputSchema: z.object({}),
          execute: async () => {
            counts.lookup++;
            return "found";
          },
        }),
        ask: createTool({ inputSchema: z.object({}) }),
        slow: createTool({
          inputSchema: z.object({}),
          execute: async () => {
            if (counts.slow++ === 0) {
              cut.started();
              await new Promise(() => {});
            }
            return "slow";
          },
        }),
        guarded: createTool({
          inputSchema: z.object({}),
          needsApproval: true,
          execute: async () => {
            counts.guarded++;
            return "guarded";
          },
        }),
      },
    });
  const agent = make("a");
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const { messageId: promptMessageId } = await t.mutation((ctx) =>
    agent.saveMessage(ctx, { threadId, prompt: "Go" }),
  );
  const at = { promptMessageId };
  return {
    t,
    counts,
    cut,
    agent,
    other: make("b"),
    threadId,
    at,
    run: <T>(body: (ctx: ActionCtx) => Promise<T>) =>
      t.action((ctx) => body(ctx as unknown as ActionCtx)),
    generate: (args: object = {}, by = agent) =>
      t.action(
        async (ctx) =>
          (
            await by.generateText(
              ctx as unknown as ActionCtx,
              { threadId },
              { ...at, ...args },
            )
          ).text,
      ),
    rows: async () =>
      (
        await t.query((ctx) =>
          ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
            threadId,
            order: "asc",
          }),
        )
      ).page.map((m) => [m.message?.role, m.status, m.text]),
  };
}

test("a retry after the reply was saved returns it: no model call, no usage, no second reply", async () => {
  const s = await setup(text("First"), text("Second"));
  expect([await s.generate(), await s.generate()]).toEqual(["First", "First"]);
  expect(s.counts).toEqual({
    model: 1,
    lookup: 0,
    guarded: 0,
    usage: 1,
    slow: 0,
  });
  expect(await s.rows()).toEqual([
    ["user", "success", "Go"],
    ["assistant", "success", "First"],
  ]);
});

test("a retry of a failed reply continues after its saved tool call, and a retry after that returns the reply", async () => {
  const s = await setup(call("lookup"), new Error("boom"), text("Done"));
  await expect(s.generate()).rejects.toThrow("boom");
  expect([await s.generate(), await s.generate()]).toEqual(["Done", "Done"]);
  expect(s.counts).toMatchObject({ model: 3, lookup: 1 });
});

test("streamText returns a finished reply too, with saved deltas and generateText's reply", async () => {
  const s = await setup(text("First"), text("Second"));
  const stream = () =>
    s.run(async (ctx) => {
      const result = await s.agent.streamText(
        ctx,
        { threadId: s.threadId },
        s.at,
        { saveStreamDeltas: true },
      );
      await result.consumeStream();
      return result.text;
    });
  expect([await stream(), await stream(), await s.generate()]).toEqual([
    "First",
    "First",
    "First",
  ]);
  expect(s.counts.model).toBe(1);
  expect(await s.rows()).toHaveLength(2);
});

test("generateObject returns its finished object, and a text call at the prompt gets its own reply", async () => {
  const s = await setup(text('{"n":1}'), text("Words"));
  const object = () =>
    s.run(
      async (ctx) =>
        (
          await s.agent.generateObject(
            ctx,
            { threadId: s.threadId },
            { ...s.at, schema: z.object({ n: z.number() }) },
          )
        ).object,
    );
  expect([await object(), await object()]).toEqual([{ n: 1 }, { n: 1 }]);
  expect(await s.generate()).toBe("Words");
});

test.each([
  {
    output: "array" as const,
    model: '{"elements":[{"n":1}]}',
    args: { output: "array" as const, schema: z.object({ n: z.number() }) },
    object: [{ n: 1 }],
  },
  {
    output: "enum" as const,
    model: '{"result":"red"}',
    args: { output: "enum" as const, enum: ["red", "blue"] },
    object: "red",
  },
  {
    output: "no-schema" as const,
    model: '{"x":1}',
    args: { output: "no-schema" as const },
    object: { x: 1 },
  },
])(
  "generateObject with output: $output returns its finished object again",
  async ({ model, args, object }) => {
    const s = await setup(text(model), text("unused"));
    const run = () =>
      s.run(
        async (ctx) =>
          (
            await s.agent.generateObject(
              ctx,
              { threadId: s.threadId },
              { ...s.at, ...(args as { output: "no-schema" }) },
            )
          ).object,
      );
    expect([await run(), await run(), s.counts.model]).toEqual([
      object,
      object,
      1,
    ]);
  },
);

test("an action where two agents and a second pass answer one message is safe to run again", async () => {
  const s = await setup(...["1", "2", "3", "4"].map(text));
  const job = async (now: string) => [
    await s.generate({ instructions: `It is ${now}` }),
    await s.generate({}, s.other),
    await s.generate({ prompt: "Shorter" }),
  ];
  expect([await job("9:00"), await job("9:01")]).toEqual([
    ["1", "2", "3"],
    ["1", "2", "3"],
  ]);
  expect([
    await s.generate({ regenerate: true }),
    await s.generate(),
    await s.generate({}, s.other),
  ]).toEqual(["4", "4", "2"]);
  expect(s.counts.model).toBe(4);
});

test("regenerate: true replaces only its own reply: another agent's and a follow-up's stay", async () => {
  const s = await setup(...["Long", "Other", "Short", "New"].map(text));
  await s.generate();
  await s.generate({}, s.other);
  await s.generate({ prompt: "Make it shorter" });
  expect(await s.generate({ regenerate: true })).toBe("New");
  expect((await s.rows()).map((row) => row[2])).toEqual([
    "Go",
    "Other",
    "Short",
    "New",
  ]);
});

test("regenerate: true keeps another agent's stream", async () => {
  const s = await setup(...["Mine", "Other", "New"].map(text));
  const stream = (args: object, by: Agent) =>
    s.run(async (ctx) => {
      const result = await by.streamText(
        ctx,
        { threadId: s.threadId },
        { ...s.at, ...args },
        { saveStreamDeltas: true },
      );
      await result.consumeStream();
    });
  const streams = () =>
    s.run(async (ctx) =>
      (
        await listStreams(ctx, components.agent, {
          threadId: s.threadId,
          includeStatuses: ["finished", "aborted"],
        })
      ).map((stream) => stream.agentName),
    );
  await stream({}, s.agent);
  await stream({}, s.other);
  await stream({ regenerate: true }, s.agent);
  expect((await streams()).sort()).toEqual(["a", "b"]);
});

test("a retry after its action died mid-tool runs the call again", async () => {
  const s = await setup(call("slow"), call("slow"), text("Done"));
  const started = new Promise<void>((resolve) => (s.cut.started = resolve));
  void s.generate().catch(() => {});
  await started;
  expect(await s.generate()).toBe("Done");
  expect(s.counts).toMatchObject({ model: 3, slow: 2 });
});

test("a retry of a reply waiting on a client tool's output returns it", async () => {
  const s = await setup(call("ask"), text("Again"));
  await s.generate();
  await s.generate();
  expect(s.counts.model).toBe(1);
});

test("regenerate: true replaces a reply saved before replies had keys, and a follow-up keeps it", async () => {
  const s = await setup(text("Short"), text("New"));
  await s.t.mutation((ctx) =>
    ctx.runMutation(components.agent.messages.addMessages, {
      threadId: s.threadId,
      ...s.at,
      agentName: "a",
      messages: [{ message: { role: "assistant", content: "Old" } }],
      failPendingSteps: false,
    }),
  );
  await s.generate({ prompt: "Make it shorter", regenerate: true });
  const followed = (await s.rows()).map((row) => row[2]);
  await s.generate({ regenerate: true });
  expect([followed, (await s.rows()).map((row) => row[2])]).toEqual([
    ["Go", "Old", "Short"],
    ["Go", "Short", "New"],
  ]);
});

test("a retried reply doesn't run its tools again", async () => {
  const s = await setup(call("lookup"), text("Done"));
  expect([await s.generate(), await s.generate()]).toEqual(["Done", "Done"]);
  expect(s.counts).toMatchObject({ model: 2, lookup: 1 });
});

test("replyKey tells apart two replies whose instructions differ, and images tell apart two prompts", async () => {
  const s = await setup(...["1", "2", "3", "4"].map(text));
  const image = (byte: number) => ({
    prompt: [
      {
        role: "user" as const,
        content: [
          {
            type: "file" as const,
            data: new Uint8Array([byte]).buffer,
            mediaType: "image/png",
          },
        ],
      },
    ],
  });
  expect([
    await s.generate(),
    await s.generate({ instructions: "Rhyme.", replyKey: "rhyme" }),
    await s.generate(image(1)),
    await s.generate(image(2)),
    await s.generate({ instructions: "Rhyme.", replyKey: "rhyme" }),
    await s.generate(image(1)),
  ]).toEqual(["1", "2", "3", "4", "2", "3"]);
});

test("a retry while a tool call waits for approval asks nothing again, and the decision continues it once", async () => {
  const s = await setup(call("guarded"), text("Approved"), text("Again"));
  const approvalOf = () =>
    s.run(async (ctx) => {
      const result = await s.agent.generateText(
        ctx,
        { threadId: s.threadId },
        s.at,
      );
      return result.content.flatMap((part) =>
        part.type === "tool-approval-request" ? [part.approvalId] : [],
      );
    });
  const [approvalId] = await approvalOf();
  const retried = await approvalOf();
  expect({ retried, model: s.counts.model }).toEqual({
    retried: [approvalId],
    model: 1,
  });
  const { messageId } = await s.t.mutation((ctx) =>
    s.agent.approveToolCall(ctx, { threadId: s.threadId, approvalId }),
  );
  const decided = { promptMessageId: messageId };
  expect([await s.generate(decided), await s.generate(decided)]).toEqual([
    "Approved",
    "Approved",
  ]);
  expect(s.counts).toMatchObject({ model: 2, guarded: 1 });
});

test("a retry while a tool call waits for approval keeps asking, even when its toolApproval now approves", async () => {
  const s = await setup(call("guarded"), text("Again"));
  const replay = (args: object) =>
    s.run(async (ctx) => {
      const result = await s.agent.generateText(
        ctx,
        { threadId: s.threadId },
        { ...s.at, ...args },
      );
      return result.content.flatMap(
        (part): { type: string; approvalId?: string }[] => {
          if (part.type === "tool-approval-request") {
            return [{ type: part.type, approvalId: part.approvalId }];
          }
          if (part.type === "tool-error") return [{ type: part.type }];
          return [];
        },
      );
    });
  const asked = await replay({});
  expect({
    retried: await replay({ toolApproval: () => "approved" }),
    counts: s.counts,
  }).toMatchObject({ retried: asked, counts: { model: 1, guarded: 0 } });
  expect(asked).toEqual([
    { type: "tool-approval-request", approvalId: expect.any(String) },
  ]);
});

test("a retry of a reply waiting on a call that asked nothing asks for approval if the tool now needs it", async () => {
  const s = await setup(call("ask"));
  await s.generate();
  const asked = await s.run(async (ctx) => {
    const result = await s.agent.generateText(
      ctx,
      { threadId: s.threadId },
      {
        ...s.at,
        tools: {
          ask: createTool({
            inputSchema: z.object({}),
            needsApproval: true,
            execute: async () => {
              s.counts.guarded++;
              return "ran";
            },
          }),
        },
      },
    );
    return result.content.some((part) => part.type === "tool-approval-request");
  });
  expect({ asked, ran: s.counts.guarded, model: s.counts.model }).toEqual({
    asked: true,
    ran: 0,
    model: 1,
  });
});

test("a retry of a reply waiting on a client tool that was removed says the client's output never came", async () => {
  const s = await setup(call("ask"), text("Again"));
  await s.generate();
  const errors = await s.run(async (ctx) => {
    const result = await s.agent.generateText(
      ctx,
      { threadId: s.threadId },
      { ...s.at, tools: {} },
    );
    return result.steps.flatMap((step) =>
      step.content.flatMap((part) =>
        part.type === "tool-error" ? [String(part.error)] : [],
      ),
    );
  });
  expect(errors).toEqual([
    "Error: The client's output for this call never came, and the tool ask is no longer available",
  ]);
});

test("a retry of a reply whose last tool result was deleted doesn't run its call again", async () => {
  const s = await setup(call("lookup"), text("Again"));
  const oneStep = { stopWhen: isStepCount(1) };
  await s.generate(oneStep);
  await s.t.mutation(async (ctx) => {
    const { page } = await ctx.runQuery(
      components.agent.messages.listMessagesByThreadId,
      { threadId: s.threadId, order: "desc" },
    );
    expect(page[0].message?.role).toBe("tool");
    await s.agent.deleteMessage(ctx, { messageId: page[0]._id });
  });
  const errors = await s.run(async (ctx) => {
    const { content } = await s.agent.generateText(
      ctx,
      { threadId: s.threadId },
      { ...s.at, ...oneStep },
    );
    return content.flatMap((part) =>
      part.type === "tool-error" ? [String(part.error)] : [],
    );
  });
  expect({ errors, counts: s.counts }).toMatchObject({
    errors: ["Error: The saved result of this call was deleted"],
    counts: { model: 1, lookup: 1 },
  });
});

test("a retry waiting for approval returns its request after another agent answers the prompt", async () => {
  const s = await setup(call("guarded"), text("Other"), text("Again"));
  const approvalOf = () =>
    s.run(async (ctx) =>
      (
        await s.agent.generateText(ctx, { threadId: s.threadId }, s.at)
      ).content.flatMap((part) =>
        part.type === "tool-approval-request" ? [part.approvalId] : [],
      ),
    );
  const [approvalId] = await approvalOf();
  await s.generate({}, s.other);
  expect({ retried: await approvalOf(), model: s.counts.model }).toEqual({
    retried: [approvalId],
    model: 2,
  });
});

test("streamText replaying an approval request streams its saved approval id", async () => {
  const s = await setup(call("guarded"), text("Again"));
  const streamed = () =>
    s.run(async (ctx) => {
      const result = await s.agent.streamText(
        ctx,
        { threadId: s.threadId },
        s.at,
      );
      const [full, ui] = await Promise.all([
        all(result.fullStream),
        all(result.toUIMessageStream()),
      ]);
      return {
        full: full.flatMap((part) =>
          part.type === "tool-approval-request" ? [part.approvalId] : [],
        ),
        ui: ui.flatMap((chunk) =>
          chunk.type === "tool-approval-request" ? [chunk.approvalId] : [],
        ),
      };
    });
  const first = await streamed();
  expect(await streamed()).toEqual(first);
  expect(first.full).toHaveLength(1);
  expect(s.counts.model).toBe(1);
});

test("a structured-output call at a prompt a prose call answered gets its own reply", async () => {
  const s = await setup(text("Words"), text('{"n":1}'));
  expect(await s.generate()).toBe("Words");
  const output = await s.run(
    async (ctx) =>
      (
        await s.agent.generateText(
          ctx,
          { threadId: s.threadId },
          {
            ...s.at,
            output: Output.object({ schema: z.object({ n: z.number() }) }),
          },
        )
      ).output,
  );
  expect({ output, model: s.counts.model }).toEqual({
    output: { n: 1 },
    model: 2,
  });
});

const searched: LanguageModelV4Content[] = [
  {
    type: "tool-call",
    toolCallId: "search1",
    toolName: "web_search",
    input: "{}",
    providerExecuted: true,
  },
  {
    type: "tool-result",
    toolCallId: "search1",
    toolName: "web_search",
    result: "results",
  },
  ...text("Not JSON"),
];

// An executed call's step is the last when the call may take one step.
const rejected = {
  text: { first: text("Not JSON"), steps: 3 },
  "a provider-executed call": { first: searched, steps: 3 },
  "an executed call as its last step": { first: call("lookup"), steps: 1 },
};

test.each([
  ["generateText", "text"],
  ["streamText", "text"],
  ["generateText", "a provider-executed call"],
  ["streamText", "a provider-executed call"],
  ["generateText", "an executed call as its last step"],
  ["streamText", "an executed call as its last step"],
] as const)(
  "%s: a reply with %s the AI SDK rejects as output isn't returned again",
  async (method, reply) => {
    const { first, steps } = rejected[reply];
    const s = await setup(first, text('{"n":1}'));
    const object = () =>
      s.run(async (ctx) => {
        const args = {
          ...s.at,
          stopWhen: isStepCount(steps),
          output: Output.object({ schema: z.object({ n: z.number() }) }),
        };
        if (method === "generateText") {
          return (
            await s.agent.generateText(ctx, { threadId: s.threadId }, args)
          ).output;
        }
        const result = await s.agent.streamText(
          ctx,
          { threadId: s.threadId },
          args,
        );
        await result.consumeStream();
        return await result.output;
      });
    await expect(object()).rejects.toThrow("No object generated");
    const replyStatuses = (await s.rows()).slice(1).map((row) => row[1]);
    expect(new Set(replyStatuses)).toEqual(new Set(["failed"]));
    expect({ output: await object(), model: s.counts.model }).toEqual({
      output: { n: 1 },
      model: 2,
    });
  },
);

test("a step whose approval was denied waits on nothing before its result is saved", () => {
  const step = [
    {
      role: "assistant" as const,
      content: [
        { type: "tool-call", toolCallId: "g1" },
        { type: "tool-approval-request", toolCallId: "g1", approvalId: "a1" },
      ],
    },
    {
      role: "tool" as const,
      content: [
        { type: "tool-approval-response", approvalId: "a1", approved: false },
      ],
    },
  ].map((message) => ({ status: "success", message }));
  expect(stepWaits(step).kind).toBe("answered");
});

test("a structured-output reply whose provider-executed call asks for approval keeps its request open", async () => {
  const s = await setup([
    {
      type: "tool-call",
      toolCallId: "m1",
      toolName: "mcp_tool",
      input: "{}",
      providerExecuted: true,
      dynamic: true,
    },
    { type: "tool-approval-request", approvalId: "p1", toolCallId: "m1" },
  ]);
  const output = await s
    .run(async (ctx) => {
      const result = await s.agent.generateText(
        ctx,
        { threadId: s.threadId },
        {
          ...s.at,
          output: Output.object({ schema: z.object({ n: z.number() }) }),
        },
      );
      return result.output;
    })
    .catch((e: Error) => e.message);
  const decided = await s.t
    .mutation((ctx) =>
      s.agent.approveToolCall(ctx, { threadId: s.threadId, approvalId: "p1" }),
    )
    .then(
      () => "accepted",
      (e: Error) => e.message,
    );
  expect({ output, decided, rows: await s.rows() }).toEqual({
    output: expect.stringContaining("No object generated"),
    decided: "accepted",
    rows: [
      ["user", "success", "Go"],
      ["assistant", "success", undefined],
      ["tool", "success", undefined],
    ],
  });
});

test("two agents with one replyKey keep their own replies", async () => {
  const s = await setup(...["Mine", "Other", "New"].map(text));
  const key = { replyKey: "summary" };
  await s.generate(key);
  await s.generate(key, s.other);
  expect([
    await s.generate(key, s.other),
    await s.generate({ ...key, regenerate: true }),
    await s.generate(key, s.other),
  ]).toEqual(["Other", "New", "Other"]);
});

test("two runs of the call at once save one reply", async () => {
  const s = await setup(text("One"), text("Two"));
  await Promise.allSettled([s.generate(), s.generate()]);
  expect(
    (await s.rows()).filter((r) => r[0] === "assistant" && r[1] === "success"),
  ).toHaveLength(1);
});

test.each(["ask", "guarded"])(
  "streamText with output keeps a reply that ended on a call to %s",
  async (tool) => {
    const s = await setup(call(tool));
    await s.run(async (ctx) => {
      const result = await s.agent.streamText(
        ctx,
        { threadId: s.threadId },
        {
          ...s.at,
          output: Output.object({ schema: z.object({ n: z.number() }) }),
        },
      );
      await result.consumeStream();
      await Promise.resolve(result.output).catch(() => {});
    });
    expect((await s.rows()).map((row) => row[1])).toEqual([
      "success",
      "success",
    ]);
  },
);

test("a retry of a reply waiting for approval doesn't run the tool, even if it no longer needs approval", async () => {
  const s = await setup(call("guarded"));
  const tools = (needsApproval: boolean) => ({
    guarded: createTool({
      inputSchema: z.object({}),
      needsApproval: async () => needsApproval,
      execute: async () => {
        s.counts.guarded++;
        return "guarded";
      },
    }),
  });
  await s.generate({ tools: tools(true) });
  await s.generate({ tools: tools(false) });
  await s.generate({
    tools: tools(false),
    toolApproval: { guarded: "approved" },
  });
  expect(s.counts).toMatchObject({ model: 1, guarded: 0 });
});

test("a retry of a reply waiting on a call that asked nothing asks for approval if the tool now needs it", async () => {
  const s = await setup(call("ask"));
  await s.generate();
  const asked = await s.run(async (ctx) => {
    const result = await s.agent.generateText(
      ctx,
      { threadId: s.threadId },
      {
        ...s.at,
        tools: {
          ask: createTool({
            inputSchema: z.object({}),
            needsApproval: true,
            execute: async () => {
              s.counts.guarded++;
              return "ran";
            },
          }),
        },
      },
    );
    return result.content.some((part) => part.type === "tool-approval-request");
  });
  expect({ asked, ran: s.counts.guarded, model: s.counts.model }).toEqual({
    asked: true,
    ran: 0,
    model: 1,
  });
});

test.each([
  ["a policy per tool", { ask: "user-approval" as const }],
  ["a policy function", () => "user-approval" as const],
])(
  "a retry of a reply waiting on a call that asked nothing asks for approval if the caller's toolApproval, %s, now asks",
  async (_, toolApproval) => {
    const s = await setup(call("ask"));
    await s.generate();
    const asked = await s.run(async (ctx) => {
      const result = await s.agent.generateText(
        ctx,
        { threadId: s.threadId },
        {
          ...s.at,
          tools: {
            ask: createTool({
              inputSchema: z.object({}),
              execute: async () => {
                s.counts.guarded++;
                return "ran";
              },
            }),
          },
          toolApproval,
        },
      );
      return result.content.some(
        (part) => part.type === "tool-approval-request",
      );
    });
    expect({ asked, ran: s.counts.guarded, model: s.counts.model }).toEqual({
      asked: true,
      ran: 0,
      model: 1,
    });
  },
);

test("a retry of a reply waiting on a call gets it back when another reply's call to the prompt reuses the call's id", async () => {
  const s = await setup(
    [{ type: "tool-call", toolCallId: "call_0", toolName: "ask", input: "{}" }],
    [
      {
        type: "tool-call",
        toolCallId: "call_0",
        toolName: "lookup",
        input: "{}",
      },
    ],
    text("Found"),
  );
  await s.generate({ replyKey: "waits" });
  expect(await s.generate({ replyKey: "looks" })).toBe("Found");
  const retried = await s.run(async (ctx) => {
    const result = await s.agent.generateText(
      ctx,
      { threadId: s.threadId },
      { ...s.at, replyKey: "waits" },
    );
    return {
      text: result.text,
      calls: result.toolCalls.map((part) => part.toolName),
    };
  });
  expect(retried).toEqual({ text: "", calls: ["ask"] });
  expect(s.counts).toMatchObject({ model: 3, lookup: 1 });
});

test("a retry of a reply waiting on a call gets it back after the app saves a call that reuses the call's id", async () => {
  const s = await setup(call("ask"), text("Again"));
  await s.generate();
  await s.t.mutation((ctx) =>
    s.agent.saveMessage(ctx, {
      threadId: s.threadId,
      ...s.at,
      message: {
        role: "assistant",
        content: [
          { type: "tool-call", toolCallId: "ask1", toolName: "ask", input: {} },
        ],
      },
    }),
  );
  const retried = await s.run(async (ctx) =>
    (
      await s.agent.generateText(ctx, { threadId: s.threadId }, s.at)
    ).toolCalls.map((part) => part.toolName),
  );
  expect({ retried, model: s.counts.model }).toEqual({
    retried: ["ask"],
    model: 1,
  });
});

test.each(["no parent", "the prompt as parent"])(
  "a tool result saved by hand with %s continues the reply",
  async (parent) => {
    const s = await setup(call("ask"), text("Answered"));
    await s.generate();
    await s.t.mutation((ctx) =>
      s.agent.saveMessage(ctx, {
        threadId: s.threadId,
        ...(parent === "no parent" ? {} : s.at),
        message: {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "ask1",
              toolName: "ask",
              output: { type: "text", value: "42" },
            },
          ],
        },
      }),
    );
    expect(await s.generate()).toBe("Answered");
  },
);

const writesItsKey = {
  toJSON: (key: string) => (key === "a" ? new Uint8Array([7]) : `at ${key}`),
};

test.each([
  ["a Buffer", Buffer.from([1, 2, 3])],
  ["a Uint8Array", new Uint8Array([1, 2, 3])],
  ["an ArrayBuffer", new Uint8Array([1, 2, 3]).buffer],
  ["a Date", new Date(0)],
  ["a URL", new URL("https://example.com/a.png")],
  ["a toJSON that writes its key", writesItsKey],
])(
  "a retry of a prompt with %s returns the reply 0.7.12-beta.0 saved under its key",
  async (_, value) => {
    const s = await setup(text("New"));
    const messages = [
      {
        role: "user",
        content: [
          {
            type: "text",
            text: "Go",
            providerOptions: { custom: { a: value, b: [value] } },
          },
        ],
      },
    ];
    const betaJSON = JSON.stringify([undefined, messages], (_, field) =>
      field instanceof ArrayBuffer ? new Uint8Array(field) : field,
    );
    const digest = await crypto.subtle.digest(
      "SHA-256",
      new TextEncoder().encode(betaJSON),
    );
    const hash = Array.from(new Uint8Array(digest), (b) =>
      b.toString(16).padStart(2, "0"),
    ).join("");
    await s.t.mutation((ctx) =>
      ctx.runMutation(components.agent.messages.addMessages, {
        threadId: s.threadId,
        promptMessageId: s.at.promptMessageId,
        agentName: "a",
        replyKey: `text:agent:"a":${hash}`,
        messages: [{ message: { role: "assistant", content: "Saved" } }],
      }),
    );
    expect({
      reply: await s.generate({ messages }),
      model: s.counts.model,
    }).toEqual({ reply: "Saved", model: 0 });
  },
);
