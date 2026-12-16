import { expect, test } from "vitest";
import { defineSchema } from "convex/server";
import { getConvexSize } from "convex/values";
import { defineTestApp } from "convex-test";
import { generateText, stepCountIs, streamText, tool } from "ai";
import { z } from "zod/v4";
import {
  Agent,
  createThread,
  createTool,
  listUIMessages,
  mockModel,
} from "../index.js";
import componentTest from "../../test.js";

const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
const components = app.components;
const placed: string[] = [];
let hang = false;
let gate: Promise<void> | undefined;
let converting: "ok" | "fails" = "ok";
async function* placeInSteps({ item }: { item: string }) {
  placed.push(item);
  yield `placing ${item}`;
  yield `placed ${item}`;
}
const agent = new Agent(components.agent, {
  name: "a",
  languageModel: mockModel(),
  stopWhen: stepCountIs(3),
  tools: {
    place: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async ({ item }) => {
        placed.push(item);
        if (hang) await new Promise(() => {});
        if (gate) await gate;
        return `placed ${item}`;
      },
    }),
    // Asks once for a book: a later call for one runs unasked.
    order: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: ({ item }) => item === "book" && !placed.includes("book"),
      execute: async ({ item }) => {
        placed.push(item);
        return `placed ${item}`;
      },
    }),
    orderNoted: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: ({ item }) => item === "book",
      execute: async ({ item }) => {
        placed.push(item);
        return `placed ${item}`;
      },
      toModelOutput: ({ output }) => ({
        type: "text",
        value: `model: ${output}`,
      }),
    }),
    placeInSteps: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: placeInSteps,
    }),
    placeFromIterable: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: (input) => placeInSteps(input),
    }),
    placeInStepsWithCtx: createTool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async function* (_ctx, input) {
        yield* placeInSteps(input);
      },
    }),
    // Its result is past MAX_INLINE_BYTES, so its value is saved in file
    // storage.
    placeBulky: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async ({ item }) => {
        placed.push(item);
        return item.repeat(200_000);
      },
    }),
    placeDetailed: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async ({ item }) => {
        placed.push(item);
        // Too large to keep inline, with a field name Convex refuses.
        return { placed: item, $detail: "x".repeat(1_100_000) };
      },
      toModelOutput: ({ output }) => ({
        type: "text",
        value: `placed ${output.placed}`,
      }),
    }),
    placeMedium: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async ({ item }) => {
        placed.push(item);
        return item.repeat(50_000);
      },
    }),
    echo: tool({
      inputSchema: z.object({ text: z.string() }),
      execute: async ({ text }) => text,
      toModelOutput: ({ output }) => ({
        type: "text",
        value: `echo: ${output}`,
      }),
    }),
    note: tool({
      inputSchema: z.object({ text: z.string() }),
      execute: async ({ text }) => `noted ${text}`,
      toModelOutput: ({ output }) => ({ type: "text", value: output }),
    }),
    placeObject: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async ({ item }) => {
        placed.push(item);
        return { placed: item };
      },
    }),
    placeConverted: tool({
      inputSchema: z.object({ item: z.string() }),
      needsApproval: true,
      execute: async ({ item }) => {
        placed.push(item);
        return { placed: item };
      },
      toModelOutput: ({ output }) => {
        if (converting === "fails") throw new Error("Can't convert.");
        return { type: "text", value: `placed ${output.placed}` };
      },
    }),
  },
});
const textModel = (text: string) =>
  mockModel({ contentSteps: [[{ type: "text", text }]] });
const failingModel = () => mockModel({ fail: { error: "Model down." } });
const callModel = (items: string[], toolName: string) =>
  mockModel({
    contentSteps: [
      items.map((item, i) => ({
        type: "tool-call" as const,
        toolCallId: `c${i}`,
        toolName,
        input: JSON.stringify({ item }),
      })),
    ],
  });

async function requested(items = ["book"], toolName = "place") {
  placed.length = 0;
  hang = false;
  gate = undefined;
  converting = "ok";
  const t = app.defineModules({}).createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(async (ctx) => {
    await agent.generateText(
      ctx,
      { threadId },
      { prompt: "Order.", model: callModel(items, toolName) },
    );
  });
  const docs = async (at = threadId) =>
    (
      await t.query((ctx) =>
        ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
          threadId: at,
          order: "asc",
          statuses: ["success"],
        }),
      )
    ).page;
  const parts = async (at = threadId) =>
    (await docs(at)).flatMap((m: any) =>
      Array.isArray(m.message?.content) ? m.message.content : [],
    );
  const approvalIds = (await parts())
    .filter((p: any) => p.type === "tool-approval-request")
    .map((p: any) => p.approvalId as string);
  const respond = (decisions: { approvalId: string; approved: boolean }[]) =>
    t.mutation((ctx) =>
      ctx.runMutation(components.agent.messages.respondToToolCallApprovals, {
        threadId,
        agentName: "a",
        decisions,
      }),
    );
  // Every saved result, so a duplicate shows up next to the real one.
  const results = async (at = threadId) =>
    (await parts(at))
      .filter((p: any) => p.type === "tool-result")
      .map((p: any) => ({ id: p.toolCallId, output: p.output }));
  const continueAt = (
    messageId: string,
    model = textModel("Done."),
    how: "generate" | "stream" | "deltas" | "none" = "generate",
    at = threadId,
  ) =>
    t.action(async (ctx) => {
      if (how === "stream" || how === "deltas") {
        const r = await agent.streamText(
          ctx,
          { threadId: at },
          { promptMessageId: messageId, model },
          how === "deltas"
            ? { saveStreamDeltas: { chunking: "word", throttleMs: 0 } }
            : undefined,
        );
        await r.consumeStream();
        await r.text;
        return;
      }
      await agent.generateText(
        ctx,
        { threadId: at },
        { promptMessageId: messageId, model },
        how === "none"
          ? { storageOptions: { saveMessages: "none" } }
          : undefined,
      );
    });
  const toolParts = async () =>
    (
      await t.query((ctx) =>
        listUIMessages(ctx, components.agent, {
          threadId,
          paginationOpts: { cursor: null, numItems: 20 },
        }),
      )
    ).page
      .flatMap((m) => m.parts)
      .filter((p: any) => p.toolCallId === "c0");
  const settled = (p: Promise<unknown>) =>
    p.then(
      () => "ok",
      (e) => String(e).slice(0, 200),
    );
  return {
    t,
    threadId,
    approvalIds,
    respond,
    docs,
    results,
    continueAt,
    settled,
    toolParts,
  };
}

async function approved(items = ["book"], toolName?: string) {
  const r = await requested(items, toolName);
  const { messageId } = await r.respond(
    r.approvalIds.map((approvalId) => ({ approvalId, approved: true })),
  );
  return { ...r, messageId };
}

const outputs = (saved: { id: string; output: unknown }[]) =>
  saved.map(({ id, output }) => ({ id, output }));
const byId = (saved: { id: string; output: unknown }[]) =>
  outputs(saved).sort((a, b) => a.id.localeCompare(b.id));
// The tool results each of the model's calls was given.
const givenResults = (model: ReturnType<typeof mockModel>) => {
  const { doGenerateCalls, doStreamCalls } = model as unknown as Record<
    "doGenerateCalls" | "doStreamCalls",
    { prompt: { content: unknown }[] }[]
  >;
  return [...doGenerateCalls, ...doStreamCalls].map(({ prompt }) =>
    prompt.flatMap(({ content }) =>
      Array.isArray(content)
        ? content.flatMap((p) => (p.type === "tool-result" ? [p.output] : []))
        : [],
    ),
  );
};
const placedBookText = { type: "text", value: "placed book" };
const placedBook = [
  { id: "c0", output: { type: "text", value: "placed book" } },
];
const secondCall = {
  type: "error-text",
  value:
    "An approval continuation's agent.start args run one AI SDK call: call agent.start again to run another",
};
// An AI SDK call's outcome: "ok", or its error's message.
const refusal = (e: unknown) => (e instanceof Error ? e.message : String(e));
const startedElsewhere = {
  type: "error-text",
  value:
    "This approved call was started by an earlier generation that saved no result, so it was not run again. It may have taken effect.",
};

test.for([
  { toolName: "placeConverted", raw: { placed: "book" } },
  {
    toolName: "placeDetailed",
    raw: { placed: "book", $detail: "x".repeat(1_100_000) },
  },
])(
  "a continuation reusing $toolName's result reports the tool's own output, not its toModelOutput",
  async ({ toolName, raw }) => {
    const { t, threadId, messageId, results, settled, docs } = await approved(
      ["book"],
      toolName,
    );
    const streamed = (outputs: unknown[], atClaim?: () => Promise<void>) =>
      t.action(async (ctx) => {
        const runMutation = (async (ref: never, args: object) => {
          if (atClaim && "approvalId" in args && "generationId" in args) {
            await atClaim();
          }
          return ctx.runMutation(ref, args as never);
        }) as typeof ctx.runMutation;
        const r = await agent.streamText(
          { ...ctx, runMutation },
          { threadId },
          { promptMessageId: messageId, model: textModel("Done.") },
        );
        for await (const part of r.fullStream) {
          if (part.type === "tool-result") outputs.push(part.output);
        }
      });
    // Held at its claim until the other continuation has run the call.
    const reused: unknown[] = [];
    let claiming!: () => void;
    const atClaim = new Promise<void>((resolve) => (claiming = resolve));
    let go!: () => void;
    const released = new Promise<void>((resolve) => (go = resolve));
    const held = settled(
      streamed(reused, () => {
        claiming();
        return released;
      }),
    );
    await atClaim;
    const ran: unknown[] = [];
    await streamed(ran);
    go();
    await held;
    expect(ran).toEqual([raw]);
    expect(reused).toEqual([raw]);
    expect(placed).toEqual(["book"]);
    expect(outputs(await results())).toEqual(placedBook);
    for (const doc of await docs()) {
      expect(getConvexSize(doc)).toBeLessThan(1024 * 1024);
    }
  },
);

test.for([
  { toolName: "placeObject", rawOutput: undefined },
  {
    toolName: "placeConverted",
    rawOutput: { type: "text", value: '{"placed":"book"}' },
  },
])(
  "an approved $toolName's claim keeps its return value only if toModelOutput changed what the decision row saved",
  async ({ toolName, rawOutput }) => {
    const { t, threadId, approvalIds, messageId, continueAt } = await approved(
      ["book"],
      toolName,
    );
    await continueAt(messageId);
    const claim = await t.mutation((ctx) =>
      ctx.runMutation(components.agent.messages.claimApproval, {
        tool: "execute",
        threadId,
        approvalId: approvalIds[0],
        toolCallId: "c0",
        messageId,
        generationId: "later",
      }),
    );
    expect(claim).toEqual({
      kind: "result",
      part: expect.anything(),
      rawOutput,
    });
  },
);

test("an approved call's result is saved when storing its large return value fails", async () => {
  const { t, threadId, messageId, results, settled, continueAt } =
    await approved(["book"], "placeDetailed");
  const first = await settled(
    t.action(async (ctx) => {
      const storage = {
        ...ctx.storage,
        store: async () => {
          throw new Error("Storage down.");
        },
      } as typeof ctx.storage;
      await agent.generateText(
        { ...ctx, storage },
        { threadId },
        { promptMessageId: messageId, model: textModel("Done.") },
      );
    }),
  );
  const retry = await settled(continueAt(messageId));
  expect({ first, retry, saved: outputs(await results()) }).toEqual({
    first: "ok",
    retry: "ok",
    saved: placedBook,
  });
  expect(placed).toEqual(["book"]);
});

test("six approved 200 KB results answered in one decision keep its row under a document's 1 MiB", async () => {
  const items = ["book", "lamp", "desk", "sofa", "vase", "door"];
  const { continueAt, messageId, docs, results } = await approved(
    items,
    "placeMedium",
  );
  const model = textModel("Done.");
  await continueAt(messageId, model);
  expect(placed.sort()).toEqual([...items].sort());
  expect(await results()).toHaveLength(6);
  expect(givenResults(model)).toEqual([
    items.map((item) => ({ type: "text", value: item.repeat(50_000) })),
  ]);
  for (const doc of await docs()) {
    expect(getConvexSize(doc)).toBeLessThan(1024 * 1024);
  }
});

test("a generation that saves no messages at the approval leaves the call to the continuation", async () => {
  const { continueAt, messageId, results } = await approved();
  await continueAt(messageId, textModel("Orders."), "none");
  expect(placed).toEqual([]);
  await continueAt(messageId);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
});

test("a continuation whose model fails keeps the call's result, and the retry reuses it", async () => {
  const { continueAt, messageId, results, settled } = await approved();
  expect(await settled(continueAt(messageId, failingModel()))).not.toBe("ok");
  await continueAt(messageId);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
});

test("a continuation that can't read the stored result another one saved fails, and gives the model no error in its place", async () => {
  const { t, threadId, messageId, settled } = await approved(
    ["book"],
    "placeBulky",
  );
  let readsFail = false;
  let reads = 0;
  // A continuation held at its claim until it is let go. Both start before
  // either runs the call, so neither's context has its result.
  const held = (model: ReturnType<typeof mockModel>) => {
    let claiming!: () => void;
    const atClaim = new Promise<void>((resolve) => (claiming = resolve));
    let go!: () => void;
    const released = new Promise<void>((resolve) => (go = resolve));
    const done = settled(
      t.action(async (ctx) => {
        const runMutation = (async (ref: never, args: object) => {
          if ("approvalId" in args && "generationId" in args) {
            claiming();
            await released;
          }
          return ctx.runMutation(ref, args as never);
        }) as typeof ctx.runMutation;
        const storage = {
          ...ctx.storage,
          get: async (storageId: string) => {
            if (!readsFail) return ctx.storage.get(storageId);
            reads++;
            throw new Error("A stored tool result could not be read");
          },
        };
        await agent.generateText(
          { ...ctx, runMutation, storage },
          { threadId },
          { promptMessageId: messageId, model },
        );
      }),
    );
    return { atClaim, go, done };
  };
  const runner = held(textModel("Ran."));
  await runner.atClaim;
  const model = textModel("Done.");
  const reuser = held(model);
  await reuser.atClaim;
  // The runner's 800 KB result goes to file storage, so the reuser's claim
  // returns a reference to read. That read fails, as a transient storage
  // error would.
  runner.go();
  await runner.done;
  readsFail = true;
  reuser.go();
  expect(await reuser.done).toContain("A stored tool result could not be read");
  expect({ placed, reads, given: givenResults(model) }).toEqual({
    placed: ["book"],
    reads: 1,
    given: [],
  });
});

test("a streamText continuation whose model fails keeps the call's result, and the retry reuses it", async () => {
  const { continueAt, messageId, results, settled } = await approved();
  await settled(continueAt(messageId, failingModel(), "stream"));
  await continueAt(messageId, textModel("Done."), "stream");
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
});

test("with stream deltas, a continuation whose model fails keeps the call's result, and the retry reuses it", async () => {
  const { continueAt, messageId, results, settled, toolParts } =
    await approved();
  await settled(continueAt(messageId, failingModel(), "deltas"));
  await continueAt(messageId, textModel("Done."), "deltas");
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
  expect(await toolParts()).toEqual([
    expect.objectContaining({
      state: "output-available",
      output: "placed book",
    }),
  ]);
});

test("several calls approved at once keep their results when the model fails, and the retry reuses them", async () => {
  const { continueAt, messageId, results, settled } = await approved([
    "book",
    "lamp",
  ]);
  await settled(continueAt(messageId, failingModel()));
  await continueAt(messageId);
  expect(placed.sort()).toEqual(["book", "lamp"]);
  expect(byId(await results())).toEqual([
    ...placedBook,
    { id: "c1", output: { type: "text", value: "placed lamp" } },
  ]);
});

test.each([
  { toolName: "placeInSteps", yields: true },
  { toolName: "placeInStepsWithCtx", yields: true },
  { toolName: "placeFromIterable", yields: false },
])(
  "an approved call to $toolName streams its outputs as the AI SDK does, keeps its last, and a continuation claiming it after reuses it",
  async ({ toolName, yields }) => {
    const { t, threadId, messageId, results, settled } = await approved(
      ["book"],
      toolName,
    );
    type Part = { output: unknown; preliminary?: boolean };
    const streamed = (parts: Part[], atClaim?: () => Promise<void>) =>
      t.action(async (ctx) => {
        const runMutation = (async (ref: never, args: object) => {
          if (atClaim && "approvalId" in args && "generationId" in args) {
            await atClaim();
          }
          return ctx.runMutation(ref, args as never);
        }) as typeof ctx.runMutation;
        const r = await agent.streamText(
          { ...ctx, runMutation },
          { threadId },
          { promptMessageId: messageId, model: textModel("Done.") },
        );
        for await (const part of r.fullStream) {
          if (part.type === "tool-result") {
            parts.push({ output: part.output, preliminary: part.preliminary });
          }
        }
      });
    // Held at its claim until the other continuation has run the call; the
    // later continuation restarts it, so it ends with an error.
    const reused: Part[] = [];
    let claiming!: () => void;
    const atClaim = new Promise<void>((resolve) => (claiming = resolve));
    let go!: () => void;
    const released = new Promise<void>((resolve) => (go = resolve));
    const held = settled(
      streamed(reused, () => {
        claiming();
        return released;
      }),
    );
    await atClaim;
    const ran: Part[] = [];
    await streamed(ran);
    go();
    await held;
    const final = { output: "placed book", preliminary: undefined };
    expect(ran).toEqual(
      yields
        ? [
            { output: "placing book", preliminary: true },
            { output: "placed book", preliminary: true },
            final,
          ]
        : [final],
    );
    expect(reused).toEqual(
      yields ? [{ output: "placed book", preliminary: true }, final] : [final],
    );
    expect(placed).toEqual(["book"]);
    expect(outputs(await results())).toEqual(placedBook);
  },
);

test("two concurrent continuations run the call once and keep its result", async () => {
  const { continueAt, messageId, results, settled, toolParts } =
    await approved();
  const outcomes = await Promise.all([
    settled(continueAt(messageId)),
    settled(continueAt(messageId)),
  ]);
  // The later one restarts the earlier one's reply.
  expect(outcomes.sort()).toEqual(["Error: Restarting", "ok"]);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
  expect(await toolParts()).toEqual([
    expect.objectContaining({
      state: "output-available",
      output: "placed book",
    }),
  ]);
});

test("a continuation started while another runs the call keeps that run's result", async () => {
  const { continueAt, messageId, results, settled } = await approved();
  let release!: () => void;
  gate = new Promise((resolve) => (release = resolve));
  const first = settled(continueAt(messageId));
  while (placed.length === 0) await new Promise((r) => setTimeout(r, 5));
  let secondDone = false;
  const second = settled(continueAt(messageId)).finally(() => {
    secondDone = true;
  });
  while (!secondDone && placed.length < 2) {
    await new Promise((r) => setTimeout(r, 5));
  }
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual([
    { id: "c0", output: startedElsewhere },
  ]);
  release();
  await Promise.all([first, second]);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
});

test("approving one call and denying the other, each continued at once, runs the approved call once", async () => {
  const { respond, approvalIds, continueAt, results, settled } =
    await requested(["book", "lamp"]);
  const approve = await respond([
    { approvalId: approvalIds[0], approved: true },
  ]);
  const deny = await respond([{ approvalId: approvalIds[1], approved: false }]);
  await Promise.all([
    settled(continueAt(approve.messageId)),
    settled(continueAt(deny.messageId)),
  ]);
  expect(placed).toEqual(["book"]);
  expect(byId(await results())).toEqual([
    ...placedBook,
    { id: "c1", output: { type: "execution-denied" } },
  ]);
});

test("a second approval request reusing an answered call's id has its approved call claimed: the retry reuses its result", async () => {
  const { continueAt, messageId, docs, respond, results, settled } =
    await approved();
  await continueAt(
    messageId,
    mockModel({
      contentSteps: [
        [
          {
            type: "tool-call",
            toolCallId: "c0",
            toolName: "place",
            input: JSON.stringify({ item: "pen" }),
          },
        ],
      ],
    }),
  );
  const [, second] = (await docs())
    .flatMap((m: any) =>
      Array.isArray(m.message?.content) ? m.message.content : [],
    )
    .filter((p: any) => p.type === "tool-approval-request");
  const { messageId: decided } = await respond([
    { approvalId: second.approvalId, approved: true },
  ]);
  const first = await settled(continueAt(decided, failingModel()));
  const retry = await settled(continueAt(decided));
  expect({ first, retry, placed }).toEqual({
    first: expect.stringContaining("Model down."),
    retry: "ok",
    placed: ["book", "pen"],
  });
  expect(outputs(await results())).toEqual([
    ...placedBook,
    { id: "c0", output: { type: "text", value: "placed pen" } },
  ]);
});

test("a continuation that never returns while running the call, then a retry, does not run it again", async () => {
  const { continueAt, messageId, results } = await approved();
  hang = true;
  void continueAt(messageId).catch(() => {});
  while (placed.length === 0) await new Promise((r) => setTimeout(r, 5));
  hang = false;
  await continueAt(messageId);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual([
    { id: "c0", output: startedElsewhere },
  ]);
});

test("a continuation whose claim fails leaves the approved call to the next one, which runs it", async () => {
  const { t, threadId, continueAt, messageId, results, settled } =
    await approved();
  // The claim mutation fails before it reaches the component, as one that
  // runs out of retries does.
  const failed = await settled(
    t.action(async (ctx) => {
      const runMutation = (async (ref: never, args: object) => {
        if ("approvalId" in args && "toolCallId" in args)
          throw new Error("Claim failed.");
        return ctx.runMutation(ref, args as never);
      }) as typeof ctx.runMutation;
      await agent.generateText(
        { ...ctx, runMutation },
        { threadId },
        { promptMessageId: messageId, model: textModel("Done.") },
      );
    }),
  );
  const savedAfterFailure = await results();
  await continueAt(messageId);
  expect({ failed, savedAfterFailure, placed }).toEqual({
    failed: expect.stringContaining("Claim failed."),
    savedAfterFailure: [],
    placed: ["book"],
  });
  expect(outputs(await results())).toEqual(placedBook);
});

test("agent.start with its own prepareStep, whose claim fails, fails its generation as a failed step save does: the next continuation runs the call", async () => {
  const { t, threadId, continueAt, messageId, results } = await approved();
  const returned = await t.action(async (ctx) => {
    const runMutation = (async (ref: never, args: object) => {
      if ("approvalId" in args && "toolCallId" in args)
        throw new Error("Claim failed.");
      return ctx.runMutation(ref, args as never);
    }) as typeof ctx.runMutation;
    const { args, save } = await agent.start(
      { ...ctx, runMutation },
      { promptMessageId: messageId, model: textModel("Done.") },
      { threadId },
    );
    const r = await generateText({
      ...args,
      prepareStep: async () => undefined,
      onStepEnd: (step) => save({ step }),
    });
    return r.text;
  });
  const unsaved = (
    await t.query((ctx) =>
      ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      }),
    )
  ).page
    .filter((m) => m.status !== "success")
    .map((m) => [m.status, m.error]);
  await continueAt(messageId);
  expect({ returned, unsaved, placed }).toEqual({
    returned: "Done.",
    unsaved: [["failed", expect.stringContaining("Claim failed.")]],
    placed: ["book"],
  });
  expect(outputs(await results())).toEqual(placedBook);
});

test("an approved call whose toModelOutput throws after it ran keeps no error as its result: the retry doesn't run it again", async () => {
  const { continueAt, messageId, results, settled } = await approved(
    ["book"],
    "placeConverted",
  );
  converting = "fails";
  const failed = await settled(continueAt(messageId));
  const savedAfterFailure = await results();
  converting = "ok";
  await continueAt(messageId);
  expect({ failed, savedAfterFailure, placed }).toEqual({
    failed: expect.stringContaining("Can't convert."),
    savedAfterFailure: [],
    placed: ["book"],
  });
  expect(outputs(await results())).toEqual([
    { id: "c0", output: startedElsewhere },
  ]);
});

test("a copy of a thread with an approved call runs it once, and its retry reuses the result", async () => {
  const { t, threadId, continueAt, docs, results, settled } = await approved();
  const copy = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action((ctx) =>
    ctx.runAction(components.agent.messages.cloneThread, {
      sourceThreadId: threadId,
      targetThreadId: copy,
    }),
  );
  const decision = (await docs(copy)).find(
    (m: any) =>
      m.message?.role === "tool" &&
      m.message.content.some((p: any) => p.type === "tool-approval-response"),
  )!;
  await settled(continueAt(decision._id, failingModel(), "generate", copy));
  await continueAt(decision._id, textModel("Done."), "generate", copy);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results(copy))).toEqual(placedBook);
  expect(await results()).toEqual([]);
});

test("a copy of a thread whose continuation claimed the call but saved no result does not run it again", async () => {
  const { t, threadId, continueAt, messageId, docs, results } =
    await approved();
  hang = true;
  void continueAt(messageId).catch(() => {});
  while (placed.length === 0) await new Promise((r) => setTimeout(r, 5));
  hang = false;
  const copy = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action((ctx) =>
    ctx.runAction(components.agent.messages.cloneThread, {
      sourceThreadId: threadId,
      targetThreadId: copy,
    }),
  );
  const decision = (await docs(copy)).find(
    (m: any) =>
      m.message?.role === "tool" &&
      m.message.content.some((p: any) => p.type === "tool-approval-response"),
  )!;
  await continueAt(decision._id, textModel("Done."), "generate", copy);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results(copy))).toEqual([
    { id: "c0", output: startedElsewhere },
  ]);
});

test("agent.start with the AI SDK's generateText keeps the approved call's result", async () => {
  const { t, threadId, continueAt, messageId, results } = await approved();
  await t.action(async (ctx) => {
    const { args, save, fail } = await agent.start(
      ctx,
      { promptMessageId: messageId, model: textModel("Done.") },
      { threadId },
    );
    try {
      await generateText({
        ...args,
        onStepFinish: (step) => save({ step }),
      });
    } catch (e) {
      await fail(String(e));
      throw e;
    }
  });
  await continueAt(messageId);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
});

test("agent.start with its own prepareStep passed to the AI SDK keeps the approved call's result", async () => {
  const { t, threadId, continueAt, messageId, results } = await approved();
  await t.action(async (ctx) => {
    const { args, save } = await agent.start(
      ctx,
      { promptMessageId: messageId, model: textModel("Done.") },
      { threadId },
    );
    await generateText({
      ...args,
      prepareStep: async () => undefined,
      onStepFinish: (step) => save({ step }),
    });
  });
  await continueAt(messageId);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
});

test("approving again after the decision row holding the call's result is deleted refuses the call as started elsewhere", async () => {
  const { t, respond, approvalIds, continueAt, messageId, results } =
    await approved();
  await continueAt(messageId);
  await t.mutation((ctx) =>
    ctx.runMutation(components.agent.messages.deleteByIds, {
      messageIds: [messageId as any],
    }),
  );
  const again = await respond(
    approvalIds.map((approvalId) => ({ approvalId, approved: true })),
  );
  await continueAt(again.messageId);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual([
    { id: "c0", output: startedElsewhere },
  ]);
});

test.each([
  ["its own prepareStep", false, secondCall.value],
  ["a prepareStep of the caller's own", true, "ok"],
] as const)(
  "a second AI SDK call on the same agent.start args, with %s, gets the approved call refused: the call runs once",
  async (_, replaced, outcome) => {
    const { t, threadId, messageId, results } = await approved();
    const model = mockModel({
      contentSteps: [
        [{ type: "text", text: "First." }],
        [{ type: "text", text: "Second." }],
      ],
    });
    const outcomes = await t.action(async (ctx) => {
      const { args, save } = await agent.start(
        ctx,
        { promptMessageId: messageId, model },
        { threadId },
      );
      const call = (own: boolean) =>
        generateText({
          ...args,
          ...(own ? {} : { prepareStep: () => undefined }),
          onStepFinish: (step) => save({ step }),
        }).then(() => "ok", refusal);
      return [await call(true), await call(!replaced)];
    });
    expect({
      outcomes,
      placed,
      given: givenResults(model),
      results: outputs(await results()),
    }).toEqual({
      outcomes: ["ok", outcome],
      placed: ["book"],
      given: replaced ? [[placedBookText], [secondCall]] : [[placedBookText]],
      results: placedBook,
    });
  },
);

test("two overlapping AI SDK calls on the same agent.start args run the approved call once, and refuse the later one", async () => {
  const { t, threadId, messageId } = await approved();
  const model = mockModel({
    contentSteps: [
      [{ type: "text", text: "First." }],
      [{ type: "text", text: "Second." }],
    ],
  });
  let open!: () => void;
  const firstStepDone = new Promise<void>((resolve) => (open = resolve));
  let started = 0;
  const outcomes = await t.action(async (ctx) => {
    const { args, save } = await agent.start(
      ctx,
      { promptMessageId: messageId, model },
      { threadId },
    );
    const call = () =>
      generateText({
        ...args,
        // The second call waits here until the first has run and answered.
        onStart: async () => {
          if (started++ === 1) await firstStepDone;
        },
        onStepFinish: async (step) => {
          open();
          await save({ step });
        },
      }).then(() => "ok", refusal);
    return Promise.all([call(), call()]);
  });
  expect({ outcomes, placed, given: givenResults(model) }).toEqual({
    outcomes: ["ok", secondCall.value],
    placed: ["book"],
    given: [[placedBookText]],
  });
});

test("a later step's call reusing the id of an approved call another continuation ran gives the model its own result", async () => {
  const { t, threadId, messageId, results, settled } = await approved();
  // A continuation held at its claim until it is let go.
  const held = (model: ReturnType<typeof mockModel>) => {
    let claiming!: () => void;
    const atClaim = new Promise<void>((resolve) => (claiming = resolve));
    let go!: () => void;
    const released = new Promise<void>((resolve) => (go = resolve));
    const done = settled(
      t.action(async (ctx) => {
        const runMutation = (async (ref: never, args: object) => {
          if ("approvalId" in args && "generationId" in args) {
            claiming();
            await released;
          }
          return ctx.runMutation(ref, args as never);
        }) as typeof ctx.runMutation;
        await agent.generateText(
          { ...ctx, runMutation },
          { threadId },
          { promptMessageId: messageId, model },
        );
      }),
    );
    return { atClaim, go, done };
  };
  const first = held(textModel("Replaced."));
  await first.atClaim;
  const second = held(
    mockModel({
      contentSteps: [
        [
          {
            type: "tool-call",
            toolCallId: "c0",
            toolName: "note",
            input: JSON.stringify({ text: "x" }),
          },
        ],
        [{ type: "text", text: "Done." }],
      ],
    }),
  );
  await second.atClaim;
  first.go();
  await first.done;
  second.go();
  expect(await second.done).toBe("ok");
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual([
    ...placedBook,
    { id: "c0", output: { type: "text", value: "noted x" } },
  ]);
});

test("a later step's call reusing the id of the approved call its own continuation ran gets its own result", async () => {
  const { continueAt, messageId, results } = await approved();
  const model = mockModel({
    contentSteps: [
      [
        {
          type: "tool-call",
          toolCallId: "c0",
          toolName: "note",
          input: JSON.stringify({ text: "x" }),
        },
      ],
      [{ type: "text", text: "Done." }],
    ],
  });
  await continueAt(messageId, model);
  expect({
    placed,
    given: givenResults(model),
    saved: outputs(await results()),
  }).toEqual({
    placed: ["book"],
    given: [
      [placedBookText],
      [placedBookText, { type: "text", value: "noted x" }],
    ],
    saved: [
      ...placedBook,
      { id: "c0", output: { type: "text", value: "noted x" } },
    ],
  });
});

test("a sibling's continuation reusing an undecided call's id leaves that call's approval to decide", async () => {
  const { approvalIds, respond, continueAt, results } = await requested([
    "book",
    "lamp",
  ]);
  const lamp = await respond([{ approvalId: approvalIds[1], approved: true }]);
  await continueAt(
    lamp.messageId,
    mockModel({
      contentSteps: [
        [
          {
            type: "tool-call",
            toolCallId: "c0",
            toolName: "note",
            input: JSON.stringify({ text: "x" }),
          },
        ],
        [{ type: "text", text: "Waiting on the book." }],
      ],
    }),
  );
  const book = await respond([{ approvalId: approvalIds[0], approved: true }]);
  await continueAt(book.messageId);
  expect({
    placed,
    saved: outputs(await results()),
  }).toEqual({
    placed: ["lamp", "book"],
    saved: [
      { id: "c1", output: { type: "text", value: "placed lamp" } },
      { id: "c0", output: { type: "text", value: "noted x" } },
      ...placedBook,
    ],
  });
});

test("agent.start args reused with the caller's own onStart run the approved call once, and refuse the later call", async () => {
  const { t, threadId, messageId } = await approved();
  const model = mockModel({
    contentSteps: [
      [{ type: "text", text: "First." }],
      [{ type: "text", text: "Second." }],
    ],
  });
  const outcomes = await t.action(async (ctx) => {
    const { args, save } = await agent.start(
      ctx,
      { promptMessageId: messageId, model },
      { threadId },
    );
    const call = () =>
      generateText({
        ...args,
        onStart: () => {},
        onStepFinish: (step) => save({ step }),
      }).then(() => "ok", refusal);
    return [await call(), await call()];
  });
  expect({ outcomes, placed, given: givenResults(model) }).toEqual({
    outcomes: ["ok", secondCall.value],
    placed: ["book"],
    given: [[placedBookText]],
  });
});

test.each([
  [
    "another tool runs as its own",
    "place",
    "note",
    { text: "x" },
    ["book"],
    { type: "text", value: "noted x" },
  ],
  [
    "the same tool with other input runs as its own",
    "order",
    "order",
    { item: "pen" },
    ["book", "pen"],
    { type: "text", value: "placed pen" },
  ],
  [
    "the same tool with the same input runs as its own",
    "order",
    "order",
    { item: "book" },
    ["book", "book"],
    { type: "text", value: "placed book" },
  ],
] as const)(
  "after a continuation stored the approved call's result, a step given back the initial messages, reusing its id: %s",
  async (_, approvedTool, toolName, input, effects, output) => {
    const { t, threadId, messageId, continueAt, results } = await approved(
      ["book"],
      approvedTool,
    );
    await continueAt(messageId);
    const model = mockModel({
      contentSteps: [
        [
          {
            type: "tool-call",
            toolCallId: "c0",
            toolName,
            input: JSON.stringify(input),
          },
        ],
        [{ type: "text", text: "Done." }],
      ],
    });
    await t.action(async (ctx) => {
      const { args, save } = await agent.start(
        ctx,
        { promptMessageId: messageId, model },
        { threadId },
      );
      const own = (args as Parameters<typeof generateText>[0]).prepareStep;
      await generateText({
        ...args,
        prepareStep: async (step) => {
          await own?.(step);
          return step.stepNumber === 0
            ? { messages: step.initialMessages }
            : undefined;
        },
        onStepFinish: (step) => save({ step }),
      });
    });
    expect({ placed, saved: outputs(await results()) }).toEqual({
      placed: effects,
      saved: [...placedBook, { id: "c0", output }],
    });
  },
);

test.each([
  ["generate", "the same tool", "orderNoted", { item: "pen" }, ["book", "pen"]],
  ["stream", "the same tool", "orderNoted", { item: "pen" }, ["book", "pen"]],
  // Its output equals the stored result's.
  [
    "generate",
    "another tool",
    "echo",
    { text: "model: placed book" },
    ["book"],
  ],
  ["stream", "another tool", "echo", { text: "model: placed book" }, ["book"]],
] as const)(
  "with %s, a result another continuation stored reaches the model as stored, and a later call to %s reusing its id gets its own",
  async (how, _, toolName, input, effects) => {
    const { t, threadId, messageId, results, settled } = await approved(
      ["book"],
      "orderNoted",
    );
    // A continuation held at its claim until it is let go.
    const held = (model: ReturnType<typeof mockModel>) => {
      let claiming!: () => void;
      const atClaim = new Promise<void>((resolve) => (claiming = resolve));
      let go!: () => void;
      const released = new Promise<void>((resolve) => (go = resolve));
      const done = settled(
        t.action(async (ctx) => {
          const runMutation = (async (ref: never, args: object) => {
            if ("approvalId" in args && "generationId" in args) {
              claiming();
              await released;
            }
            return ctx.runMutation(ref, args as never);
          }) as typeof ctx.runMutation;
          const at = { ...ctx, runMutation };
          const promptArgs = { promptMessageId: messageId, model };
          if (how === "generate") {
            await agent.generateText(at, { threadId }, promptArgs);
            return;
          }
          const r = await agent.streamText(at, { threadId }, promptArgs);
          await r.consumeStream();
          await r.text;
        }),
      );
      return { atClaim, go, done };
    };
    const model = mockModel({
      contentSteps: [
        [
          {
            type: "tool-call",
            toolCallId: "c0",
            toolName,
            input: JSON.stringify(input),
          },
        ],
        [{ type: "text", text: "Done." }],
      ],
    });
    const runner = held(textModel("Ran."));
    await runner.atClaim;
    const reuser = held(model);
    await reuser.atClaim;
    runner.go();
    await runner.done;
    reuser.go();
    expect(await reuser.done).toBe("ok");
    const stored = { type: "text", value: "model: placed book" };
    const own = {
      type: "text",
      value:
        toolName === "echo" ? "echo: model: placed book" : "model: placed pen",
    };
    expect({
      placed,
      given: givenResults(model),
      saved: outputs(await results()),
    }).toEqual({
      placed: effects,
      given: [[stored], [stored, own]],
      saved: [
        { id: "c0", output: stored },
        { id: "c0", output: own },
      ],
    });
  },
);

test("agent.start without an approval runs every AI SDK call on its args", async () => {
  placed.length = 0;
  const t = app.defineModules({}).createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const call0 = {
    type: "tool-call" as const,
    toolCallId: "c0",
    toolName: "order",
    input: JSON.stringify({ item: "pen" }),
  };
  const done = { type: "text" as const, text: "Done." };
  const model = mockModel({
    contentSteps: [[call0], [done], [call0], [done]],
  });
  const outcomes = await t.action(async (ctx) => {
    const { args, save } = await agent.start(
      ctx,
      { prompt: "Order.", model },
      { threadId },
    );
    const call = () =>
      generateText({
        ...args,
        onStepFinish: (step) => save({ step }),
      }).then(() => "ok", refusal);
    return [await call(), await call()];
  });
  expect({ outcomes, placed }).toEqual({
    outcomes: ["ok", "ok"],
    placed: ["pen", "pen"],
  });
});

test.each([
  [
    "two generateText on the same start() args",
    "place",
    false,
    "same",
    "generate",
    2,
  ],
  [
    "three generateText on the same start() args",
    "place",
    false,
    "same",
    "generate",
    3,
  ],
  [
    "two streamText on the same start() args",
    "place",
    false,
    "same",
    "stream",
    2,
  ],
  [
    "generateText and streamText on the same start() args",
    "place",
    false,
    "same",
    "mixed",
    2,
  ],
  [
    "two generateText on the same args, generator tool",
    "placeInSteps",
    false,
    "same",
    "generate",
    2,
  ],
  [
    "two separate start() calls, each generateText",
    "place",
    false,
    "separate",
    "generate",
    2,
  ],
  [
    "two generateText on the same args after an earlier run stored it",
    "place",
    true,
    "same",
    "generate",
    2,
  ],
] as const)(
  "%s at once run the approved call once, and its decision keeps the call's result",
  async (_, toolName, prior, how, sdk, n) => {
    const { t, threadId, messageId, continueAt, results } = await approved(
      ["book"],
      toolName,
    );
    if (prior) await continueAt(messageId);
    const model = mockModel({
      contentSteps: Array.from({ length: n }, (_, i) => [
        { type: "text" as const, text: `Reply ${i}.` },
      ]),
    });
    const outcomes = await t.action(async (ctx) => {
      const started =
        how === "same"
          ? await agent.start(
              ctx,
              { promptMessageId: messageId, model },
              { threadId },
            )
          : undefined;
      const one = async (i: number) => {
        const { args, save } =
          started ??
          (await agent.start(
            ctx,
            { promptMessageId: messageId, model },
            { threadId },
          ));
        if (sdk === "generate" || (sdk === "mixed" && i === 0)) {
          return generateText({
            ...args,
            onStepFinish: (step) => save({ step }),
          }).then(() => "ok", refusal);
        }
        let error: unknown;
        const r = streamText({
          ...args,
          onStepFinish: (step) => save({ step }),
          onError: (event) => {
            error = event.error;
          },
        });
        await r.consumeStream();
        return error ? refusal(error) : "ok";
      };
      return Promise.all(Array.from({ length: n }, (_, i) => one(i)));
    });
    const later = textModel("Later.");
    await t.action(async (ctx) => {
      await agent.generateText(
        ctx,
        { threadId },
        { promptMessageId: messageId, model: later, regenerate: true },
      );
    });
    // The first claim on a call wins; a later one on the same args is a
    // second AI SDK call. Another start() is another generation.
    const refused = how === "same" && !prior;
    expect({
      placed,
      outcomes: [...outcomes].sort(),
      results: outputs(await results()),
      laterGot: givenResults(later),
    }).toEqual({
      placed: ["book"],
      outcomes: Array.from({ length: n }, (_, i) =>
        i > 0 && refused ? secondCall.value : "ok",
      ).sort(),
      results: placedBook,
      laterGot: [[placedBookText]],
    });
  },
);

test("after the call's runner died past its effect, before answering, the next continuation keeps the stand-in, and later turns see it", async () => {
  const { t, threadId, continueAt, messageId, docs } = await approved();
  hang = true;
  void continueAt(messageId).catch(() => {});
  while (placed.length === 0) await new Promise((r) => setTimeout(r, 5));
  hang = false;
  const first = textModel("First.");
  const second = textModel("Second.");
  await continueAt(messageId, first);
  // A plain retry would return the first continuation's reply.
  await t.action(async (ctx) => {
    await agent.generateText(
      ctx,
      { threadId },
      { promptMessageId: messageId, model: second, regenerate: true },
    );
  });
  const next = textModel("Next.");
  await t.action(async (ctx) => {
    await agent.generateText(
      ctx,
      { threadId },
      { prompt: "Next.", model: next },
    );
  });
  const decision = (await docs()).find((d: any) => d._id === messageId) as any;
  expect({
    placed,
    firstGot: givenResults(first),
    secondGot: givenResults(second),
    nextGot: givenResults(next),
    decided: decision.message.content
      .filter((p: any) => p.type === "tool-result")
      .map((p: any) => p.output),
  }).toEqual({
    placed: ["book"],
    firstGot: [[startedElsewhere]],
    secondGot: [[startedElsewhere]],
    nextGot: [[startedElsewhere]],
    decided: [startedElsewhere],
  });
});
