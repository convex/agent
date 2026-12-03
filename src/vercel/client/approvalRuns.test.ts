import { expect, test, vi } from "vitest";
import { defineSchema } from "convex/server";
import { defineTestApp } from "convex-test";
import { generateText, stepCountIs, tool } from "ai";
import { z } from "zod/v4";
import { Agent, createThread, listUIMessages, mockModel } from "../index.js";
import componentTest from "../../test.js";

const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
const components = app.components;
const placed: string[] = [];
let hang = false;
let gate: Promise<void> | undefined;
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
  },
});
const textModel = (text: string) =>
  mockModel({ contentSteps: [[{ type: "text", text }]] });
const failingModel = () => mockModel({ fail: { error: "Model down." } });
const callModel = (items: string[]) =>
  mockModel({
    contentSteps: [
      items.map((item, i) => ({
        type: "tool-call" as const,
        toolCallId: `c${i}`,
        toolName: "place",
        input: JSON.stringify({ item }),
      })),
    ],
  });

async function requested(items = ["book"]) {
  placed.length = 0;
  hang = false;
  gate = undefined;
  const t = app.defineModules({}).createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(async (ctx) => {
    await agent.generateText(
      ctx,
      { threadId },
      { prompt: "Order.", model: callModel(items) },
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

async function approved(items = ["book"]) {
  const r = await requested(items);
  const { messageId } = await r.respond(
    r.approvalIds.map((approvalId) => ({ approvalId, approved: true })),
  );
  return { ...r, messageId };
}

const outputs = (saved: { id: string; output: unknown }[]) =>
  saved.map(({ id, output }) => ({ id, output }));
const byId = (saved: { id: string; output: unknown }[]) =>
  outputs(saved).sort((a, b) => a.id.localeCompare(b.id));
const placedBook = [
  { id: "c0", output: { type: "text", value: "placed book" } },
];
const startedElsewhere = {
  type: "error-text",
  value:
    "This approved call was started by an earlier generation that saved no result, so it was not run again. It may have taken effect.",
};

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

test("two concurrent continuations run the call once and keep its result", async () => {
  const { continueAt, messageId, results, settled, toolParts } =
    await approved();
  await Promise.all([
    settled(continueAt(messageId)),
    settled(continueAt(messageId)),
  ]);
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
  expect(await toolParts()).toEqual([
    expect.objectContaining({
      state: "output-available",
      output: "placed book",
    }),
  ]);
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

test("a continuation that never returns while running the call, then a retry, does not run it again", async () => {
  const { continueAt, messageId, results, settled } = await approved();
  hang = true;
  void continueAt(messageId).catch(() => {});
  while (placed.length === 0) await new Promise((r) => setTimeout(r, 5));
  hang = false;
  // Within an action's 10 minute limit the claimant may still be running.
  expect(await settled(continueAt(messageId))).toMatch(
    /still running an approved tool call/,
  );
  vi.useFakeTimers({ toFake: ["Date"] });
  try {
    vi.setSystemTime(Date.now() + 11 * 60 * 1000);
    await continueAt(messageId);
  } finally {
    vi.useRealTimers();
  }
  expect(placed).toEqual(["book"]);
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

test("a copy of a thread whose continuation claimed the call but saved no result does not run it again", async () => {
  const { t, threadId, continueAt, messageId, docs, results } =
    await approved();
  hang = true;
  // The source's continuation calls messages.claimApproval, then hangs in
  // the tool, so its decision row never gets a result.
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

test("agent.start with a prepareStep passed to the AI SDK keeps the approved call's result", async () => {
  const { t, threadId, continueAt, messageId, results } = await approved();
  await t.action(async (ctx) => {
    const { args, save } = await agent.start(
      ctx,
      { promptMessageId: messageId, model: textModel("Done.") },
      { threadId },
    );
    // The caller's prepareStep replaces args.prepareStep, which calls
    // approvalClaims' answer, so only save({ step }) can put the approved
    // call's result in its decision row.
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

test("approving again after the decision row holding the call's result is deleted says the result was deleted", async () => {
  const { t, respond, approvalIds, continueAt, messageId, results } =
    await approved();
  await continueAt(messageId);
  expect(outputs(await results())).toEqual(placedBook);
  // messages.deleteByIds on the decision row drops the saved result, but the
  // approvalClaims row stays until the thread is deleted.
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
    {
      id: "c0",
      output: {
        type: "error-text",
        value:
          "This approved call already ran and its result was saved, but the message holding that result was deleted, so it was not run again.",
      },
    },
  ]);
});

test("a continuation started while another runs the call fails as already running and leaves the first one's reply", async () => {
  const { t, threadId, continueAt, messageId, results, settled } =
    await approved();
  let release!: () => void;
  gate = new Promise((resolve) => (release = resolve));
  const first = settled(continueAt(messageId, textModel("First.")));
  while (placed.length === 0) await new Promise((r) => setTimeout(r, 5));
  const secondModel = textModel("Second.");
  // The first continuation's claim has no result yet and its pending message
  // is still pending, so addMessages refuses to restart it.
  expect(await settled(continueAt(messageId, secondModel))).toMatch(
    /still running an approved tool call/,
  );
  expect((secondModel as any).doGenerateCalls).toEqual([]);
  release();
  expect(await first).toBe("ok");
  expect(placed).toEqual(["book"]);
  expect(outputs(await results())).toEqual(placedBook);
  const replies = (
    await t.query((ctx) =>
      ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
        statuses: ["success", "failed", "pending"],
      }),
    )
  ).page.filter((m: any) => m.message?.role === "assistant" && m.text);
  expect(replies.map((m: any) => [m.status, m.text])).toEqual([
    ["success", "First."],
  ]);
});

test("regenerating at the user prompt after an approval does not run the approved call again", async () => {
  const { t, threadId, continueAt, messageId, docs } = await approved();
  const prompt = (await docs()).find((m: any) => m.message?.role === "user")!;
  // fetchPromptContext finds no continuation at a user prompt, so
  // startGeneration makes no approvalClaims for this generation; it still
  // must not run the call approved in the decision row after the prompt.
  await t.action(async (ctx) => {
    await agent.generateText(
      ctx,
      { threadId },
      { promptMessageId: prompt._id, model: textModel("Again.") },
    );
  });
  await continueAt(messageId);
  expect(placed).toEqual(["book"]);
});

test("approvals answered and continued one at a time each run once", async () => {
  const { respond, approvalIds, continueAt, results } = await requested([
    "book",
    "lamp",
  ]);
  const first = await respond([{ approvalId: approvalIds[0], approved: true }]);
  await continueAt(first.messageId);
  const second = await respond([
    { approvalId: approvalIds[1], approved: true },
  ]);
  await continueAt(second.messageId);
  // A stale retry of the first continuation.
  await continueAt(first.messageId);
  expect(placed.sort()).toEqual(["book", "lamp"]);
  expect(byId(await results())).toEqual([
    ...placedBook,
    { id: "c1", output: { type: "text", value: "placed lamp" } },
  ]);
});
