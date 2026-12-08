import { createFunctionHandle } from "convex/server";
import { expect, test } from "vitest";
import { api, internal } from "./_generated/api.js";
import type { Id } from "./_generated/dataModel.js";
import { initConvexTest } from "./setup.test.js";

async function approvedRequest() {
  const t = initConvexTest();
  const thread = await t.mutation(api.threads.createThread, {});
  const threadId = thread._id as Id<"threads">;
  await t.mutation(api.messages.addMessages, {
    threadId,
    messages: [{ message: { role: "user", content: "Order." } }],
  });
  await t.mutation(api.messages.addMessages, {
    threadId,
    messages: [
      {
        message: {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              toolCallId: "c0",
              toolName: "place",
              input: {},
            },
            {
              type: "tool-approval-request",
              approvalId: "a0",
              toolCallId: "c0",
            },
          ],
        },
      },
    ],
  });
  const { messageId } = await t.mutation(
    api.messages.respondToToolCallApprovals,
    { threadId, decisions: [{ approvalId: "a0", approved: true }] },
  );
  const decision = messageId as Id<"messages">;
  const claim = (
    generationId: string,
    tool: "execute" | "mutation" = "execute",
  ) =>
    t.mutation(api.messages.claimApproval, {
      tool,
      threadId,
      approvalId: "a0",
      toolCallId: "c0",
      messageId: decision,
      generationId,
    });
  const answer = (generationId: string, value: string) =>
    t.mutation(api.messages.answerApprovals, {
      threadId,
      generationId,
      results: [
        {
          approvalId: "a0",
          messageId: decision,
          part: {
            type: "tool-result",
            toolCallId: "c0",
            toolName: "place",
            output: { type: "text", value },
          },
        },
      ],
    });
  const results = async () => {
    const [doc] = await t.query(api.messages.getMessagesByIds, {
      messageIds: [decision],
    });
    return (doc!.message!.content as any[]).flatMap((p) =>
      p.type === "tool-result" ? [p.output.value] : [],
    );
  };
  return { t, threadId, decision, claim, answer, results };
}

test("the claimant's result replaces a stand-in, and no other generation's result replaces a result", async () => {
  const { claim, answer, results } = await approvedRequest();
  expect(await claim("first")).toEqual({ kind: "run", keyed: false });
  expect(await claim("second")).toEqual({ kind: "refused" });
  await answer("second", "not run again");
  expect(await results()).toEqual(["not run again"]);
  await answer("first", "placed");
  expect(await results()).toEqual(["placed"]);
  await answer("third", "not run again");
  expect(await results()).toEqual(["placed"]);
});

test("a mutation call claimed under its request's step passes to a retry only as a mutation call", async () => {
  const { t, threadId, claim } = await approvedRequest();
  await claim("first", "mutation");
  await t.run(async (ctx) => {
    const promptMessageId = (await ctx.db.query("messages").first())!._id;
    const turnId = await ctx.db.insert("turns", {
      threadId,
      order: 0,
      promptMessageId,
      action: "generate",
      retries: 0,
      state: {
        kind: "ended",
        outcome: { kind: "answered", reason: "Answered" },
      },
      attempt: 1,
      job: {},
      generations: 0,
      nextStep: 0,
      firstStep: 0,
    });
    const doc = (await ctx.db.query("approvalClaims").first())!;
    await ctx.db.patch("approvalClaims", doc._id, {
      key: { turnId, step: 0 },
    });
  });
  // A deploy that made the tool an execute tool would run its effect again.
  expect(await claim("second", "execute")).toEqual({ kind: "refused" });
  expect(await claim("third", "mutation")).toEqual({
    kind: "run",
    keyed: true,
  });
});

test("a claim 0.7.12-beta.0 wrote, with no tool, passes to a mutation retry, which reads the recorded run", async () => {
  const { t, threadId, decision, claim, answer, results } =
    await approvedRequest();
  await t.run(async (ctx) => {
    const promptMessageId = (await ctx.db.query("messages").first())!._id;
    const turnId = await ctx.db.insert("turns", {
      threadId,
      order: 0,
      promptMessageId,
      action: "generate",
      retries: 0,
      state: {
        kind: "ended",
        outcome: { kind: "answered", reason: "Answered" },
      },
      attempt: 1,
      job: {},
      generations: 0,
      nextStep: 0,
      firstStep: 0,
    });
    // A turn's save stamps the row that asks for approval with the turn and
    // the step, and `runMutation` finds the approved call's step by them.
    const request = (await ctx.db.query("messages").collect()).find(
      (m) => m.message?.role === "assistant",
    )!;
    await ctx.db.patch("messages", request._id, { turnId, step: 0 });
    await ctx.db.insert("approvalClaims", {
      threadId,
      approvalId: "a0",
      messageId: decision,
      generationId: "beta0",
      key: { turnId, step: 0 },
    });
  });
  const handle = await t.run(() =>
    createFunctionHandle(api.threads.createThread),
  );
  const run = (generationId: string) =>
    t.mutation(api.generations.runMutation, {
      threadId,
      mutation: handle,
      args: {},
      approvalId: "a0",
      generationId,
      toolCallId: "c0",
    });
  const threads = () =>
    t.run(async (ctx) => (await ctx.db.query("threads").collect()).length);
  const ran = await run("beta0");
  const before = await threads();
  expect(await claim("upgraded", "mutation")).toEqual({
    kind: "run",
    keyed: true,
  });
  expect({
    again: await run("upgraded"),
    created: (await threads()) - before,
    saved: await results(),
  }).toEqual({ again: ran, created: 0, saved: [] });
  // The record outlives the answer: if the decision row holding the result
  // is deleted and the call approved again, the mutation still doesn't run.
  await answer("upgraded", "placed");
  expect({
    afterAnswer: await run("upgraded"),
    created: (await threads()) - before,
  }).toEqual({ afterAnswer: ran, created: 0 });
});

test("an answer with no tool, from a claimant a mutation retry took over, saves nothing", async () => {
  const { t, threadId, claim, answer, results } = await approvedRequest();
  await claim("first", "mutation");
  await t.run(async (ctx) => {
    const promptMessageId = (await ctx.db.query("messages").first())!._id;
    const turnId = await ctx.db.insert("turns", {
      threadId,
      order: 0,
      promptMessageId,
      action: "generate",
      retries: 0,
      state: {
        kind: "ended",
        outcome: { kind: "answered", reason: "Answered" },
      },
      attempt: 1,
      job: {},
      generations: 0,
      nextStep: 0,
      firstStep: 0,
    });
    const doc = (await ctx.db.query("approvalClaims").first())!;
    await ctx.db.patch("approvalClaims", doc._id, {
      key: { turnId, step: 0 },
    });
  });
  await claim("second", "mutation");
  // As an action on the package before the upgrade sends it.
  await answer("first", "The turn ended or was retried");
  expect(await results()).toEqual([]);
});

test("a claim reuses the result its decision already holds", async () => {
  const { claim, answer } = await approvedRequest();
  await claim("first");
  await answer("first", "placed");
  expect(await claim("second")).toEqual({
    kind: "result",
    part: expect.objectContaining({
      type: "tool-result",
      toolCallId: "c0",
      output: { type: "text", value: "placed" },
    }),
  });
});

test("a thread's deletion deletes its claims", async () => {
  const { t, threadId, claim } = await approvedRequest();
  await claim("first");
  await t.action(api.threads.deleteAllForThreadIdSync, { threadId });
  expect(
    await t.run((ctx) => ctx.db.query("approvalClaims").collect()),
  ).toEqual([]);
});

test("a result for an approval its decision row doesn't hold is not saved in that row", async () => {
  const { t, threadId, decision, results } = await approvedRequest();
  const part = (toolCallId: string, value: string) => ({
    type: "tool-result" as const,
    toolCallId,
    toolName: "place",
    output: { type: "text" as const, value },
  });
  await t.mutation(api.messages.answerApprovals, {
    threadId,
    generationId: "first",
    results: [
      { approvalId: "a0", messageId: decision, part: part("c0", "placed") },
      { approvalId: "a9", messageId: decision, part: part("c9", "forged") },
    ],
  });
  expect(await results()).toEqual(["placed"]);
});

test("a thread deletion aborts a live stream only in the step that deletes the thread", async () => {
  const { t, threadId } = await approvedRequest();
  await t.mutation(api.streams.create, {
    threadId,
    order: 1,
    stepOrder: 2,
    format: "UIMessageChunk",
  });
  await t.run(async (ctx) => {
    for (const approvalId of ["b1", "b2"]) {
      const messageId = (await ctx.db.query("messages").first())!._id;
      await ctx.db.insert("approvalClaims", {
        threadId,
        approvalId,
        messageId,
        generationId: "g",
      });
    }
  });
  const whileThreadLives: string[] = [];
  let next = { threadId, limit: 1 } as Parameters<
    typeof t.mutation<typeof internal.threads._deleteThreadStep>
  >[1];
  for (let i = 0; i < 20; i++) {
    const step = await t.mutation(internal.threads._deleteThreadStep, next);
    const state = await t.run(async (ctx) =>
      (await ctx.db.get("threads", threadId))
        ? (await ctx.db.query("streamingMessages").collect()).map(
            (s) => s.state.kind,
          )
        : null,
    );
    if (state) whileThreadLives.push(...state);
    if (step.isDone) break;
    next = step.next;
  }
  expect(new Set(whileThreadLives)).toEqual(new Set(["streaming"]));
});

test("an approved call whose claim's turn a thread deletion took is refused, not run again", async () => {
  const { t, threadId, claim } = await approvedRequest();
  await claim("first");
  await t.run(async (ctx) => {
    const promptMessageId = (await ctx.db.query("messages").first())!._id;
    const turnId = await ctx.db.insert("turns", {
      threadId,
      order: 0,
      promptMessageId,
      action: "generate",
      retries: 0,
      state: {
        kind: "ended",
        outcome: { kind: "answered", reason: "Answered" },
      },
      attempt: 1,
      job: {},
      generations: 0,
      nextStep: 0,
      firstStep: 0,
    });
    const doc = (await ctx.db.query("approvalClaims").first())!;
    await ctx.db.patch("approvalClaims", doc._id, {
      key: { turnId, step: 0 },
    });
    await ctx.db.delete("turns", turnId);
  });
  const handle = await t.run(() =>
    createFunctionHandle(api.threads.createThread),
  );
  const threads = () =>
    t.run(async (ctx) => (await ctx.db.query("threads").collect()).length);
  const before = await threads();
  const ran = await t
    .mutation(api.generations.runMutation, {
      threadId,
      mutation: handle,
      args: {},
      approvalId: "a0",
      generationId: "first",
      toolCallId: "c0",
    })
    .then(
      () => "ran",
      (e: Error) => e.message,
    );
  expect({ ran, created: (await threads()) - before }).toEqual({
    ran: expect.stringContaining("The turn ended or was retried"),
    created: 0,
  });
});
