import { expect, test } from "vitest";
import { api } from "./_generated/api.js";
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
  const claim = (generationId: string) =>
    t.mutation(api.messages.claimApproval, {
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
  expect(await claim("first")).toEqual({ kind: "run" });
  expect(await claim("second")).toEqual({ kind: "refused", answered: false });
  await answer("second", "not run again");
  expect(await results()).toEqual(["not run again"]);
  await answer("first", "placed");
  expect(await results()).toEqual(["placed"]);
  await answer("third", "not run again");
  expect(await results()).toEqual(["placed"]);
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

test("a generation a retry restarted before it claimed the call leaves the call to the retry", async () => {
  const { t, threadId, decision } = await approvedRequest();
  const start = async (generationId: string) => {
    const { messages } = await t.mutation(api.messages.addMessages, {
      threadId,
      promptMessageId: decision,
      failPendingSteps: true,
      generationId,
      messages: [
        { message: { role: "assistant", content: [] }, status: "pending" },
      ],
    });
    return messages[0]._id as Id<"messages">;
  };
  const claim = (generationId: string, pendingMessageId: Id<"messages">) =>
    t.mutation(api.messages.claimApproval, {
      threadId,
      approvalId: "a0",
      toolCallId: "c0",
      messageId: decision,
      generationId,
      pendingMessageId,
    });
  const first = await start("first");
  // The retry's addMessages fails the first generation's pending message.
  const second = await start("second");
  expect(await claim("first", first)).toEqual({ kind: "restarted" });
  expect(await claim("second", second)).toEqual({ kind: "run" });
});
