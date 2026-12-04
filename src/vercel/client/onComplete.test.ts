import { beforeEach, expect, test, vi } from "vitest";
import { makeFunctionReference, defineSchema } from "convex/server";
import { ConvexError } from "convex/values";
import { defineTestApp } from "convex-test";
import { APICallError } from "@ai-sdk/provider";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  abortStream,
  Agent,
  createThread,
  createTool,
  mockModel,
  vOnCompleteArgs,
  type GenerateAction,
  type OnComplete,
  type OnCompleteArgs,
} from "../index.js";

const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
const component = app.components.agent;
/** Each onComplete's result, with the reply's text it read. */
let ended: (OnCompleteArgs["result"] & { text?: string })[] = [];
/** Each model call: a reply, an error it throws, or a call that needs approval. */
let outputs: (string | Error)[] = [];
const model = mockModel({
  doStream: async () => {
    const output = outputs.shift()!;
    if (output instanceof Error) throw output;
    return mockModel({
      contentSteps: [
        output === "refund"
          ? [
              {
                type: "tool-call",
                toolCallId: "r1",
                toolName: "refund",
                input: "{}",
              },
            ]
          : [{ type: "text", text: output }],
      ],
    }).doStream({ prompt: [] } as never);
  },
});
const agent = new Agent(component, {
  name: "shop",
  languageModel: model,
  tools: {
    refund: createTool({
      inputSchema: z.object({}),
      needsApproval: true,
      execute: async () => "refunded",
    }),
  },
});
const { createTest } = app.defineModules({
  shop: {
    respond: agent.generateAction(),
    after: app.internalMutation({
      args: vOnCompleteArgs,
      handler: async (ctx, { result }) => {
        const text =
          result.kind === "success"
            ? (
                await ctx.runQuery(component.messages.getMessagesByIds, {
                  messageIds: [result.messageId],
                })
              )[0]?.text
            : undefined;
        ended.push({ ...result, text });
      },
    }),
  },
});
const respond = makeFunctionReference<"action">(
  "shop:respond",
) as unknown as GenerateAction;
const after = makeFunctionReference<"mutation">(
  "shop:after",
) as unknown as OnComplete;

beforeEach(() => {
  ended = [];
  outputs = [];
  vi.spyOn(console, "error").mockImplementation(() => {});
});

async function sent() {
  const t = createTest();
  const threadId = await t.mutation((ctx) => createThread(ctx, component, {}));
  const { messageId } = await t.mutation((ctx) =>
    agent.saveMessage(ctx, {
      threadId,
      prompt: "Hi",
      generate: respond,
      onComplete: after,
    }),
  );
  return {
    t,
    threadId,
    messageId,
    drain: () => t.finishAllScheduledFunctions(() => {}),
  };
}

test("onComplete runs once, after the reply is saved", async () => {
  const s = await sent();
  outputs.push("Hello.");
  await s.drain();
  expect(ended).toEqual([
    { kind: "success", messageId: expect.any(String), text: "Hello." },
  ]);
});

test("a failed reply reports its error, and a retry that answers reports again", async () => {
  const s = await sent();
  // A ConvexError is never retried automatically.
  outputs.push(new ConvexError("Out of credits"));
  await s.drain();
  expect(ended).toMatchObject([
    { kind: "failed", error: expect.stringContaining("Out of credits") },
  ]);
  outputs.push("Hello.");
  expect(
    await s.t.mutation((ctx) =>
      agent.retryGeneration(ctx, { threadId: s.threadId }),
    ),
  ).toBe(true);
  await s.drain();
  expect(ended[1]).toMatchObject({ kind: "success", text: "Hello." });
  expect(ended).toHaveLength(2);
});

test("a model error that no retry can answer reports a failure", async () => {
  const s = await sent();
  outputs.push(
    new APICallError({
      message: "Bad request",
      url: "https://example.com",
      requestBodyValues: {},
      statusCode: 400,
    }),
  );
  await s.drain();
  expect(ended).toMatchObject([{ kind: "failed", error: "Bad request" }]);
});

test("a stopped reply reports that it was canceled", async () => {
  const s = await sent();
  await s.t.mutation((ctx) =>
    abortStream(ctx, component, {
      threadId: s.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
  await s.drain();
  expect(ended).toEqual([
    { kind: "canceled", reason: "Stopped by user", text: undefined },
  ]);
});

test("a reply that waits on an approval reports only after its continuation", async () => {
  const s = await sent();
  outputs.push("refund");
  await s.drain();
  expect(ended).toEqual([]);
  const { page } = await s.t.query((ctx) =>
    ctx.runQuery(component.messages.listMessagesByThreadId, {
      threadId: s.threadId,
      order: "asc",
    }),
  );
  const { approvalId } = page
    .flatMap((m) =>
      Array.isArray(m.message?.content) ? (m.message.content as any[]) : [],
    )
    .find((part) => part.type === "tool-approval-request");
  outputs.push("Refunded.");
  await s.t.mutation((ctx) =>
    agent.approveToolCall(ctx, {
      threadId: s.threadId,
      approvalId,
      generate: respond,
    }),
  );
  await s.drain();
  expect(ended).toMatchObject([{ kind: "success", text: "Refunded." }]);
});

test("a save without generate refuses onComplete", async () => {
  const s = await sent();
  await expect(
    s.t.mutation((ctx) =>
      agent.saveMessage(ctx, {
        threadId: s.threadId,
        prompt: "Hi",
        onComplete: after,
      }),
    ),
  ).rejects.toThrow("pass generate");
  outputs.push("Hello.");
  await s.drain();
});
