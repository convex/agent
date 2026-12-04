import { beforeEach, expect, test } from "vitest";
import { v } from "convex/values";
import { defineSchema, makeFunctionReference } from "convex/server";
import { defineTestApp } from "convex-test";
import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { stepCountIs } from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  Agent,
  createThread,
  createTool,
  mockModel,
  type GenerateAction,
} from "../index.js";
import type { ActionCtx } from "./types.js";
import { runTurnJob, TURN } from "./durable.js";

const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
const component = app.components.agent;
const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 1, text: 1, reasoning: 0 },
};

/** Each request to the payment API: the key and the amount. */
let requests: [string, number][] = [];
/** Each model call's output: charges by call id, or a reply. */
type Output = { charges: Record<string, number> } | string;
let outputs: Output[] = [];
let modelCalls = 0;
/** Whether the next job dies while its first charge runs. */
let dies = false;
/** Called once the first charge is sent, whose call then never returns. */
let die: (() => void) | undefined;
beforeEach(() => {
  requests = [];
  outputs = [];
  modelCalls = 0;
});

const agent = new Agent(component, {
  name: "shop",
  stopWhen: stepCountIs(3),
  tools: {
    charge: createTool({
      inputSchema: z.object({ amount: z.number() }),
      execute: async (_ctx, { amount }, { idempotencyKey }) => {
        requests.push([await idempotencyKey(), amount]);
        if (die) {
          die();
          die = undefined;
          await new Promise(() => {});
        }
        return "charged";
      },
    }),
    chargeApproved: createTool({
      inputSchema: z.object({ amount: z.number() }),
      needsApproval: true,
      execute: async (_ctx, { amount }, { idempotencyKey }) => {
        requests.push([await idempotencyKey(), amount]);
        return "charged";
      },
    }),
  },
  languageModel: mockModel({
    doStream: async () => {
      modelCalls++;
      const output = outputs.shift()!;
      return {
        stream: new ReadableStream<LanguageModelV4StreamPart>({
          async start(c) {
            c.enqueue({ type: "stream-start", warnings: [] });
            if (typeof output === "string") {
              c.enqueue({ type: "text-start", id: "t" });
              c.enqueue({ type: "text-delta", id: "t", delta: output });
              c.enqueue({ type: "text-end", id: "t" });
            } else {
              const charges = Object.entries(output.charges);
              for (const [toolCallId, amount] of charges) {
                c.enqueue({
                  type: "tool-call",
                  toolCallId,
                  toolName: toolCallId.startsWith("ok")
                    ? "chargeApproved"
                    : "charge",
                  input: JSON.stringify({ amount }),
                });
              }
            }
            const unified =
              typeof output === "string" ? "stop" : ("tool-calls" as const);
            c.enqueue({
              type: "finish",
              finishReason: { unified, raw: undefined },
              usage,
            });
            c.close();
          },
        }),
      };
    },
  }),
});
const { createTest } = app.defineModules({
  shop: {
    respond: app.internalAction({
      args: {
        threadId: v.string(),
        promptMessageId: v.string(),
        turn: v.string(),
        userId: v.optional(v.string()),
      },
      // As generateAction's job, but it can die partway.
      handler: (ctx, ids) =>
        runTurnJob(ctx as ActionCtx, component, ids, async () => {
          const died = new Promise<never>((_, reject) => {
            if (dies) die = () => reject(new Error("The action died"));
          });
          const { threadId, promptMessageId, turn } = ids;
          const args = { promptMessageId, [TURN]: turn };
          const reply = agent
            .streamText(ctx as ActionCtx, { threadId }, args)
            .then((result) => result.consumeStream());
          await Promise.race([reply, died]);
        }),
    }),
  },
});
const respond = makeFunctionReference<"action">(
  "shop:respond",
) as unknown as GenerateAction;

async function setup() {
  const t = createTest();
  const threadId = await t.mutation((ctx) => createThread(ctx, component, {}));
  return {
    t,
    threadId,
    send: () =>
      t.mutation((ctx) =>
        agent.saveMessage(ctx, { threadId, prompt: "Pay", generate: respond }),
      ),
    retry: () => t.mutation((ctx) => agent.retryGeneration(ctx, { threadId })),
    drain: () => t.finishAllScheduledFunctions(() => {}),
  };
}

test("a retry runs the charge it was cut off after with the same key and input, not the model's new idea", async () => {
  const s = await setup();
  outputs.push({ charges: { a: 5 } });
  dies = true;
  await s.send();
  await s.drain();
  dies = false;
  // Asked again, the model would charge another amount under another id.
  outputs.push("Paid.", { charges: { b: 7 } });
  expect(await s.retry()).toBe(true);
  await s.drain();
  expect(requests).toEqual([
    [expect.any(String), 5],
    [requests[0][0], 5],
  ]);
  expect(modelCalls).toBe(2);
});

test("each call has its own key: in one step, and in a later step that reuses its id", async () => {
  const s = await setup();
  outputs.push({ charges: { a: 1, b: 2 } }, { charges: { a: 3 } }, "Paid.");
  await s.send();
  await s.drain();
  expect(requests.map(([, amount]) => amount)).toEqual([1, 2, 3]);
  expect(new Set(requests.map(([key]) => key)).size).toBe(3);
});

test("a plain generation's call has no key, and the tool's error says why", async () => {
  const s = await setup();
  outputs.push({ charges: { a: 1 } }, "Sorry.");
  const steps = await s.t.action(async (ctx) => {
    const result = await agent.streamText(
      ctx as unknown as ActionCtx,
      { threadId: s.threadId },
      { prompt: "Pay" },
    );
    await result.consumeStream();
    return JSON.stringify(
      (await result.steps).map((step) =>
        step.content.map((part) =>
          part.type === "tool-error" ? String(part.error) : part.type,
        ),
      ),
    );
  });
  expect(requests).toEqual([]);
  expect(steps).toContain("idempotencyKey needs a durable generation");
});

test("an approved call has a key in a plain generation too", async () => {
  const s = await setup();
  outputs.push({ charges: { ok: 9 } }, "Paid.");
  await s.send();
  await s.drain();
  const { page } = await s.t.query((ctx) =>
    ctx.runQuery(component.messages.listMessagesByThreadId, {
      threadId: s.threadId,
      order: "asc",
    }),
  );
  const approvalId = page
    .flatMap((m) =>
      Array.isArray(m.message?.content) ? (m.message.content as any[]) : [],
    )
    .find((part) => part.type === "tool-approval-request").approvalId;
  const { messageId } = await s.t.mutation((ctx) =>
    agent.approveToolCall(ctx, { threadId: s.threadId, approvalId }),
  );
  await s.t.action(async (ctx) => {
    const result = await agent.streamText(
      ctx as unknown as ActionCtx,
      { threadId: s.threadId },
      { promptMessageId: messageId },
    );
    await result.consumeStream();
  });
  expect(requests).toEqual([[`${s.threadId}:${approvalId}`, 9]]);
});
