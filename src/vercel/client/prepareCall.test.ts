import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { defineSchema, makeFunctionReference } from "convex/server";
import { defineTestApp } from "convex-test";
import componentTest from "../../test.js";
import {
  Agent,
  createThread,
  mockModel,
  type GenerateAction,
} from "../index.js";

const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
const component = app.components.agent;
const answering = (text: string) =>
  mockModel({ contentSteps: [[{ type: "text", text }]] });
const agent = new Agent(component, {
  name: "shop",
  languageModel: answering("The default model."),
});
let prepared = 0;
let prepareCallFails = 0;
const { createTest } = app.defineModules({
  shop: {
    respond: agent.generateAction({
      prepareCall: async (ctx, { threadId, userId }) => {
        prepared++;
        if (prepareCallFails > 0) {
          prepareCallFails--;
          throw new Error("The plan lookup timed out");
        }
        const thread = await ctx.runQuery(component.threads.getThread, {
          threadId,
        });
        return { model: answering(`${thread?.title} for ${userId}.`) };
      },
    }),
  },
});
const respond = makeFunctionReference<"action">(
  "shop:respond",
) as unknown as GenerateAction;

beforeEach(() => {
  vi.useFakeTimers();
  vi.spyOn(console, "error").mockImplementation(() => {});
  prepared = 0;
  prepareCallFails = 0;
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

async function answer() {
  const t = createTest();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, component, { userId: "ana", title: "Orders" }),
  );
  await t.mutation((ctx) =>
    agent.saveMessage(ctx, { threadId, prompt: "Hi", generate: respond }),
  );
  const due = () =>
    t.finishAllScheduledFunctions(() => vi.advanceTimersByTime(1));
  await due();
  // A failed job runs again 2 seconds later.
  vi.advanceTimersByTime(2000);
  await due();
  const { page } = await t.query((ctx) =>
    ctx.runQuery(component.messages.listMessagesByThreadId, {
      threadId,
      order: "asc",
    }),
  );
  return page.at(-1);
}

test("prepareCall chooses the model with the job's ctx and user", async () => {
  expect(await answer()).toMatchObject({
    status: "success",
    text: "Orders for ana.",
  });
});

test("a prepareCall that throws fails the attempt, and the retry runs it again", async () => {
  prepareCallFails = 1;
  expect(await answer()).toMatchObject({
    status: "success",
    text: "Orders for ana.",
  });
  expect(prepared).toBe(2);
});
