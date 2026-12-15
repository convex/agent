import { omitUndefined } from "../../shared.js";
import { expect, test } from "vitest";
import { MockEmbeddingModelV4 } from "ai/test";
import { makeFunctionReference } from "convex/server";
import { defineTestApp } from "convex-test";
import { defineSchema } from "convex/server";
import componentTest from "../../test.js";
import {
  Agent,
  createThread,
  mockModel,
  saveMessage,
  saveMessages,
  type GenerateAction,
} from "../index.js";

const app = defineTestApp({
  schema: defineSchema({}),
  components: { agent: componentTest },
});
const { agent: component } = app.components;
const agent = new Agent(component, {
  name: "chat",
  languageModel: mockModel({ content: [{ type: "text", text: "Hi." }] }),
});
const { createTest } = app.defineModules({
  chat: { respond: agent.generateAction() },
});
const respond = makeFunctionReference<"action">(
  "chat:respond",
) as unknown as GenerateAction;

async function setup() {
  const t = createTest();
  const newThread = () => t.mutation((ctx) => createThread(ctx, component, {}));
  const threadId = await newThread();
  return {
    t,
    threadId,
    newThread,
    /** A webhook's mutation: saves its event's text and starts the reply. */
    deliver: (idempotencyKey: string | undefined, to = threadId) =>
      t.mutation((ctx) =>
        agent.saveMessage(
          ctx,
          omitUndefined({
            threadId: to,
            prompt: "Hello",
            idempotencyKey,
            generate: respond,
          }),
        ),
      ),
    drain: () => t.finishAllScheduledFunctions(() => {}),
    rows: async (of = threadId) =>
      (
        await t.query((ctx) =>
          ctx.runQuery(component.messages.listMessagesByThreadId, {
            threadId: of,
            order: "asc",
          }),
        )
      ).page.map((m) => m.message?.role),
  };
}

test("an event delivered twice saves one message and gets one reply, before and after the reply", async () => {
  const s = await setup();
  const first = await s.deliver("evt1");
  const second = await s.deliver("evt1");
  await s.drain();
  const third = await s.deliver("evt1");
  await s.drain();
  expect([first.repeated, second.repeated, third.repeated]).toEqual([
    false,
    true,
    true,
  ]);
  expect([second.messageId, third.messageId]).toEqual([
    first.messageId,
    first.messageId,
  ]);
  expect(await s.rows()).toEqual(["user", "assistant"]);
});

test("the same text with another key, with no key, or in another thread is a new message", async () => {
  const s = await setup();
  const other = await s.newThread();
  for (const key of ["evt1", "evt2", undefined, undefined]) {
    await s.deliver(key);
    await s.drain();
  }
  await s.deliver("evt1", other);
  await s.drain();
  expect((await s.rows()).filter((role) => role === "user")).toHaveLength(4);
  expect(await s.rows(other)).toEqual(["user", "assistant"]);
});

test("two deliveries at once save one message", async () => {
  const s = await setup();
  const saved = await Promise.all([s.deliver("evt1"), s.deliver("evt1")]);
  expect(saved.map((r) => r.repeated).sort()).toEqual([false, true]);
  await s.drain();
  expect(await s.rows()).toEqual(["user", "assistant"]);
});

test("saveMessage without an Agent takes the key too, and a deleted message is saved again", async () => {
  const s = await setup();
  const save = () =>
    s.t.mutation((ctx) =>
      saveMessage(ctx, component, {
        threadId: s.threadId,
        prompt: "Hello",
        idempotencyKey: "evt1",
      }),
    );
  const { messageId } = await save();
  expect(await save()).toMatchObject({ messageId, repeated: true });
  await s.t.mutation((ctx) =>
    ctx.runMutation(component.messages.deleteByIds, {
      messageIds: [messageId],
    }),
  );
  expect(await save()).toMatchObject({ repeated: false });
  expect(await save()).toMatchObject({ repeated: true });
  expect(await s.rows()).toEqual(["user"]);
});

test("another user in the thread with the same key saves its own message", async () => {
  const s = await setup();
  const save = (userId: string) =>
    s.t.mutation((ctx) =>
      saveMessage(ctx, component, {
        threadId: s.threadId,
        userId,
        prompt: `Hello from ${userId}`,
        idempotencyKey: "1",
      }),
    );
  const a = await save("a");
  const b = await save("b");
  expect(b).toMatchObject({ repeated: false, message: { userId: "b" } });
  expect(b.messageId).not.toBe(a.messageId);
  expect(await save("b")).toMatchObject({ messageId: b.messageId });
});

test("a keyed save repeated after its thread got an owner saves nothing more", async () => {
  const s = await setup();
  const save = () =>
    s.t.mutation((ctx) =>
      saveMessage(ctx, component, {
        threadId: s.threadId,
        prompt: "Event.",
        idempotencyKey: "evt1",
      }),
    );
  const first = await save();
  await s.t.mutation((ctx) =>
    ctx.runMutation(component.threads.updateThread, {
      threadId: s.threadId,
      patch: { userId: "alice" },
    }),
  );
  const again = await save();
  expect({
    repeated: again.repeated,
    same: again.messageId === first.messageId,
  }).toEqual({ repeated: true, same: true });
});

test("a key saved with no userId repeats for its messages' user, and another user's save is its own", async () => {
  const s = await setup();
  const threadId = await s.t.mutation((ctx) =>
    createThread(ctx, component, { userId: "alice" }),
  );
  const save = (userId?: string) =>
    s.t.mutation((ctx) =>
      saveMessage(
        ctx,
        component,
        omitUndefined({
          threadId,
          userId,
          prompt: "Event.",
          idempotencyKey: "evt1",
        }),
      ),
    );
  const first = await save();
  const alice = await save("alice");
  const bob = await save("bob");
  expect({
    alice: [alice.repeated, alice.messageId === first.messageId],
    bob: [bob.repeated, bob.message.userId],
  }).toEqual({ alice: [true, true], bob: [false, "bob"] });
});

test("a key the thread's owner saved by passing its userId is not repeated by a save passing none", async () => {
  const s = await setup();
  const threadId = await s.t.mutation((ctx) =>
    createThread(ctx, component, { userId: "alice" }),
  );
  const save = (userId?: string) =>
    s.t.mutation((ctx) =>
      saveMessage(
        ctx,
        component,
        omitUndefined({
          threadId,
          userId,
          prompt: "Event.",
          idempotencyKey: "evt1",
        }),
      ),
    );
  const alice = await save("alice");
  const unowned = await save();
  expect({
    repeated: unowned.repeated,
    same: unowned.messageId === alice.messageId,
  }).toEqual({ repeated: false, same: false });
});

test("an empty idempotencyKey is refused", async () => {
  const s = await setup();
  await expect(
    s.t.mutation((ctx) =>
      saveMessage(ctx, component, {
        threadId: s.threadId,
        prompt: "Hello",
        idempotencyKey: "",
      }),
    ),
  ).rejects.toThrow("An idempotencyKey cannot be empty");
  expect(await s.rows()).toEqual([]);
});

test("after a partial delete, a repeat returns what is left and saves nothing", async () => {
  const s = await setup();
  const save = () =>
    s.t.mutation((ctx) =>
      saveMessages(ctx, component, {
        threadId: s.threadId,
        messages: [
          { role: "user", content: "first" },
          { role: "user", content: "second" },
        ],
        idempotencyKey: "evt1",
      }),
    );
  const { messages } = await save();
  await s.t.mutation((ctx) =>
    ctx.runMutation(component.messages.deleteByIds, {
      messageIds: [messages[0]._id],
    }),
  );
  const again = await save();
  expect(again.repeated).toBe(true);
  expect(again.messages.map((m) => m._id)).toEqual([messages[1]._id]);
  expect(await s.rows()).toEqual(["user"]);
});

test("a repeat finds its key before embedding, so it neither embeds nor fails on the embedder", async () => {
  let embeds = 0;
  let usage = 0;
  const embedder = new Agent(component, {
    name: "embedder",
    languageModel: mockModel(),
    embeddingModel: new MockEmbeddingModelV4({
      doEmbed: async ({ values }) => {
        if (++embeds > 1) throw new Error("The embedder is down");
        return {
          embeddings: values.map(() => Array(128).fill(0.1)),
          usage: { tokens: 1 },
          warnings: [],
        };
      },
    }),
    usageHandler: async () => {
      usage++;
    },
  });
  const s = await setup();
  const save = () =>
    s.t.action((ctx) =>
      embedder.saveMessage(ctx, {
        threadId: s.threadId,
        prompt: "Hello",
        idempotencyKey: "evt1",
      }),
    );
  const first = await save();
  const usageOfFirst = usage;
  expect(await save()).toMatchObject({
    messageId: first.messageId,
    repeated: true,
  });
  expect(embeds).toBe(1);
  expect(usage).toBe(usageOfFirst);
  expect(await s.rows()).toEqual(["user"]);
  await expect(
    s.t.action((ctx) =>
      embedder.saveMessages(ctx, {
        threadId: s.threadId,
        messages: [],
        idempotencyKey: "evt1",
      }),
    ),
  ).rejects.toThrow("An idempotencyKey needs messages to save");
});

test("a key with no messages to save is refused before a reply starts", async () => {
  const s = await setup();
  const { messageId } = await s.deliver(undefined);
  await s.drain();
  await expect(
    s.t.mutation((ctx) =>
      agent.saveMessages(ctx, {
        threadId: s.threadId,
        promptMessageId: messageId,
        messages: [],
        idempotencyKey: "evt1",
        generate: respond,
      }),
    ),
  ).rejects.toThrow("An idempotencyKey needs messages to save");
  await s.drain();
  expect(await s.rows()).toEqual(["user", "assistant"]);
});

test("a repeated keyed fill returns the row it filled", async () => {
  const s = await setup();
  const { messageId: pendingMessageId } = await s.t.mutation((ctx) =>
    saveMessage(ctx, component, {
      threadId: s.threadId,
      message: { role: "assistant", content: "" },
      metadata: { status: "pending" },
    }),
  );
  const fill = () =>
    s.t.mutation((ctx) =>
      saveMessages(ctx, component, {
        threadId: s.threadId,
        pendingMessageId,
        messages: [{ role: "assistant", content: "Hi." }],
        idempotencyKey: "fill1",
      }),
    );
  await fill();
  const again = await fill();
  expect(again.repeated).toBe(true);
  expect(again.messages.map((m) => [m._id, m.status])).toEqual([
    [pendingMessageId, "success"],
  ]);
  const { messageId: otherPendingId } = await s.t.mutation((ctx) =>
    saveMessage(ctx, component, {
      threadId: s.threadId,
      message: { role: "assistant", content: "" },
      metadata: { status: "pending" },
    }),
  );
  await expect(
    s.t.mutation((ctx) =>
      saveMessages(ctx, component, {
        threadId: s.threadId,
        pendingMessageId: otherPendingId,
        messages: [{ role: "assistant", content: "Hi." }],
        idempotencyKey: "fill1",
      }),
    ),
  ).rejects.toThrow("This idempotencyKey filled another pending message");
});

test("a key with reuseReply is refused", async () => {
  const s = await setup();
  await expect(
    s.t.mutation((ctx) =>
      ctx.runMutation(component.messages.addMessages, {
        threadId: s.threadId,
        messages: [{ message: { role: "user", content: "Hello" } }],
        idempotencyKey: "evt1",
        reuseReply: "reply1",
      }),
    ),
  ).rejects.toThrow("An idempotencyKey cannot be sent with reuseReply");
});

async function pendingRow(s: Awaited<ReturnType<typeof setup>>) {
  const { messageId } = await s.t.mutation((ctx) =>
    saveMessage(ctx, component, {
      threadId: s.threadId,
      message: { role: "assistant", content: "" },
      metadata: { status: "pending" },
    }),
  );
  return messageId;
}

test("with an embedding model, a repeated fill returns its row without embedding, and a key that filled one pending message refuses another", async () => {
  let embeds = 0;
  const embedder = new Agent(component, {
    name: "embedder",
    languageModel: mockModel(),
    embeddingModel: new MockEmbeddingModelV4({
      doEmbed: async ({ values }) => {
        embeds++;
        return {
          embeddings: values.map(() => Array(128).fill(0.1)),
          usage: { tokens: 1 },
          warnings: [],
        };
      },
    }),
  });
  const s = await setup();
  const fill = (pendingMessageId: string) =>
    s.t.action((ctx) =>
      embedder.saveMessages(ctx, {
        threadId: s.threadId,
        pendingMessageId,
        messages: [{ role: "assistant", content: "Hi." }],
        idempotencyKey: "fill1",
      }),
    );
  const first = await pendingRow(s);
  const other = await pendingRow(s);
  await fill(first);
  expect(await fill(first)).toMatchObject({
    repeated: true,
    messages: [{ _id: first, status: "success" }],
  });
  await expect(fill(other)).rejects.toThrow(
    "This idempotencyKey filled another pending message",
  );
  expect(embeds).toBe(1);
});

test("once its filled message is deleted, a key fills another pending message", async () => {
  const s = await setup();
  const fill = (pendingMessageId: string) =>
    s.t.mutation((ctx) =>
      saveMessages(ctx, component, {
        threadId: s.threadId,
        pendingMessageId,
        messages: [{ role: "assistant", content: "Hi." }],
        idempotencyKey: "fill1",
      }),
    );
  const first = await pendingRow(s);
  await fill(first);
  await s.t.mutation((ctx) =>
    ctx.runMutation(component.messages.deleteByIds, { messageIds: [first] }),
  );
  const other = await pendingRow(s);
  const again = await fill(other);
  expect(again.repeated).toBe(false);
  expect(again.messages.map((m) => [m._id, m.status])).toEqual([
    [other, "success"],
  ]);
});
