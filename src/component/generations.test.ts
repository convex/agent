import { omitUndefined } from "../shared.js";
/// <reference types="vite/client" />

import { convexTest, defineTestApp } from "convex-test";
import { expect, test, vi } from "vitest";
import { v } from "convex/values";
import {
  createFunctionHandle,
  defineSchema,
  defineTable,
  internalActionGeneric,
  makeFunctionReference,
  type GenericActionCtx,
  type GenericDataModel,
  type GenericMutationCtx,
} from "convex/server";
import agentTest from "../test.js";
import { REFUSED, USED } from "./generations.js";
import { api } from "./_generated/api.js";
import type { Id } from "./_generated/dataModel.js";
import schema from "./schema.js";
import { modules } from "./setup.test.js";

const app = defineTestApp({
  schema: defineSchema({
    orders: defineTable({ item: v.string() }),
    heard: defineTable({ hook: v.string(), statuses: v.array(v.string()) }),
  }),
  components: { agent: agentTest },
});
const agent = app.components.agent;
type Ids = {
  threadId: string;
  promptMessageId: string;
  turn: string;
  userId?: string;
};
type ActionCtx = GenericActionCtx<GenericDataModel>;
type MutationCtx = GenericMutationCtx<GenericDataModel>;
// What each job does, in the order the jobs run. "crash" throws without
// recording the return; "forget" returns without recording it.
const jobs: ((
  ctx: ActionCtx,
  ids: Ids,
) => Promise<"crash" | "forget" | void>)[] = [];
const runRef = makeFunctionReference<"action">("jobs:run");
const placeRef = makeFunctionReference<"mutation">("jobs:place");
const bulkyRef = makeFunctionReference<"mutation">("jobs:bulky");
const refundRef = makeFunctionReference<"mutation">("jobs:refund");
const hookRef = (hook: "sender" | "writer") =>
  makeFunctionReference<"mutation">(`hooks:${hook}`);
const heard = (hook: string) =>
  app.internalMutation({
    args: {
      threadId: v.string(),
      messages: v.array(v.any()),
      ended: v.optional(v.any()),
    },
    handler: async (ctx, { messages }) => {
      await ctx.db.insert("heard", {
        hook,
        statuses: messages.map((m: { kind: string; status: string }) =>
          m.kind === "delete" ? "deleted" : m.status,
        ),
      });
    },
  });
const { createTest } = app.defineModules({
  jobs: {
    run: internalActionGeneric({
      args: {
        threadId: v.string(),
        promptMessageId: v.string(),
        turn: v.string(),
        userId: v.optional(v.string()),
      },
      handler: async (ctx, ids) => {
        let error: string | undefined;
        try {
          const how = await jobs.shift()?.(ctx, ids);
          if (how === "crash") throw new Error("crashed");
          if (how === "forget") return null;
        } catch (e) {
          if ((e as Error).message === "crashed") throw e;
          error = (e as Error).message;
        }
        await ctx.runMutation(
          agent.generations.returned,
          omitUndefined({
            threadId: ids.threadId,
            turn: ids.turn,
            error,
          }),
        );
        return null;
      },
    }),
    place: app.internalMutation({
      args: { item: v.string() },
      handler: async (ctx, { item }) => {
        await ctx.db.insert("orders", { item });
        return `placed ${item}`;
      },
    }),
    // Its result is near a document's size limit.
    bulky: app.internalMutation({
      args: { item: v.string() },
      handler: async (ctx, { item }) => {
        await ctx.db.insert("orders", { item });
        return "x".repeat(900_000);
      },
    }),
    refund: app.internalMutation({
      args: { item: v.string() },
      handler: async (ctx, { item }) => {
        await ctx.db.insert("orders", { item: `refund ${item}` });
        return `refunded ${item}`;
      },
    }),
  },
  hooks: { sender: heard("sender"), writer: heard("writer") },
});

const pending = {
  message: { role: "assistant" as const, content: [] },
  status: "pending" as const,
};
const streaming = { createStream: { format: "UIMessageChunk" as const } };
// Each handle's generation and first step, as its begin returned them.
const began = new Map<string, { generation: number; step: number }>();
const at = (ids: Ids) => began.get(ids.turn) ?? { generation: 0, step: 0 };
const begin = async (
  ctx: Pick<ActionCtx, "runMutation">,
  ids: Ids,
  extra: {
    threadId?: string;
    createStream?: { format: "UIMessageChunk" };
    onSaveMessages?: string;
  } = {},
) => {
  const saved = await ctx.runMutation(agent.generations.begin, {
    threadId: ids.threadId,
    promptMessageId: ids.promptMessageId,
    turn: ids.turn,
    ...extra,
  });
  const resume = saved.resume as
    | { generation: number; steps?: { step: number }[] }
    | undefined;
  if (resume) {
    began.set(ids.turn, {
      generation: resume.generation,
      step: resume.steps?.[0]?.step ?? 0,
    });
  }
  return saved;
};
const fill = (
  ctx: ActionCtx,
  ids: Ids,
  pendingMessageId: string,
  text: string,
) =>
  ctx.runMutation(agent.generations.saveStep, {
    threadId: ids.threadId,
    promptMessageId: ids.promptMessageId,
    pendingMessageId,
    generationId: ids.turn,
    turn: ids.turn,
    ...at(ids),
    messages: [{ message: { role: "assistant", content: text } }],
  });
const fail = (ctx: ActionCtx, ids: Ids, failure: "retryable" | "final") =>
  ctx.runMutation(agent.messages.finalizeGeneration, {
    threadId: ids.threadId,
    order: 0,
    generationId: ids.turn,
    generation: at(ids).generation,
    result: { status: "failed", error: "socket hang up" },
    failure,
  });
const byHand = (ctx: ActionCtx, ids: Ids, text: string) =>
  ctx.runMutation(agent.messages.addMessages, {
    threadId: ids.threadId,
    promptMessageId: ids.promptMessageId,
    messages: [{ message: { role: "assistant", content: text } }],
  });
const place = async (
  ctx: ActionCtx | MutationCtx,
  ids: Ids,
  toolCallId = "p1",
) =>
  ctx.runMutation(agent.generations.runMutation, {
    threadId: ids.threadId,
    turn: ids.turn,
    ...at(ids),
    toolCallId,
    mutation: await createFunctionHandle(placeRef),
    args: { item: "book" },
  });
const refused = (p: Promise<unknown>) =>
  p.then(
    () => "ran",
    (e: Error) => (e.message.includes(REFUSED) ? REFUSED : e.message),
  );
function gate() {
  let open!: () => void;
  const opened = new Promise<void>((resolve) => (open = resolve));
  return { opened, open };
}

async function sent(options?: Parameters<typeof createTest>[0]) {
  jobs.length = 0;
  const t = createTest(options);
  const { threadId, promptMessageId } = await t.mutation(async (ctx) => {
    const thread = await ctx.runMutation(agent.threads.createThread, {});
    const saved = await ctx.runMutation(agent.messages.addMessages, {
      threadId: thread._id,
      messages: [{ message: { role: "user", content: "Go." } }],
      generate: await createFunctionHandle(runRef),
      onSaveMessages: await createFunctionHandle(hookRef("sender")),
    });
    return {
      threadId: thread._id,
      promptMessageId: saved.messages[0]._id,
    };
  });
  return {
    t,
    ids: { threadId, promptMessageId },
    drain: () => t.finishAllScheduledFunctions(() => {}),
    rows: async () =>
      (
        await t.query((ctx) =>
          ctx.runQuery(agent.messages.listMessagesByThreadId, {
            threadId,
            order: "asc",
          }),
        )
      ).page.map((m) => [m.message?.role, m.status, m.text]),
    retry: () =>
      t.mutation((ctx) =>
        ctx.runMutation(agent.messages.retryGeneration, { threadId }),
      ),
    orders: () => t.run((ctx) => ctx.db.query("orders").collect()),
    stop: () =>
      t.mutation((ctx) =>
        ctx.runMutation(agent.streams.abortByOrder, {
          threadId,
          order: 0,
          reason: "Stopped by user",
        }),
      ),
    /** The hooks that heard a reply end failed. */
    endings: async () =>
      (await t.run((ctx) => ctx.db.query("heard").collect()))
        .filter((h) => h.statuses.includes("failed"))
        .map((h) => h.hook),
  };
}

test("a send schedules its job with the turn's handle, and the generation given it answers the turn", async () => {
  const handles: string[] = [];
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    handles.push(ids.turn);
    const { messages } = await begin(ctx, ids);
    await fill(ctx, ids, messages[0]._id, "Hello.");
  });
  await s.drain();
  expect({
    handle: /#1$/.test(handles[0]),
    rows: await s.rows(),
    retry: await s.retry(),
  }).toEqual({
    handle: true,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Hello."],
    ],
    retry: false,
  });
});

test("a turn's handle opens one generation at a time; after it fails, its late save and mutation are refused", async () => {
  const s = await sent();
  const seen: Record<string, unknown> = {};
  jobs.push(async (ctx, ids) => {
    const first = await begin(ctx, ids);
    seen.second = await begin(ctx, ids).then(
      () => "ran",
      (e: Error) => (e.message.includes(USED) ? USED : e.message),
    );
    await fail(ctx, ids, "retryable");
    const k = at(ids).generation;
    const fallback = await begin(ctx, ids);
    seen.save = await refused(
      ctx.runMutation(agent.generations.saveStep, {
        threadId: ids.threadId,
        pendingMessageId: first.messages[0]._id,
        turn: ids.turn,
        generation: k,
        step: 0,
        messages: [{ message: { role: "assistant", content: "Late." } }],
      }),
    );
    seen.mutation = await refused(
      ctx.runMutation(agent.generations.runMutation, {
        threadId: ids.threadId,
        turn: ids.turn,
        generation: k,
        step: 0,
        toolCallId: "p1",
        mutation: await createFunctionHandle(placeRef),
        args: { item: "book" },
      }),
    );
    await fill(ctx, ids, fallback.messages[0]._id, "Fallback.");
  });
  await s.drain();
  expect({
    seen,
    orders: (await s.orders()).length,
    rows: await s.rows(),
  }).toEqual({
    seen: {
      second: USED,
      save: REFUSED,
      mutation: REFUSED,
    },
    orders: 0,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Fallback."],
    ],
  });
});

test("a save with generate needs one prompt and fills no turn's pending row", async () => {
  const s = await sent();
  let open = "";
  jobs.push(async (ctx, ids) => {
    open = (await begin(ctx, ids)).messages[0]._id;
    return "forget";
  });
  await s.drain();
  const generate = await s.t.mutation(() => createFunctionHandle(runRef));
  const save = (args: object) =>
    s.t
      .mutation((ctx) =>
        ctx.runMutation(agent.messages.addMessages, {
          threadId: s.ids.threadId,
          ...args,
          generate,
        } as never),
      )
      .then(
        () => "saved",
        (e: Error) => e.message,
      );
  const noPrompt = await save({ messages: [] });
  const both = await save({
    promptMessageId: s.ids.promptMessageId,
    messages: [{ message: { role: "user", content: "Again." } }],
  });
  const intoRow = await save({
    pendingMessageId: open,
    messages: [{ message: { role: "assistant", content: "Hi." } }],
  });
  expect({ noPrompt, both, intoRow, last: (await s.rows()).at(-1) }).toEqual({
    noPrompt: expect.stringContaining("pass one"),
    both: expect.stringContaining("not both"),
    intoRow: expect.stringContaining("fills no pending message"),
    last: ["assistant", "pending", undefined],
  });
});

test("a crashed job's retry adopts its open row; the earlier attempt's handle and another thread are refused", async () => {
  let open = "";
  let stale = "";
  const seen: Record<string, string> = {};
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    stale = ids.turn;
    open = (await begin(ctx, ids)).messages[0]._id;
    return "crash";
  });
  await s.drain();
  const again = await s.retry();
  jobs.push(async (ctx, ids) => {
    const other = await ctx.runMutation(agent.threads.createThread, {});
    seen.otherThread = await refused(begin(ctx, ids, { threadId: other._id }));
    const { messages } = await begin(ctx, ids);
    seen.adopted = String(messages[0]._id === open);
    seen.stale = await refused(
      fill(ctx, { ...ids, turn: stale }, open, "Old."),
    );
    await fill(ctx, ids, open, "Hello.");
  });
  await s.drain();
  expect({
    retried: again,
    seen,
    rows: await s.rows(),
  }).toEqual({
    retried: true,
    seen: { otherThread: REFUSED, adopted: "true", stale: REFUSED },
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Hello."],
    ],
  });
});

test("a retryable failure leaves the turn to a retry; a final one is the turn's answer, even when its job then crashes", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await fail(ctx, ids, "retryable");
  });
  await s.drain();
  const retryable = await s.retry();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await fail(ctx, ids, "final");
    return "crash";
  });
  await s.drain();
  expect({
    retried: retryable,
    after: await s.retry(),
    last: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    after: false,
    last: ["assistant", "failed", undefined],
  });
});

test("a retry reopens a failed step's first row, and the step's other failed rows leave, heard as deletes", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    const failed = { status: "failed" as const, error: "cut off" };
    await ctx.runMutation(agent.generations.saveStep, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      pendingMessageId: messages[0]._id,
      generationId: ids.turn,
      turn: ids.turn,
      ...at(ids),
      messages: [
        {
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                toolCallId: "l1",
                toolName: "lookup",
                input: {},
              },
            ],
          },
          ...failed,
        },
        {
          message: {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "l1",
                toolName: "lookup",
                output: { type: "text", value: "found" },
              },
            ],
          },
          ...failed,
        },
      ],
    });
    await fail(ctx, ids, "retryable");
  });
  await s.drain();
  await s.retry();
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids, {
      onSaveMessages: await createFunctionHandle(hookRef("writer")),
    });
    await fill(ctx, ids, messages[0]._id, "Found.");
  });
  await s.drain();
  const rows = await s.t.query((ctx) =>
    ctx.runQuery(agent.messages.listMessagesByThreadId, {
      threadId: s.ids.threadId,
      order: "asc",
    }),
  );
  const heard = await s.t.run((ctx) => ctx.db.query("heard").collect());
  expect({
    rows: rows.page.map((m) => [m.stepOrder, m.status, m.text]),
    writer: heard.filter((h) => h.hook === "writer").map((h) => h.statuses),
  }).toEqual({
    rows: [
      [0, "success", "Go."],
      [1, "success", "Found."],
    ],
    writer: [["deleted"]],
  });
});

test("a failure its generation reports after a save that opened no step, as a save whose reply was lost, fails the turn: a retry replays the saved steps", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    await fill(ctx, ids, messages[0]._id, "Done.");
    await fail(ctx, ids, "retryable");
  });
  await s.drain();
  const retried = await s.retry();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
  });
  await s.drain();
  expect({ retried, again: await s.retry(), rows: await s.rows() }).toEqual({
    retried: true,
    again: false,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Done."],
    ],
  });
});

test("a turn generation's failure after its thread's deletion took the turn ends its reply", async () => {
  const s = await sent();
  let handle = "";
  jobs.push(async (ctx, ids) => {
    handle = ids.turn;
    await begin(ctx, ids);
    return "forget";
  });
  await s.drain();
  await s.t.mutation((ctx) =>
    ctx.runMutation(agent.threads.deleteAllForThreadIdAsync, {
      threadId: s.ids.threadId,
      limit: 1,
    }),
  );
  const before = (await s.rows()).at(-1);
  const ended = await s.t
    .action((ctx) =>
      fail(ctx as unknown as ActionCtx, { ...s.ids, turn: handle }, "final"),
    )
    .then(
      () => "ended",
      (e: Error) => e.message,
    );
  expect({ before, ended, after: (await s.rows()).at(-1) }).toEqual({
    before: ["assistant", "pending", undefined],
    ended: "ended",
    after: ["assistant", "failed", undefined],
  });
});

test("a plain save at a failed turn's prompt never answers the turn", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await fail(ctx, ids, "retryable");
    await byHand(ctx, ids, "Unavailable.");
  });
  await s.drain();
  const retried = await s.retry();
  await s.drain();
  expect(retried).toBe(true);
});

test.each(["user", "system", "assistant"] as const)(
  "a %s message sent with generate leaves the reply being written alone, and gets its own",
  async (role) => {
    const s = await sent();
    jobs.push(async (ctx, ids) => {
      const { messages } = await begin(ctx, ids);
      await ctx.runMutation(agent.messages.addMessages, {
        threadId: ids.threadId,
        messages: [{ message: { role, content: "Order shipped." } }],
        generate: await createFunctionHandle(runRef),
      });
      await fill(ctx, ids, messages[0]._id, "Done.");
    });
    jobs.push(async (ctx, ids) => {
      const { messages } = await begin(ctx, ids);
      await fill(ctx, ids, messages[0]._id, "It shipped.");
    });
    await s.drain();
    expect(await s.rows()).toEqual([
      ["user", "success", "Go."],
      ["assistant", "success", "Done."],
      [role, "success", "Order shipped."],
      ["assistant", "success", "It shipped."],
    ]);
  },
);

test("a turn that ran more mutation tool calls than one transaction can read still ends answered", async () => {
  const s = await sent({ transactionLimits: true });
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    for (let i = 0; i < 20; i++) {
      await ctx.runMutation(agent.generations.runMutation, {
        threadId: ids.threadId,
        mutation: await createFunctionHandle(placeRef),
        args: { item: "book" },
        turn: ids.turn,
        ...at(ids),
        toolCallId: `p${i}`,
        content: [{ type: "text", text: "x".repeat(900_000) }],
      });
    }
    await fill(ctx, ids, messages[0]._id, "Placed.");
  });
  await s.drain();
  expect({
    reply: (await s.rows()).at(-1),
    retried: await s.retry(),
  }).toEqual({
    reply: ["assistant", "success", "Placed."],
    retried: false,
  });
});

test("a retry after a crash past many mutation tool calls with large results begins, gets each call's recorded result, and answers", async () => {
  const s = await sent({ transactionLimits: true });
  const parts = Array.from({ length: 20 }, (_, i) => ({
    type: "tool-call",
    toolCallId: `p${i}`,
    toolName: "bulky",
    input: JSON.stringify({ item: `item ${i}` }),
  }));
  const call = async (ctx: ActionCtx, ids: Ids, i: number) =>
    (await ctx.runMutation(agent.generations.runMutation, {
      threadId: ids.threadId,
      mutation: await createFunctionHandle(bulkyRef),
      args: { item: `item ${i}` },
      turn: ids.turn,
      ...at(ids),
      toolCallId: `p${i}`,
      content: parts.slice(0, i + 1),
    })) as string;
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    for (let i = 0; i < 20; i++) await call(ctx, ids, i);
    return "crash";
  });
  await s.drain();
  const retried = await s.retry();
  const seen: Record<string, unknown> = {};
  jobs.push(async (ctx, ids) => {
    const { messages, resume } = await begin(ctx, ids);
    const steps = (resume as { steps?: { calls: { content?: unknown[] }[] }[] })
      .steps;
    seen.replayed = Math.max(
      ...(steps?.[0]?.calls ?? []).map((c) => c.content?.length ?? 0),
    );
    const sizes = new Set<number>();
    for (let i = 0; i < 20; i++) sizes.add((await call(ctx, ids, i)).length);
    seen.sizes = [...sizes];
    await fill(ctx, ids, messages[0]._id, "Placed.");
  });
  await s.drain();
  expect({
    retried,
    seen,
    orders: (await s.orders()).length,
    reply: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    seen: { replayed: 20, sizes: [900_000] },
    orders: 20,
    reply: ["assistant", "success", "Placed."],
  });
});

test("a mutation tool call whose result and step content together pass a document's size is recorded, and a retry gets the result back", async () => {
  const s = await sent({ transactionLimits: true });
  // The record's row holds the step's content and the call's output. With
  // the 900 KB output inline the row would be 1.3 MB: `insertRecord` keeps
  // the output in file storage, and the retry reads it.
  const call = async (ctx: ActionCtx, ids: Ids) =>
    (await ctx.runMutation(agent.generations.runMutation, {
      threadId: ids.threadId,
      mutation: await createFunctionHandle(bulkyRef),
      args: { item: "book" },
      turn: ids.turn,
      ...at(ids),
      toolCallId: "p1",
      content: [{ type: "text", text: "x".repeat(400_000) }],
    })) as string;
  const sizes: number[] = [];
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    sizes.push((await call(ctx, ids)).length);
    return "crash";
  });
  await s.drain();
  const retried = await s.retry();
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    sizes.push((await call(ctx, ids)).length);
    await fill(ctx, ids, messages[0]._id, "Placed.");
  });
  await s.drain();
  expect({
    retried,
    sizes,
    orders: (await s.orders()).length,
    reply: (await s.rows()).at(-1),
  }).toEqual({
    retried: true,
    sizes: [900_000, 900_000],
    orders: 1,
    reply: ["assistant", "success", "Placed."],
  });
});

test("a call that runs a different mutation at a recorded key, as after a deploy, gets the recorded output and runs nothing", async () => {
  const outcomes: unknown[] = [];
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    outcomes.push(await place(ctx, ids));
    outcomes.push(
      await ctx.runMutation(agent.generations.runMutation, {
        threadId: ids.threadId,
        turn: ids.turn,
        ...at(ids),
        toolCallId: "p1",
        mutation: await createFunctionHandle(refundRef),
        args: { item: "book" },
      }),
    );
  });
  await s.drain();
  expect({
    outcomes,
    orders: (await s.orders()).map((o) => o.item),
  }).toEqual({
    outcomes: ["placed book", "placed book"],
    orders: ["book"],
  });
});

test("runMutation runs a key's mutation once, and refuses an earlier attempt's handle or another thread", async () => {
  const outputs: unknown[] = [];
  let stale: Ids | undefined;
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    stale = ids;
    await begin(ctx, ids);
    outputs.push(await place(ctx, ids), await place(ctx, ids));
    return "crash";
  });
  await s.drain();
  await s.retry();
  const gates = { began: gate(), done: gate() };
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    gates.began.open();
    await gates.done.opened;
  });
  const running = s.drain();
  await gates.began.opened;
  const other = await s.t.mutation((ctx) =>
    ctx.runMutation(agent.threads.createThread, {}),
  );
  const current = { ...stale!, turn: stale!.turn.replace(/#1$/, "#2") };
  const results = {
    stale: await refused(s.t.mutation((ctx) => place(ctx, stale!))),
    otherThread: await refused(
      s.t.mutation((ctx) => place(ctx, { ...current, threadId: other._id })),
    ),
    current: await refused(s.t.mutation((ctx) => place(ctx, current))),
  };
  gates.done.open();
  await running;
  expect({ outputs, results, orders: (await s.orders()).length }).toEqual({
    outputs: ["placed book", "placed book"],
    results: { stale: REFUSED, otherThread: REFUSED, current: "ran" },
    orders: 1,
  });
});

test("a stop of a turn's stream by id stops the turn and keeps the final delta", async () => {
  const s = await sent();
  const gates = { began: gate(), stopped: gate() };
  let streamId = "";
  jobs.push(async (ctx, ids) => {
    const saved = await begin(ctx, ids, streaming);
    streamId = saved.streamId!;
    gates.began.open();
    await gates.stopped.opened;
  });
  const running = s.drain();
  await gates.began.opened;
  const kept = await s.t.mutation((ctx) =>
    ctx.runMutation(agent.streams.abort, {
      streamId,
      reason: "Stopped by user",
      finalDelta: { streamId, start: 0, end: 1, parts: [{ type: "start" }] },
    }),
  );
  const deltas = await s.t.query((ctx) =>
    ctx.runQuery(agent.streams.listDeltas, {
      threadId: s.ids.threadId,
      cursors: [{ streamId, cursor: 0 }],
    }),
  );
  gates.stopped.open();
  await running;
  expect({ kept, deltas: deltas.length, retry: await s.retry() }).toEqual({
    kept: true,
    deltas: 1,
    retry: false,
  });
});

test("deleting a turn's prompt ends it, live or failed: no begin, no retry", async () => {
  const s = await sent();
  const gates = { began: gate(), deleted: gate() };
  let answer = "";
  jobs.push(async (ctx, ids) => {
    gates.began.open();
    await gates.deleted.opened;
    answer = await refused(begin(ctx, ids));
  });
  const running = s.drain();
  await gates.began.opened;
  await s.t.mutation((ctx) =>
    ctx.runMutation(agent.messages.deleteByIds, {
      messageIds: [s.ids.promptMessageId],
    }),
  );
  gates.deleted.open();
  await running;

  const failed = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await fail(ctx, ids, "retryable");
  });
  await failed.drain();
  await failed.t.mutation((ctx) =>
    ctx.runMutation(agent.messages.deleteByIds, {
      messageIds: [failed.ids.promptMessageId],
    }),
  );
  expect({
    answer,
    retry: await s.retry(),
    failedRetry: await failed.retry(),
  }).toEqual({ answer: REFUSED, retry: false, failedRetry: false });
});

test("a job that succeeded without recording its return reads as returned, not crashed", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    await fill(ctx, ids, messages[0]._id, "Hello.");
    return "forget";
  });
  await s.drain();
  expect(await s.retry()).toBe(false);
});

test("a plain save at a live turn's prompt leaves the turn's open row alone", async () => {
  const s = await sent();
  const gates = { began: gate(), saved: gate() };
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    gates.began.open();
    await gates.saved.opened;
    await fill(ctx, ids, messages[0]._id, "Hello.");
  });
  const running = s.drain();
  await gates.began.opened;
  await s.t.mutation((ctx) =>
    ctx.runMutation(agent.messages.addMessages, {
      threadId: s.ids.threadId,
      promptMessageId: s.ids.promptMessageId,
      messages: [pending],
    }),
  );
  gates.saved.open();
  await running;
  expect((await s.rows()).slice(0, 2)).toEqual([
    ["user", "success", "Go."],
    ["assistant", "success", "Hello."],
  ]);
});

test("aborting a stream that already finished is a no-op: the live turn goes on", async () => {
  const s = await sent();
  const gates = { finished: gate(), aborted: gate() };
  jobs.push(async (ctx, ids) => {
    const { messages, streamId } = await begin(ctx, ids, streaming);
    await ctx.runMutation(agent.streams.finish, { streamId: streamId! });
    gates.finished.open();
    await gates.aborted.opened;
    await fill(ctx, ids, messages[0]._id, "Hello.");
  });
  const running = s.drain();
  await gates.finished.opened;
  const streamId = (
    await s.t.query((ctx) =>
      ctx.runQuery(agent.streams.list, {
        threadId: s.ids.threadId,
        statuses: ["finished"],
      }),
    )
  )[0].streamId;
  const aborted = await s.t.mutation((ctx) =>
    ctx.runMutation(agent.streams.abort, { streamId, reason: "Stop" }),
  );
  gates.aborted.open();
  await running;
  expect({ aborted, last: (await s.rows()).at(-1) }).toEqual({
    aborted: false,
    last: ["assistant", "success", "Hello."],
  });
});

test("a fill of a turn's row without the handle is plain: a retry replays none of it", async () => {
  const s = await sent();
  const gates = { began: gate(), filled: gate() };
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    gates.began.open();
    await gates.filled.opened;
    return "crash";
  });
  const running = s.drain();
  await gates.began.opened;
  await s.t.mutation(async (ctx) => {
    const open = (
      await ctx.runQuery(agent.messages.listMessagesByThreadId, {
        threadId: s.ids.threadId,
        order: "asc",
        statuses: ["pending"],
      })
    ).page[0];
    await ctx.runMutation(agent.messages.addMessages, {
      threadId: s.ids.threadId,
      promptMessageId: s.ids.promptMessageId,
      pendingMessageId: open._id,
      messages: [
        { message: { role: "assistant", content: "A" } },
        { message: { role: "assistant", content: "B" } },
      ],
    });
  });
  gates.filled.open();
  await running;
  await s.retry();
  let replayed: unknown;
  jobs.push(async (ctx, ids) => {
    replayed = (await begin(ctx, ids)).resume;
  });
  await s.drain();
  expect((replayed as { replay: unknown[] }).replay).toEqual([]);
});

test("a stopped reply whose job then crashed ends when its aborted stream is cleaned up, reported once to the turn's hook", async () => {
  vi.useFakeTimers();
  try {
    const s = await sent();
    const gates = { began: gate(), stopped: gate() };
    jobs.push(async (ctx, ids) => {
      await ctx.runMutation(agent.generations.begin, {
        threadId: ids.threadId,
        promptMessageId: ids.promptMessageId,
        turn: ids.turn,
        createStream: { format: "UIMessageChunk" },
        onSaveMessages: await createFunctionHandle(hookRef("writer")),
      });
      gates.began.open();
      await gates.stopped.opened;
      return "crash";
    });
    const running = s.t.finishAllScheduledFunctions(vi.runAllTimers);
    await gates.began.opened;
    await s.stop();
    const during = (await s.rows()).at(-1);
    gates.stopped.open();
    await running;
    expect({
      during,
      after: (await s.rows()).at(-1),
      endings: await s.endings(),
    }).toEqual({
      during: ["assistant", "pending", undefined],
      after: ["assistant", "failed", undefined],
      endings: ["sender"],
    });
  } finally {
    vi.useRealTimers();
  }
});

test("a stop by order ends a turn with no stream: its queued job never starts", async () => {
  const s = await sent();
  let ran = false;
  jobs.push(async () => {
    ran = true;
  });
  const stopped = await s.stop();
  await s.drain();
  expect({ stopped, ran, retry: await s.retry() }).toEqual({
    stopped: true,
    ran: false,
    retry: false,
  });
});

test("a stop while a retry's job is queued ends the crashed attempt's reply at once, and its job never starts", async () => {
  const s = await sent();
  let ran = false;
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids, streaming);
    return "crash";
  });
  await s.drain();
  const retried = await s.retry();
  jobs.push(async () => {
    ran = true;
  });
  await s.stop();
  const during = (await s.rows()).at(-1);
  await s.drain();
  expect({
    retried,
    during,
    ran,
    endings: await s.endings(),
  }).toEqual({
    retried: true,
    during: ["assistant", "failed", undefined],
    ran: false,
    endings: ["sender"],
  });
});

test("a step cut off after some of its text streamed is the retry's to run again: its row reopens empty", async () => {
  const s = await sent();
  let cut = "";
  jobs.push(async (ctx, ids) => {
    const saved = await begin(ctx, ids, streaming);
    cut = saved.messages[0]._id;
    await ctx.runMutation(agent.streams.addDelta, {
      streamId: saved.streamId!,
      start: 0,
      end: 1,
      parts: [
        { type: "start-step" },
        { type: "text-start", id: "t" },
        { type: "text-delta", id: "t", delta: "Half an " },
      ],
    });
    await fail(ctx, ids, "retryable");
  });
  await s.drain();
  const afterCut = (await s.rows()).at(-1);
  const retried = await s.retry();
  let reopened: unknown;
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    reopened = messages.map((m) => [m._id === cut, m.status, m.text]);
    await fill(ctx, ids, messages[0]._id, "Placed.");
  });
  await s.drain();
  expect({
    afterCut,
    retried,
    reopened,
    rows: await s.rows(),
  }).toEqual({
    afterCut: ["assistant", "failed", "Half an "],
    retried: true,
    reopened: [[true, "pending", undefined]],
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Placed."],
    ],
  });
});

test("a reply a later attempt reopened before the earlier ending's recovery ran is reported once, by its new writer", async () => {
  vi.useFakeTimers();
  try {
    const s = await sent();
    let first: Ids | undefined;
    let streamId = "";
    jobs.push(async (ctx, ids) => {
      first = ids;
      const saved = await begin(ctx, ids, streaming);
      streamId = saved.streamId!;
      return "crash";
    });
    // Only the job runs: nothing the test queues next starts on its own.
    vi.advanceTimersByTime(1);
    await s.t.finishInProgressScheduledFunctions();
    // The stream goes while its writer is gone: the reply ends, and its
    // recovery is queued.
    await s.t.mutation((ctx) =>
      ctx.runMutation(agent.streams.deleteStreamSync, { streamId }),
    );
    await s.retry();
    jobs.push(async () => {});
    const second = { ...first!, turn: first!.turn.replace(/#1$/, "#2") };
    await s.t.action(async (ctx) => {
      await ctx.runMutation(agent.generations.begin, {
        threadId: second.threadId,
        promptMessageId: second.promptMessageId,
        turn: second.turn,
      });
      await ctx.runMutation(agent.messages.finalizeGeneration, {
        threadId: second.threadId,
        order: 0,
        generationId: second.turn,
        generation: 2,
        result: { status: "failed", error: "socket hang up" },
        failure: "retryable",
        onSaveMessages: await createFunctionHandle(hookRef("writer")),
      });
    });
    await s.t.finishAllScheduledFunctions(vi.runAllTimers);
    expect({
      row: (await s.rows()).at(-1),
      endings: await s.endings(),
    }).toEqual({
      row: ["assistant", "failed", undefined],
      endings: ["writer"],
    });
  } finally {
    vi.useRealTimers();
  }
});

test("an ending's fill that a later attempt's ending superseded writes nothing, and the later ending's fill fills the row, heard once", async () => {
  vi.useFakeTimers();
  try {
    const s = await sent();
    const streamed = async (
      ctx: Pick<ActionCtx, "runMutation">,
      ids: Ids,
      text: string,
    ): Promise<string> => {
      const saved = await begin(ctx, ids, streaming);
      await ctx.runMutation(agent.streams.addDelta, {
        streamId: saved.streamId!,
        start: 0,
        end: 1,
        parts: [
          { type: "start-step" },
          { type: "text-start", id: "t" },
          { type: "text-delta", id: "t", delta: text },
        ],
      });
      return saved.streamId!;
    };
    let first: Ids | undefined;
    let firstStream = "";
    jobs.push(async (ctx, ids) => {
      first = ids;
      firstStream = await streamed(ctx, ids, "First.");
      return "crash";
    });
    vi.advanceTimersByTime(1);
    await s.t.finishInProgressScheduledFunctions();
    // Each ending's fill is queued, and runs only once the test drains.
    await s.t.mutation((ctx) =>
      ctx.runMutation(agent.streams.deleteStreamSync, {
        streamId: firstStream,
      }),
    );
    await s.retry();
    jobs.push(async () => {});
    const second = { ...first!, turn: first!.turn.replace(/#1$/, "#2") };
    await s.t.action(async (ctx) => {
      const streamId = await streamed(ctx, second, "Second.");
      await ctx.runMutation(agent.streams.deleteStreamSync, { streamId });
    });
    await s.t.finishAllScheduledFunctions(vi.runAllTimers);
    expect({
      row: (await s.rows()).at(-1),
      endings: (await s.endings()).length,
    }).toEqual({
      row: ["assistant", "failed", "Second."],
      endings: 1,
    });
  } finally {
    vi.useRealTimers();
  }
});

test("a turn at an answered prompt replaces its answer: the rows the old turn wrote and the rows answering them leave, heard as deletes", async () => {
  const s = await sent();
  const answers = (text: string) => async (ctx: ActionCtx, ids: Ids) => {
    const { messages } = await begin(ctx, ids);
    await fill(ctx, ids, messages[0]._id, text);
  };
  jobs.push(answers("Mars."), answers("More."), answers("Venus."));
  await s.drain();
  const again = (promptMessageId: string, hook: "sender" | "writer") =>
    s.t.mutation(async (ctx) =>
      ctx.runMutation(agent.messages.addMessages, {
        threadId: s.ids.threadId,
        promptMessageId,
        messages: [],
        generate: await createFunctionHandle(runRef),
        onSaveMessages: await createFunctionHandle(hookRef(hook)),
      }),
    );
  const [, mars] = (
    await s.t.query((ctx) =>
      ctx.runQuery(agent.messages.listMessagesByThreadId, {
        threadId: s.ids.threadId,
        order: "asc",
      }),
    )
  ).page.map((m) => m._id);
  await again(mars, "writer");
  await s.drain();
  const before = await s.rows();
  await again(s.ids.promptMessageId, "writer");
  await s.drain();
  const deletes = (await s.t.run((ctx) => ctx.db.query("heard").collect()))
    .map((h) => h.statuses)
    .filter((statuses) => statuses.includes("deleted"));
  expect({ before, after: await s.rows(), deletes }).toEqual({
    before: [
      ["user", "success", "Go."],
      ["assistant", "success", "Mars."],
      ["assistant", "success", "More."],
    ],
    after: [
      ["user", "success", "Go."],
      ["assistant", "success", "Venus."],
    ],
    deletes: [["deleted", "deleted"]],
  });
});

test("a turn's job runs as its send's userId, else the thread's, on every attempt", async () => {
  jobs.length = 0;
  const t = createTest();
  const users: (string | undefined)[] = [];
  const answers = async (ctx: ActionCtx, ids: Ids) => {
    users.push(ids.userId);
    const { messages } = await begin(ctx, ids);
    await fill(ctx, ids, messages[0]._id, "Hi.");
  };
  jobs.push(
    async (_ctx, ids) => {
      users.push(ids.userId);
      return "crash";
    },
    answers,
    answers,
  );
  const threadId = await t.mutation(
    async (ctx) =>
      (await ctx.runMutation(agent.threads.createThread, { userId: "alice" }))
        ._id,
  );
  const send = async (userId?: string) => {
    await t.mutation(async (ctx) =>
      ctx.runMutation(
        agent.messages.addMessages,
        omitUndefined({
          threadId,
          userId,
          messages: [{ message: { role: "user", content: "Go." } }],
          generate: await createFunctionHandle(runRef),
        }),
      ),
    );
    await t.finishAllScheduledFunctions(() => {});
  };
  await send("bob");
  await t.mutation((ctx) =>
    ctx.runMutation(agent.messages.retryGeneration, { threadId }),
  );
  await t.finishAllScheduledFunctions(() => {});
  await send();
  expect(users).toEqual(["bob", "bob", "alice"]);
});

const againAt = (
  s: Awaited<ReturnType<typeof sent>>,
  promptMessageId: string,
) =>
  s.t.mutation(async (ctx) =>
    ctx.runMutation(agent.messages.addMessages, {
      threadId: s.ids.threadId,
      promptMessageId,
      messages: [],
      generate: await createFunctionHandle(runRef),
      onSaveMessages: await createFunctionHandle(hookRef("writer")),
    }),
  );
const answerVenus = async (ctx: ActionCtx, ids: Ids) => {
  const { messages } = await begin(ctx, ids);
  await fill(ctx, ids, messages[0]._id, "Venus.");
};

test("every row a turn's step saved without promptMessageId leaves with its answer when the prompt is answered again", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    await ctx.runMutation(agent.generations.saveStep, {
      threadId: ids.threadId,
      pendingMessageId: messages[0]._id,
      generationId: ids.turn,
      turn: ids.turn,
      ...at(ids),
      messages: [
        { message: { role: "assistant", content: "Thinking." } },
        { message: { role: "assistant", content: "Mars." } },
      ],
    });
  });
  jobs.push(answerVenus);
  await s.drain();
  expect(await s.rows()).toEqual([
    ["user", "success", "Go."],
    ["assistant", "success", "Thinking."],
    ["assistant", "success", "Mars."],
  ]);
  await againAt(s, s.ids.promptMessageId);
  await s.drain();
  expect(await s.rows()).toEqual([
    ["user", "success", "Go."],
    ["assistant", "success", "Venus."],
  ]);
});

test("a stopped reply recovered from its stream after its job crashed leaves with its answer when the prompt is answered again", async () => {
  vi.useFakeTimers();
  try {
    const s = await sent();
    const gates = { began: gate(), stopped: gate() };
    jobs.push(async (ctx, ids) => {
      const saved = await ctx.runMutation(agent.generations.begin, {
        threadId: ids.threadId,
        promptMessageId: ids.promptMessageId,
        turn: ids.turn,
        createStream: { format: "UIMessageChunk" },
      });
      await ctx.runMutation(agent.streams.addDelta, {
        streamId: saved.streamId!,
        start: 0,
        end: 1,
        parts: [
          { type: "start" },
          { type: "start-step" },
          { type: "text-start", id: "t" },
          { type: "text-delta", id: "t", delta: "Partial." },
        ],
      });
      gates.began.open();
      await gates.stopped.opened;
      return "crash";
    });
    const running = s.t.finishAllScheduledFunctions(vi.runAllTimers);
    await gates.began.opened;
    await s.stop();
    gates.stopped.open();
    await running;
    expect(await s.rows()).toEqual([
      ["user", "success", "Go."],
      ["assistant", "failed", "Partial."],
    ]);
    jobs.push(answerVenus);
    await againAt(s, s.ids.promptMessageId);
    await s.t.finishAllScheduledFunctions(vi.runAllTimers);
    expect(await s.rows()).toEqual([
      ["user", "success", "Go."],
      ["assistant", "success", "Venus."],
    ]);
  } finally {
    vi.useRealTimers();
  }
});

test("a stopped turn's tail its writer saves late leaves with its answer when the prompt is answered again", async () => {
  const s = await sent();
  const gates = { began: gate(), stopped: gate() };
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids, streaming);
    gates.began.open();
    await gates.stopped.opened;
    await fill(ctx, ids, messages[0]._id, "Late tail.");
  });
  const running = s.drain();
  await gates.began.opened;
  await s.stop();
  gates.stopped.open();
  await running;
  jobs.push(answerVenus);
  await againAt(s, s.ids.promptMessageId);
  await s.drain();
  expect(await s.rows()).toEqual([
    ["user", "success", "Go."],
    ["assistant", "success", "Venus."],
  ]);
});

test("a turn's step saves at the turn's prompt: another prompt is refused, and a save with none leaves with its answer", async () => {
  const s = await sent();
  let other = "";
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    const { messages } = await ctx.runMutation(agent.messages.addMessages, {
      threadId: ids.threadId,
      messages: [{ message: { role: "user", content: "Other." } }],
    });
    const step = (promptMessageId?: string) =>
      ctx.runMutation(agent.generations.saveStep, {
        threadId: ids.threadId,
        ...(promptMessageId ? { promptMessageId } : {}),
        generationId: ids.turn,
        turn: ids.turn,
        ...at(ids),
        messages: [{ message: { role: "assistant", content: "Mars." } }],
      });
    other = await step(messages[0]._id).then(
      () => "saved",
      (e: Error) => e.message,
    );
    await step();
  });
  jobs.push(answerVenus);
  await s.drain();
  await againAt(s, s.ids.promptMessageId);
  await s.drain();
  expect({ other, rows: await s.rows() }).toEqual({
    other: expect.stringContaining("answers the turn's prompt"),
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Venus."],
      ["user", "success", "Other."],
    ],
  });
});

test("a job that recorded an error after its turn's answer and returned is retried, and the retry replays the answer", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await answerVenus(ctx, ids);
    throw new Error("Email failed.");
  });
  await s.drain();
  const retried = await s.retry();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
  });
  await s.drain();
  expect({ retried, rows: await s.rows() }).toEqual({
    retried: true,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Venus."],
    ],
  });
});

test("a stop after an answered turn's job returned its error stops nothing: a retry still runs it", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await answerVenus(ctx, ids);
    await ctx.runMutation(agent.generations.returned, {
      threadId: ids.threadId,
      turn: ids.turn,
      error: "Email failed.",
    });
    return "crash";
  });
  await s.drain();
  const stopped = await s.stop();
  const retried = await s.retry();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
  });
  await s.drain();
  expect({ stopped, retried }).toEqual({ stopped: false, retried: true });
});

test("a turn at a pending row keeps it as its prompt once the row's own writer fills it: answered again, the old answer leaves", async () => {
  const s = await sent();
  jobs.push(answerVenus);
  await s.drain();
  const { messages } = await s.t.mutation((ctx) =>
    ctx.runMutation(agent.messages.addMessages, {
      threadId: s.ids.threadId,
      promptMessageId: s.ids.promptMessageId,
      messages: [pending],
    }),
  );
  const prompt = messages[0]._id;
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids);
    await fill(ctx, ids, messages[0]._id, "Mars.");
  });
  await againAt(s, prompt);
  await s.drain();
  await s.t.mutation((ctx) =>
    ctx.runMutation(agent.messages.addMessages, {
      threadId: s.ids.threadId,
      pendingMessageId: prompt,
      messages: [{ message: { role: "assistant", content: "Plain." } }],
    }),
  );
  jobs.push(answerVenus);
  await againAt(s, prompt);
  await s.drain();
  expect(await s.rows()).toEqual([
    ["user", "success", "Go."],
    ["assistant", "success", "Venus."],
    ["assistant", "success", "Plain."],
    ["assistant", "success", "Venus."],
  ]);
});

test("a thread deletion between batches refuses a live turn's recorded key instead of running its mutation again, and its job's ending is answered", async () => {
  const s = await sent();
  const gates = { placed: gate(), deleted: gate() };
  let again: string | undefined;
  let failed: string | undefined;
  let returned: string | undefined;
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await place(ctx, ids, "p1");
    await place(ctx, ids, "p2");
    gates.placed.open();
    await gates.deleted.opened;
    again = await refused((async () => place(ctx, ids, "p1"))());
    failed = await refused(fail(ctx, ids, "final"));
    returned = await refused(
      ctx.runMutation(agent.generations.returned, {
        threadId: ids.threadId,
        turn: ids.turn,
      }),
    );
    return "forget";
  });
  const running = s.t.finishAllScheduledFunctions(() => {});
  await gates.placed.opened;
  // One batch of a deletion with limit 1: one record goes, the turn stays.
  await s.t.mutation((ctx) =>
    ctx.runMutation(agent.threads.deleteAllForThreadIdAsync, {
      threadId: s.ids.threadId,
      limit: 1,
    }),
  );
  gates.deleted.open();
  await running;
  expect({
    again,
    failed,
    returned,
    orders: (await s.orders()).length,
  }).toEqual({
    again: REFUSED,
    failed: "ran",
    returned: "ran",
    orders: 2,
  });
});

const requestStep = (ctx: ActionCtx, ids: Ids, pendingMessageId: string) =>
  ctx.runMutation(agent.generations.saveStep, {
    threadId: ids.threadId,
    promptMessageId: ids.promptMessageId,
    pendingMessageId,
    generationId: ids.turn,
    turn: ids.turn,
    ...at(ids),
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
const asksApproval = async (ctx: ActionCtx, ids: Ids) => {
  const { messages } = await begin(ctx, ids);
  await requestStep(ctx, ids, messages[0]._id);
};
const approve = (s: Awaited<ReturnType<typeof sent>>, generate?: boolean) =>
  s.t.mutation(async (ctx) =>
    ctx.runMutation(agent.messages.respondToToolCallApprovals, {
      threadId: s.ids.threadId,
      decisions: [{ approvalId: "a0", approved: true }],
      ...(generate ? { generate: await createFunctionHandle(runRef) } : {}),
    }),
  );
const stopAt = (ctx: ActionCtx, ids: Ids) =>
  ctx.runMutation(agent.streams.abortByOrder, {
    threadId: ids.threadId,
    order: 0,
    reason: "Stopped by user",
  });

test("a call with a turn's handle but no generation is refused while the turn has none open", async () => {
  const s = await sent();
  const seen: Record<string, unknown> = {};
  jobs.push(async (ctx, ids) => {
    seen.answer = await refused(
      ctx.runMutation(agent.messages.answerApprovals, {
        threadId: ids.threadId,
        generationId: ids.turn,
        turn: ids.turn,
        results: [],
      }),
    );
  });
  await s.drain();
  expect(seen).toEqual({ answer: REFUSED });
});

test("a call without its turn's handle can neither claim nor answer an approved call of a turn that hasn't ended", async () => {
  const s = await sent();
  const seen: Record<string, unknown> = {};
  jobs.push(asksApproval, async (ctx, ids) => {
    await begin(ctx, ids);
    const claim = (generationId: string, fence = {}) =>
      ctx
        .runMutation(agent.messages.claimApproval, {
          tool: "mutation",
          threadId: ids.threadId,
          approvalId: "a0",
          toolCallId: "c0",
          messageId: ids.promptMessageId,
          generationId,
          ...fence,
        })
        .then(
          ({ kind }) => kind,
          (e: Error) => e.message,
        );
    seen.unclaimed = await claim("plain");
    seen.own = await claim(ids.turn, {
      turn: ids.turn,
      generation: at(ids).generation,
    });
    seen.claimed = await claim("plain");
    seen.answer = await refused(
      ctx.runMutation(agent.messages.answerApprovals, {
        threadId: ids.threadId,
        generationId: "plain",
        results: [
          {
            approvalId: "a0",
            messageId: ids.promptMessageId,
            part: {
              type: "tool-result",
              toolCallId: "c0",
              toolName: "place",
              output: { type: "text", value: "placed unfenced" },
            },
          },
        ],
      }),
    );
  });
  await s.drain();
  await approve(s, true);
  await s.drain();
  expect(seen).toEqual({
    unclaimed: REFUSED,
    own: "run",
    claimed: REFUSED,
    answer: REFUSED,
  });
});

test("a turn's generation can neither claim nor answer an approved call of another turn that hasn't ended", async () => {
  const s = await sent();
  let live!: Ids;
  jobs.push(
    async (ctx, ids) => {
      await begin(ctx, ids);
      live = ids;
      return "forget";
    },
    async (ctx, ids) => {
      const { messages } = await begin(ctx, ids);
      await ctx.runMutation(agent.generations.saveStep, {
        threadId: ids.threadId,
        promptMessageId: ids.promptMessageId,
        pendingMessageId: messages[0]._id,
        generationId: ids.turn,
        turn: ids.turn,
        ...at(ids),
        messages: [
          {
            message: {
              role: "assistant",
              content: ["c0", "c1"].flatMap((toolCallId, i) => [
                {
                  type: "tool-call" as const,
                  toolCallId,
                  toolName: "place",
                  input: {},
                },
                {
                  type: "tool-approval-request" as const,
                  approvalId: `a${i}`,
                  toolCallId,
                },
              ]),
            },
          },
        ],
      });
    },
  );
  await s.drain();
  // A later send leaves the first turn live, as it is at another order.
  await s.t.mutation(async (ctx) =>
    ctx.runMutation(agent.messages.addMessages, {
      threadId: s.ids.threadId,
      messages: [{ message: { role: "user", content: "Also." } }],
      generate: await createFunctionHandle(runRef),
    }),
  );
  await s.drain();
  // a1 stays undecided, so the later turn waits.
  const { messageId } = await approve(s);
  const fence = {
    threadId: s.ids.threadId,
    generationId: live.turn,
    turn: live.turn,
    generation: at(live).generation,
  };
  const claim = await refused(
    s.t.mutation((ctx) =>
      ctx.runMutation(agent.messages.claimApproval, {
        tool: "mutation",
        ...fence,
        approvalId: "a0",
        toolCallId: "c0",
        messageId,
      }),
    ),
  );
  const answer = await refused(
    s.t.mutation((ctx) =>
      ctx.runMutation(agent.messages.answerApprovals, {
        ...fence,
        results: [
          {
            approvalId: "a0",
            messageId,
            part: {
              type: "tool-result",
              toolCallId: "c0",
              toolName: "place",
              output: { type: "text", value: "placed by another turn" },
            },
          },
        ],
      }),
    ),
  );
  expect({ claim, answer }).toEqual({ claim: REFUSED, answer: REFUSED });
});

test("a stopped continuation's job neither claims its approved call nor writes its result", async () => {
  const s = await sent();
  const seen: Record<string, unknown> = {};
  jobs.push(asksApproval, async (ctx, ids) => {
    await begin(ctx, ids);
    await stopAt(ctx, ids);
    const fence = { turn: ids.turn, generation: at(ids).generation };
    seen.claim = await ctx
      .runMutation(agent.messages.claimApproval, {
        tool: "execute",
        threadId: ids.threadId,
        approvalId: "a0",
        toolCallId: "c0",
        messageId: ids.promptMessageId,
        generationId: ids.turn,
        ...fence,
      })
      .then(
        ({ kind }) => kind,
        (e: Error) => e.message,
      );
    seen.answer = await refused(
      ctx.runMutation(agent.messages.answerApprovals, {
        threadId: ids.threadId,
        generationId: ids.turn,
        ...fence,
        results: [
          {
            approvalId: "a0",
            messageId: ids.promptMessageId,
            part: {
              type: "tool-result",
              toolCallId: "c0",
              toolName: "place",
              output: { type: "text", value: "placed after the stop" },
            },
          },
        ],
      }),
    );
  });
  await s.drain();
  await approve(s, true);
  await s.drain();
  const all = await s.t.query((ctx) =>
    ctx.runQuery(agent.messages.listMessagesByThreadId, {
      threadId: s.ids.threadId,
      order: "asc",
    }),
  );
  expect({
    seen,
    afterStop: JSON.stringify(all.page).includes("placed after the stop"),
  }).toEqual({
    seen: { claim: REFUSED, answer: REFUSED },
    afterStop: false,
  });
});

test("a stopped continuation's job can't take over the approved mutation call a plain generation claimed after the stop, which runs it once", async () => {
  const s = await sent();
  const seen: Record<string, unknown> = {};
  jobs.push(asksApproval, async (ctx, ids) => {
    await begin(ctx, ids);
    await stopAt(ctx, ids);
    const claim = (generationId: string, fence = {}) =>
      ctx
        .runMutation(agent.messages.claimApproval, {
          tool: "mutation",
          threadId: ids.threadId,
          approvalId: "a0",
          toolCallId: "c0",
          messageId: ids.promptMessageId,
          generationId,
          ...fence,
        })
        .then(
          ({ kind }) => kind,
          (e: Error) => e.message,
        );
    const run = async (extra: object) =>
      refused(
        ctx.runMutation(agent.generations.runMutation, {
          threadId: ids.threadId,
          approvalId: "a0",
          toolCallId: "c0",
          mutation: await createFunctionHandle(placeRef),
          args: { item: "book" },
          ...extra,
        }),
      );
    seen.plainClaim = await claim("plain");
    seen.staleClaim = await claim(ids.turn, {
      turn: ids.turn,
      generation: at(ids).generation,
    });
    seen.stale = await run({
      generationId: ids.turn,
      turn: ids.turn,
      ...at(ids),
    });
    seen.plain = await run({ generationId: "plain" });
  });
  await s.drain();
  await approve(s, true);
  await s.drain();
  expect({ seen, orders: (await s.orders()).length }).toEqual({
    seen: {
      plainClaim: "run",
      staleClaim: REFUSED,
      stale: REFUSED,
      plain: "ran",
    },
    orders: 1,
  });
});

test("only an approved call's claimant writes its first result: a taken-over claimant's error is dropped, and the next claimant reads the recorded run", async () => {
  const s = await sent();
  jobs.push(asksApproval);
  await s.drain();
  const { messageId } = await approve(s);
  const { threadId } = s.ids;
  const claim = async (generationId: string) =>
    (
      await s.t.mutation((ctx) =>
        ctx.runMutation(agent.messages.claimApproval, {
          tool: "mutation",
          threadId,
          approvalId: "a0",
          toolCallId: "c0",
          messageId,
          generationId,
        }),
      )
    ).kind;
  const run = (generationId: string) =>
    s.t
      .mutation(async (ctx) =>
        ctx.runMutation(agent.generations.runMutation, {
          threadId,
          approvalId: "a0",
          generationId,
          toolCallId: "c0",
          mutation: await createFunctionHandle(placeRef),
          args: { item: "book" },
        }),
      )
      .catch((e: Error) => (e.message.includes(REFUSED) ? REFUSED : e));
  const answer = (
    generationId: string,
    output: { type: "text" | "error-text"; value: string },
  ) =>
    s.t.mutation((ctx) =>
      ctx.runMutation(agent.messages.answerApprovals, {
        threadId,
        generationId,
        results: [
          {
            approvalId: "a0",
            messageId,
            tool: "mutation",
            part: {
              type: "tool-result",
              toolCallId: "c0",
              toolName: "place",
              output,
            },
          },
        ],
      }),
    );
  const stored = async () => {
    const [doc] = await s.t.query((ctx) =>
      ctx.runQuery(agent.messages.getMessagesByIds, {
        messageIds: [messageId],
      }),
    );
    return (doc!.message!.content as { type: string; output?: unknown }[])
      .filter((p) => p.type === "tool-result")
      .map((p) => p.output);
  };
  const seen: Record<string, unknown> = {
    first: await claim("first"),
    second: await claim("second"),
    firstRun: await run("first"),
  };
  await answer("first", { type: "error-text", value: REFUSED });
  seen.afterFirst = await stored();
  // The second claimant committed its run, then died before its answer.
  seen.secondRun = await run("second");
  seen.third = await claim("third");
  seen.thirdRun = await run("third");
  await answer("third", { type: "text", value: "placed book" });
  expect({
    seen,
    stored: await stored(),
    orders: (await s.orders()).length,
  }).toEqual({
    seen: {
      first: "run",
      second: "run",
      firstRun: REFUSED,
      afterFirst: [],
      secondRun: "placed book",
      third: "run",
      thirdRun: "placed book",
    },
    stored: [{ type: "text", value: "placed book" }],
    orders: 1,
  });
});

test("a thread deletion's steps never let a plain continuation run again an approved mutation call whose result its decision never saved", async () => {
  const s = await sent();
  const { threadId } = s.ids;
  jobs.push(asksApproval, async (ctx, ids) => {
    await begin(ctx, ids);
    const fence = { turn: ids.turn, generation: at(ids).generation };
    await ctx.runMutation(agent.messages.claimApproval, {
      tool: "mutation",
      threadId,
      approvalId: "a0",
      toolCallId: "c0",
      messageId: ids.promptMessageId,
      generationId: ids.turn,
      ...fence,
    });
    await ctx.runMutation(agent.generations.runMutation, {
      threadId,
      approvalId: "a0",
      generationId: ids.turn,
      ...fence,
      toolCallId: "c0",
      mutation: await createFunctionHandle(placeRef),
      args: { item: "book" },
    });
    return "crash";
  });
  await s.drain();
  const { messageId } = await approve(s, true);
  await s.drain();
  // A plain continuation at the decision, as an app might start between the
  // deletion's steps.
  const plain = async (generationId: string) => {
    const claim = await s.t.mutation((ctx) =>
      ctx.runMutation(agent.messages.claimApproval, {
        tool: "mutation",
        threadId,
        approvalId: "a0",
        toolCallId: "c0",
        messageId,
        generationId,
      }),
    );
    if (claim.kind !== "run") return;
    await s.t.mutation(async (ctx) =>
      ctx.runMutation(agent.generations.runMutation, {
        threadId,
        approvalId: "a0",
        generationId,
        toolCallId: "c0",
        mutation: await createFunctionHandle(placeRef),
        args: { item: "book" },
      }),
    );
  };
  let done = false;
  for (let i = 0; !done && i < 50; i++) {
    done = (
      await s.t.mutation((ctx) =>
        ctx.runMutation(agent.threads.deleteAllForThreadIdAsync, {
          threadId,
          limit: 1,
        }),
      )
    ).isDone;
    await plain(`plain${i}`).catch(() => {});
  }
  expect({ done, orders: (await s.orders()).length }).toEqual({
    done: true,
    orders: 1,
  });
});

/** A turn at a new thread's prompt, written as the given state. */
async function turnIn(state: { openStep?: number }) {
  const t = convexTest(schema, modules);
  const thread = await t.mutation(api.threads.createThread, {});
  const threadId = thread._id as Id<"threads">;
  const { messages } = await t.mutation(api.messages.addMessages, {
    threadId,
    messages: [{ message: { role: "user", content: "Go." } }],
  });
  const turnId = await t.run((ctx) =>
    ctx.db.insert("turns", {
      threadId,
      order: 0,
      promptMessageId: messages[0]._id as Id<"messages">,
      action: "generate",
      retries: 0,
      status: "live",
      attempt: 1,
      job: { generation: 1 },
      generations: 1,
      nextStep: 1,
      openStep: 0,
      firstStep: 0,
      ...state,
    }),
  );
  const openStep = async () =>
    (await t.run((ctx) => ctx.db.get("turns", turnId)))!.openStep;
  return { t, threadId, turnId, turn: `${turnId}#1`, openStep };
}

test("the turns schema takes an ended turn only with its outcome, and one 0.7.12-beta.0 ended with its request and continuation left on it", async () => {
  const write = (
    { t, turnId }: Awaited<ReturnType<typeof turnIn>>,
    fields: object,
  ) =>
    t
      .run((ctx) => ctx.db.patch("turns", turnId, fields as never))
      .then(
        () => "written",
        () => "rejected",
      );
  const ended = await turnIn({});
  const { t } = ended;
  const end = (fields: object) => write(ended, fields);
  const requestMessageId = (await t.run((ctx) =>
    ctx.db.query("messages").first(),
  ))!._id;
  const outcome = { kind: "answered", reason: "Answered" };
  expect({
    noOutcome: await end({ status: "ended" }),
    outcome: await end({ status: "ended", outcome }),
    beta: await end({
      status: "ended",
      outcome,
      requestMessageId,
      continuation: { action: "generate" },
    }),
    waitingWithoutRequest: await write(await turnIn({}), {
      status: "waiting",
    }),
  }).toEqual({
    noOutcome: "rejected",
    outcome: "written",
    beta: "written",
    waitingWithoutRequest: "rejected",
  });
});

test("a turn's step saved with a pending message for the next opens that step", async () => {
  const { t, threadId, turn, openStep } = await turnIn({});
  const saved = await t.mutation(api.generations.saveStep, {
    threadId,
    turn,
    generation: 1,
    step: 0,
    messages: [
      { message: { role: "assistant", content: "Looking." } },
      { message: { role: "assistant", content: [] }, status: "pending" },
    ],
  });
  expect({ resume: saved.resume, open: await openStep() }).toEqual({
    resume: { step: 1 },
    open: 1,
  });
});

test("a turn's step that adds only a pending row opens the next step with it", async () => {
  const { t, threadId, turn, openStep } = await turnIn({});
  const { messages } = await t.mutation(api.generations.saveStep, {
    threadId,
    turn,
    generation: 1,
    step: 0,
    messages: [
      { message: { role: "assistant", content: [] }, status: "pending" },
    ],
  });
  const row = await t.run((ctx) =>
    ctx.db.get("messages", messages[0]._id as Id<"messages">),
  );
  expect({ step: row!.step, open: await openStep() }).toEqual({
    step: 1,
    open: 1,
  });
});

test("a save by the turn's generation that names no step is refused, even with no step open", async () => {
  const { t, threadId, turn } = await turnIn(
    omitUndefined({ openStep: undefined }),
  );
  const saved = await refused(
    t.mutation(api.generations.saveStep, {
      threadId,
      turn,
      generation: 1,
      messages: [{ message: { role: "assistant", content: "Late." } }],
    }),
  );
  expect(saved).toBe(REFUSED);
});

test("a job whose generation failed retryably and whose next generation is still open when it returns leaves its turn failed: a retry runs it again", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await fail(ctx, ids, "retryable");
    await begin(ctx, ids);
  });
  await s.drain();
  expect(await s.retry()).toBe(true);
  await s.drain();
});

test("a final failure stays its attempt's answer through a later generation of it: once its job crashed, a retry runs nothing", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await fail(ctx, ids, "final");
    await begin(ctx, ids);
    return "crash";
  });
  await s.drain();
  expect(await s.retry()).toBe(false);
});

test("a turn a call with no hook ended keeps the turn's hook: its writer's late save reports to it", async () => {
  const s = await sent();
  const gates = { began: gate(), deleted: gate() };
  let late: string | undefined;
  jobs.push(async (ctx, ids) => {
    const { messages } = await begin(ctx, ids, streaming);
    gates.began.open();
    await gates.deleted.opened;
    late = await refused(fill(ctx, ids, messages[0]._id, "Late tail."));
    return "forget";
  });
  const running = s.drain();
  await gates.began.opened;
  // One batch of a deletion with no hook: the turn ends, its reply stays.
  await s.t.mutation((ctx) =>
    ctx.runMutation(agent.threads.deleteAllForThreadIdAsync, {
      threadId: s.ids.threadId,
      limit: 1,
    }),
  );
  gates.deleted.open();
  await running;
  expect({ late, endings: await s.endings() }).toEqual({
    late: "ran",
    endings: ["sender"],
  });
});

test("a thread whose records own many files deletes within a transaction's limits", async () => {
  const t = convexTest({ schema, modules, transactionLimits: true });
  const thread = await t.mutation(api.threads.createThread, {});
  const threadId = thread._id as Id<"threads">;
  await t.run(async (ctx) => {
    const { messages } = await ctx.runMutation(api.messages.addMessages, {
      threadId,
      messages: [{ message: { role: "user", content: "Go." } }],
    });
    const turnId = await ctx.db.insert("turns", {
      threadId,
      order: 0,
      promptMessageId: messages[0]._id as Id<"messages">,
      action: "generate",
      retries: 0,
      status: "ended",
      outcome: { kind: "answered", reason: "Answered" },
      attempt: 1,
      job: { generation: 1 },
      generations: 1,
      nextStep: 1,
      firstStep: 0,
    });
    const fileIds = [];
    for (let i = 0; i < 200; i++) {
      fileIds.push(
        await ctx.db.insert("files", {
          storageId: `storage${i}`,
          hash: `hash${i}`,
          refcount: 100,
          lastTouchedAt: 0,
        }),
      );
    }
    for (let i = 0; i < 100; i++) {
      await ctx.db.insert("records", {
        key: `${turnId}:0:call${i}`,
        turnId,
        step: 0,
        output: null,
        contentParts: 0,
        fileIds,
      });
    }
  });
  vi.useFakeTimers();
  await t.mutation(api.threads.deleteAllForThreadIdAsync, { threadId });
  await t.finishAllScheduledFunctions(vi.runAllTimers);
  vi.useRealTimers();
  const left = await t.run(async (ctx) => ({
    thread: !!(await ctx.db.get("threads", threadId)),
    records: (await ctx.db.query("records").collect()).length,
    owned: (await ctx.db.query("files").collect()).filter((f) => f.refcount)
      .length,
  }));
  expect(left).toEqual({ thread: false, records: 0, owned: 0 });
});
