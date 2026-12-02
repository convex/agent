/// <reference types="vite/client" />

import { defineTestApp } from "convex-test";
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
import { REFUSED } from "./generations.js";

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
const hookRef = (hook: "sender" | "writer") =>
  makeFunctionReference<"mutation">(`hooks:${hook}`);
const heard = (hook: string) =>
  app.internalMutation({
    args: { threadId: v.string(), messages: v.array(v.any()) },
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
        await ctx.runMutation(agent.generations.returned, {
          threadId: ids.threadId,
          turn: ids.turn,
          error,
        });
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
  },
  hooks: { sender: heard("sender"), writer: heard("writer") },
});

const pending = {
  message: { role: "assistant" as const, content: [] },
  status: "pending" as const,
};
const begin = (ctx: ActionCtx, ids: Ids, threadId = ids.threadId) =>
  ctx.runMutation(agent.messages.addMessages, {
    threadId,
    promptMessageId: ids.promptMessageId,
    turn: ids.turn,
    messages: [pending],
  });
const fill = (
  ctx: ActionCtx,
  ids: Ids,
  pendingMessageId: string,
  text: string,
) =>
  ctx.runMutation(agent.messages.addMessages, {
    threadId: ids.threadId,
    promptMessageId: ids.promptMessageId,
    pendingMessageId,
    generationId: ids.turn,
    messages: [{ message: { role: "assistant", content: text } }],
  });
const fail = (ctx: ActionCtx, ids: Ids, failure: "retryable" | "final") =>
  ctx.runMutation(agent.messages.finalizeGeneration, {
    threadId: ids.threadId,
    order: 0,
    generationId: ids.turn,
    result: { status: "failed", error: "socket hang up" },
    failure,
  });
const byHand = (ctx: ActionCtx, ids: Ids, text: string, turn?: string) =>
  ctx.runMutation(agent.messages.addMessages, {
    threadId: ids.threadId,
    promptMessageId: ids.promptMessageId,
    ...(turn ? { turn } : {}),
    messages: [{ message: { role: "assistant", content: text } }],
  });
const place = async (ctx: ActionCtx | MutationCtx, ids: Ids, key: string) =>
  ctx.runMutation(agent.generations.runMutation, {
    threadId: ids.threadId,
    key,
    handle: await createFunctionHandle(placeRef),
    args: { item: "book" },
    turn: ids.turn,
    toolCallId: "p1",
    toolName: "place",
    input: { item: "book" },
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
    drain: () => t.finishAllScheduledFunctions(() => {}).catch(() => {}),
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

test("a save with generate and no prompt, or with a turn's pending row, is refused with its reason", async () => {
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
  const intoRow = await save({
    pendingMessageId: open,
    messages: [{ message: { role: "assistant", content: "Hi." } }],
  });
  expect({ noPrompt, intoRow, last: (await s.rows()).at(-1) }).toEqual({
    noPrompt: expect.stringContaining("pass one"),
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
    seen.otherThread = await refused(begin(ctx, ids, other._id));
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

test("a retryable failure leaves the turn to a retry; a final one is the turn's answer", async () => {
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

test("a final failure is the turn's answer even when its job then crashes", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await fail(ctx, ids, "final");
    return "crash";
  });
  await s.drain();
  const retry = await s.retry();
  await s.drain();
  expect({ retry, last: (await s.rows()).at(-1) }).toEqual({
    retry: false,
    last: ["assistant", "failed", undefined],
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

test("only a save with the handle answers the turn, and only when it follows the failure", async () => {
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    await begin(ctx, ids);
    await byHand(ctx, ids, "Looking.", ids.turn);
    await fail(ctx, ids, "retryable");
    await byHand(ctx, ids, "Unavailable.");
  });
  await s.drain();
  const notAnswered = await s.retry();
  let replayed: unknown;
  jobs.push(async (ctx, ids) => {
    replayed = (await begin(ctx, ids)).resume;
    await fail(ctx, ids, "retryable");
    await byHand(ctx, ids, "Sorry.", ids.turn);
  });
  await s.drain();
  expect({
    retried: notAnswered,
    replay: (replayed as { replay: unknown[] }).replay,
    after: await s.retry(),
  }).toEqual({ retried: true, replay: [], after: false });
});

test("a turn that ran more mutation tool calls than one transaction can read still ends answered", async () => {
  const s = await sent({ transactionLimits: true });
  jobs.push(async (ctx, ids) => {
    const { messages, resume } = await begin(ctx, ids);
    for (let i = 0; i < 20; i++) {
      await ctx.runMutation(agent.generations.runMutation, {
        threadId: ids.threadId,
        key: `${resume.stepKey}:p${i}:0`,
        handle: await createFunctionHandle(placeRef),
        args: { item: "book" },
        turn: ids.turn,
        toolCallId: `p${i}`,
        toolName: "place",
        input: { item: "book" },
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

test("runMutation runs a key's mutation once, and refuses an earlier attempt's handle or another thread", async () => {
  const outputs: unknown[] = [];
  let stale: Ids | undefined;
  let key = "";
  const s = await sent();
  jobs.push(async (ctx, ids) => {
    stale = ids;
    key = `${(await begin(ctx, ids)).resume.stepKey}:p1:0`;
    outputs.push(await place(ctx, ids, key), await place(ctx, ids, key));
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
    stale: await refused(s.t.mutation((ctx) => place(ctx, stale!, key))),
    otherThread: await refused(
      s.t.mutation((ctx) =>
        place(ctx, { ...current, threadId: other._id }, key),
      ),
    ),
    current: await refused(s.t.mutation((ctx) => place(ctx, current, key))),
  };
  gates.done.open();
  await running;
  expect({ outputs, results, orders: (await s.orders()).length }).toEqual({
    outputs: ["placed book", "placed book"],
    results: { stale: REFUSED, otherThread: REFUSED, current: "ran" },
    orders: 1,
  });
});

test("a stop ends the turn: its writer's save keeps its text, and a stop of its stream keeps the final delta", async () => {
  const s = await sent();
  const gates = { began: gate(), stopped: gate() };
  jobs.push(async (ctx, ids) => {
    const { messages } = await ctx.runMutation(agent.messages.addMessages, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      turn: ids.turn,
      messages: [pending],
      createStream: { format: "UIMessageChunk" },
    });
    gates.began.open();
    await gates.stopped.opened;
    await fill(ctx, ids, messages[0]._id, "Half");
  });
  const running = s.drain();
  await gates.began.opened;
  const stopped = await s.t.mutation((ctx) =>
    ctx.runMutation(agent.streams.abortByOrder, {
      threadId: s.ids.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
  gates.stopped.open();
  await running;
  const reply = (await s.rows()).at(-1);

  const s2 = await sent();
  const g2 = { began: gate(), stopped: gate() };
  let streamId = "";
  jobs.push(async (ctx, ids) => {
    const saved = await ctx.runMutation(agent.messages.addMessages, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      turn: ids.turn,
      messages: [pending],
      createStream: { format: "UIMessageChunk" },
    });
    streamId = saved.streamId!;
    g2.began.open();
    await g2.stopped.opened;
  });
  const running2 = s2.drain();
  await g2.began.opened;
  const kept = await s2.t.mutation((ctx) =>
    ctx.runMutation(agent.streams.abort, {
      streamId,
      reason: "Stopped by user",
      finalDelta: { streamId, start: 0, end: 1, parts: [{ type: "start" }] },
    }),
  );
  const deltas = await s2.t.query((ctx) =>
    ctx.runQuery(agent.streams.listDeltas, {
      threadId: s2.ids.threadId,
      cursors: [{ streamId, cursor: 0 }],
    }),
  );
  g2.stopped.open();
  await running2;
  expect({
    stopped,
    reply,
    retry: await s.retry(),
    kept,
    deltas: deltas.length,
    retry2: await s2.retry(),
  }).toEqual({
    stopped: true,
    reply: ["assistant", "failed", "Half"],
    retry: false,
    kept: true,
    deltas: 1,
    retry2: false,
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
    const { messages, streamId } = await ctx.runMutation(
      agent.messages.addMessages,
      {
        threadId: ids.threadId,
        promptMessageId: ids.promptMessageId,
        turn: ids.turn,
        messages: [pending],
        createStream: { format: "UIMessageChunk" },
      },
    );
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
      await ctx.runMutation(agent.messages.addMessages, {
        threadId: ids.threadId,
        promptMessageId: ids.promptMessageId,
        turn: ids.turn,
        messages: [pending],
        createStream: { format: "UIMessageChunk" },
        onSaveMessages: await createFunctionHandle(hookRef("writer")),
      });
      gates.began.open();
      await gates.stopped.opened;
      return "crash";
    });
    const running = s.t
      .finishAllScheduledFunctions(vi.runAllTimers)
      .catch(() => {});
    await gates.began.opened;
    await s.t.mutation((ctx) =>
      ctx.runMutation(agent.streams.abortByOrder, {
        threadId: s.ids.threadId,
        order: 0,
        reason: "Stopped by user",
      }),
    );
    const during = (await s.rows()).at(-1);
    gates.stopped.open();
    await running;
    const endings = await s.t.run((ctx) => ctx.db.query("heard").collect());
    expect({
      during,
      after: (await s.rows()).at(-1),
      endings: endings
        .filter((h) => h.statuses.includes("failed"))
        .map((h) => h.hook),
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
  const stopped = await s.t.mutation((ctx) =>
    ctx.runMutation(agent.streams.abortByOrder, {
      threadId: s.ids.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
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
    await ctx.runMutation(agent.messages.addMessages, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      turn: ids.turn,
      messages: [pending],
      createStream: { format: "UIMessageChunk" },
    });
    return "crash";
  });
  await s.drain();
  const retried = await s.retry();
  jobs.push(async () => {
    ran = true;
  });
  await s.t.mutation((ctx) =>
    ctx.runMutation(agent.streams.abortByOrder, {
      threadId: s.ids.threadId,
      order: 0,
      reason: "Stopped by user",
    }),
  );
  const during = (await s.rows()).at(-1);
  await s.drain();
  const endings = await s.t.run((ctx) => ctx.db.query("heard").collect());
  expect({
    retried,
    during,
    ran,
    endings: endings
      .filter((h) => h.statuses.includes("failed"))
      .map((h) => h.hook),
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
    const saved = await ctx.runMutation(agent.messages.addMessages, {
      threadId: ids.threadId,
      promptMessageId: ids.promptMessageId,
      turn: ids.turn,
      messages: [pending],
      createStream: { format: "UIMessageChunk" },
    });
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
      const saved = await ctx.runMutation(agent.messages.addMessages, {
        threadId: ids.threadId,
        promptMessageId: ids.promptMessageId,
        turn: ids.turn,
        messages: [pending],
        createStream: { format: "UIMessageChunk" },
      });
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
      await ctx.runMutation(agent.messages.addMessages, {
        threadId: second.threadId,
        promptMessageId: second.promptMessageId,
        turn: second.turn,
        messages: [pending],
      });
      await ctx.runMutation(agent.messages.finalizeGeneration, {
        threadId: second.threadId,
        order: 0,
        generationId: second.turn,
        result: { status: "failed", error: "socket hang up" },
        failure: "retryable",
        onSaveMessages: await createFunctionHandle(hookRef("writer")),
      });
    });
    await s.t.finishAllScheduledFunctions(vi.runAllTimers).catch(() => {});
    const endings = await s.t.run((ctx) => ctx.db.query("heard").collect());
    expect({
      row: (await s.rows()).at(-1),
      endings: endings
        .filter((h) => h.statuses.includes("failed"))
        .map((h) => h.hook),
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
      const saved = await ctx.runMutation(agent.messages.addMessages, {
        threadId: ids.threadId,
        promptMessageId: ids.promptMessageId,
        turn: ids.turn,
        messages: [pending],
        createStream: { format: "UIMessageChunk" },
      });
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
    await s.t.finishAllScheduledFunctions(vi.runAllTimers).catch(() => {});
    const endings = await s.t.run((ctx) => ctx.db.query("heard").collect());
    expect({
      row: (await s.rows()).at(-1),
      endings: endings.filter((h) => h.statuses.includes("failed")).length,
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

test("a turn a new answer replaced while it ran is refused its later save: its reply and stream are gone", async () => {
  const s = await sent();
  const gates = { began: gate(), replaced: gate() };
  let late = "";
  jobs.push(
    async (ctx, ids) => {
      const { messages, streamId } = await ctx.runMutation(
        agent.messages.addMessages,
        {
          threadId: ids.threadId,
          promptMessageId: ids.promptMessageId,
          turn: ids.turn,
          messages: [pending],
          createStream: { format: "UIMessageChunk" },
        },
      );
      gates.began.open();
      await gates.replaced.opened;
      late = await refused(
        ctx.runMutation(agent.messages.addMessages, {
          threadId: ids.threadId,
          promptMessageId: ids.promptMessageId,
          pendingMessageId: messages[0]._id,
          generationId: ids.turn,
          finishStreamId: streamId,
          messages: [{ message: { role: "assistant", content: "Mars." } }],
        }),
      );
    },
    async (ctx, ids) => {
      const { messages } = await begin(ctx, ids);
      await fill(ctx, ids, messages[0]._id, "Venus.");
    },
  );
  const running = s.drain();
  await gates.began.opened;
  await s.t.mutation(async (ctx) =>
    ctx.runMutation(agent.messages.addMessages, {
      threadId: s.ids.threadId,
      promptMessageId: s.ids.promptMessageId,
      messages: [],
      generate: await createFunctionHandle(runRef),
    }),
  );
  const replaced = await s.rows();
  gates.replaced.open();
  await running;
  const streams = await s.t.query((ctx) =>
    ctx.runQuery(agent.streams.list, {
      threadId: s.ids.threadId,
      statuses: ["streaming", "finished", "aborted"],
    }),
  );
  expect({ replaced, late, rows: await s.rows(), streams }).toEqual({
    replaced: [["user", "success", "Go."]],
    late: REFUSED,
    rows: [
      ["user", "success", "Go."],
      ["assistant", "success", "Venus."],
    ],
    streams: [],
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
      ctx.runMutation(agent.messages.addMessages, {
        threadId,
        userId,
        messages: [{ message: { role: "user", content: "Go." } }],
        generate: await createFunctionHandle(runRef),
      }),
    );
    await t.finishAllScheduledFunctions(() => {}).catch(() => {});
  };
  await send("bob");
  await t.mutation((ctx) =>
    ctx.runMutation(agent.messages.retryGeneration, { threadId }),
  );
  await t.finishAllScheduledFunctions(() => {}).catch(() => {});
  await send();
  expect(users).toEqual(["bob", "bob", "alice"]);
});

test("a save with generate starts a turn at its new prompt or at promptMessageId, not both", async () => {
  const s = await sent();
  const error = await s.t
    .mutation(async (ctx) =>
      ctx.runMutation(agent.messages.addMessages, {
        threadId: s.ids.threadId,
        promptMessageId: s.ids.promptMessageId,
        messages: [{ message: { role: "user", content: "Again." } }],
        generate: await createFunctionHandle(runRef),
      }),
    )
    .then(
      () => "saved",
      (e: Error) => e.message,
    );
  expect(error).toContain("not both");
});
