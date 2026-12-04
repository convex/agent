// Contention scenario for durable mutation tools: one durable step whose model
// calls 5 mutation tools in parallel, alone, and with a stop of the turn
// (abortByOrder, or abort by stream id) landing while 3 of the 5 are in flight.
//
// convex-test runs top-level transactions one at a time, so no OCC conflict can
// happen here. Instead every component and app transaction is traced: what it
// read and wrote, by document, and the window it was in flight from the action's
// side. A pair whose windows overlap, where one writes a document the other read,
// is a conflict a cloud deployment would resolve by retrying the reader. The
// cloud run of this scenario measures the real retries.
//
// Prints CONTENTION lines; asserts each mutation ran at most once (its record
// commits in the same transaction as its effect), and that with no stop no
// tool run conflicts on the turn.
import { AsyncLocalStorage } from "node:async_hooks";
import { beforeEach, expect, test } from "vitest";
import { v } from "convex/values";
import {
  defineSchema,
  defineTable,
  getFunctionName,
  makeFunctionReference,
  type FunctionReference,
} from "convex/server";
import { defineTestApp } from "convex-test";
import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { stepCountIs, type ToolExecutionOptions } from "ai";
import { z } from "zod/v4";
import componentTest from "../../test.js";
import {
  abortStream,
  Agent,
  createThread,
  createTool,
  mockModel,
  type GenerateAction,
} from "../index.js";
import type { ActionCtx } from "./types.js";
import { runTurnJob, TURN } from "./durable.js";

const ITEMS = ["a", "b", "c", "d", "e"];

type Tx = {
  label: string;
  start: number;
  end: number;
  reads: Map<string, string>;
  writes: Map<string, string>;
  error?: string;
};
const als = new AsyncLocalStorage<Tx>();
let txs: Tx[] = [];
let clock = 0;
let installed = false;
function install() {
  if (installed) return;
  installed = true;
  const inner = (globalThis as unknown as { Convex: Record<string, unknown> })
    .Convex;
  const tables = new Map<number, string>();
  (globalThis as unknown as { Convex: unknown }).Convex = {
    get syscall() {
      const f = inner.syscall as (op: string, json: string) => string;
      return (op: string, json: string) => {
        const out = f(op, json);
        if (op === "1.0/queryStream") {
          const q = JSON.parse(json).query?.source ?? {};
          tables.set(
            JSON.parse(out).queryId,
            String(q.indexName ?? q.tableName ?? "query").split(".")[0],
          );
        }
        return out;
      };
    },
    get jsSyscall() {
      return inner.jsSyscall;
    },
    get asyncSyscall() {
      const f = inner.asyncSyscall as (
        op: string,
        json: string,
      ) => Promise<string>;
      return async (op: string, json: string) => {
        const out = await f(op, json);
        const tx = als.getStore();
        if (!tx) return out;
        const a = JSON.parse(json);
        const r = JSON.parse(out);
        if (op === "1.0/get" && r !== null) tx.reads.set(r._id, a.table);
        else if (op === "1.0/queryStreamNext" && !r.done && r.value) {
          tx.reads.set(r.value._id, tables.get(a.queryId) ?? "query");
        } else if (op === "1.0/queryPage") {
          for (const d of r.page) tx.reads.set(d._id, "page");
        } else if (op === "1.0/insert") tx.writes.set(r._id, a.table);
        else if (
          op === "1.0/shallowMerge" ||
          op === "1.0/replace" ||
          op === "1.0/remove"
        ) {
          tx.reads.set(a.id, a.table);
          tx.writes.set(a.id, a.table);
        }
        return out;
      };
    },
  };
}

const nameOf = (ref: unknown) => {
  const path = (ref as Record<symbol, unknown>)[Symbol.for("toReferencePath")];
  if (typeof path === "string") return path.split("/").slice(-2).join("/");
  try {
    return getFunctionName(ref as never);
  } catch {
    return String(ref);
  }
};
const counts = new Map<string, number>();
function traced<T>(label: string, run: () => Promise<T>): Promise<T> {
  const n = (counts.get(label) ?? 0) + 1;
  counts.set(label, n);
  const tx: Tx = {
    label: `${label}#${n}`,
    start: clock++,
    end: Infinity,
    reads: new Map(),
    writes: new Map(),
  };
  txs.push(tx);
  return als.run(tx, run).then(
    (value) => {
      tx.end = clock++;
      return value;
    },
    (error: unknown) => {
      tx.end = clock++;
      tx.error = error instanceof Error ? error.message : String(error);
      throw error;
    },
  );
}
function tracedCtx(ctx: ActionCtx): ActionCtx {
  return {
    ...ctx,
    runMutation: ((ref: unknown, ...rest: unknown[]) =>
      traced(nameOf(ref), () =>
        (ctx.runMutation as (...a: unknown[]) => Promise<unknown>)(
          ref,
          ...rest,
        ),
      )) as ActionCtx["runMutation"],
  };
}

/** Pairs in flight together where one wrote a document the other read. */
function conflicts() {
  const out: { writer: string; reader: string; table: string }[] = [];
  for (const w of txs) {
    for (const r of txs) {
      if (w === r || !(w.start < r.end && r.start < w.end)) continue;
      for (const [id, table] of w.writes) {
        if (r.reads.has(id))
          out.push({ writer: w.label, reader: r.label, table });
      }
    }
  }
  return out;
}

const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
  outputTokens: { total: 1, text: 1, reasoning: 0 },
};
const toolStep: LanguageModelV4StreamPart[] = [
  { type: "stream-start", warnings: [] },
  ...ITEMS.map(
    (item, i): LanguageModelV4StreamPart => ({
      type: "tool-call",
      toolCallId: `c${i}`,
      toolName: "place",
      input: JSON.stringify({ item }),
    }),
  ),
  { type: "finish", finishReason: { unified: "tool-calls", raw: "" }, usage },
];
const answer: LanguageModelV4StreamPart[] = [
  { type: "stream-start", warnings: [] },
  { type: "text-start", id: "t" },
  { type: "text-delta", id: "t", delta: "Done." },
  { type: "text-end", id: "t" },
  { type: "finish", finishReason: { unified: "stop", raw: "stop" }, usage },
];

const app = defineTestApp({
  schema: defineSchema({ effects: defineTable({ item: v.string() }) }),
  components: { agent: componentTest },
});
const components = app.components;
const effectRef = makeFunctionReference<"mutation">(
  "chat:effect",
) as unknown as FunctionReference<
  "mutation",
  "internal",
  { item: string },
  string
>;

let started: string[] = [];
let ran: string[] = [];
let refused: string[] = [];
let gates = new Map<string, { opened: Promise<void>; open: () => void }>();
let jobError: string | undefined;
function gate(item: string) {
  let open!: () => void;
  const opened = new Promise<void>((resolve) => (open = resolve));
  gates.set(item, { opened, open });
}

const place = createTool({
  inputSchema: z.object({ item: z.string() }),
  mutation: effectRef,
});
const runPlace = place.execute!;
place.execute = async function (
  input: { item: string },
  options: ToolExecutionOptions<any>,
) {
  started.push(input.item);
  await gates.get(input.item)?.opened;
  try {
    const out = (await runPlace.call(this, input, options)) as string;
    ran.push(input.item);
    return out;
  } catch (error) {
    refused.push(input.item);
    throw error;
  }
};

const agent = new Agent(components.agent, {
  name: "contention",
  languageModel: mockModel(),
  tools: { place },
  stopWhen: stepCountIs(3),
});

// The default job's streamText args, with the turn's handle it passes.
const turnOf = (ids: { promptMessageId: string; turn: string }) =>
  ({ promptMessageId: ids.promptMessageId, [TURN]: ids.turn }) as {
    promptMessageId: string;
  };

const { createTest } = app.defineModules({
  chat: {
    job: app.internalAction({
      args: {
        threadId: v.string(),
        promptMessageId: v.string(),
        turn: v.string(),
        userId: v.optional(v.string()),
      },
      handler: (ctx, ids) =>
        runTurnJob(ctx, agent.component, ids, true, async () => {
          const model = mockModel({
            doStream: async (options) => {
              const answered = options.prompt.some((m) => m.role === "tool");
              const parts = answered ? answer : toolStep;
              return {
                stream: new ReadableStream({
                  start(c) {
                    parts.forEach((p) => c.enqueue(p));
                    c.close();
                  },
                }),
              };
            },
          });
          try {
            const result = await agent.streamText(
              tracedCtx(ctx as ActionCtx),
              { threadId: ids.threadId },
              { ...turnOf(ids), model },
              { saveStreamDeltas: { throttleMs: 0 } },
            );
            await result.consumeStream();
            await result.text;
          } catch (error) {
            jobError = error instanceof Error ? error.message : String(error);
          }
        }),
    }),
    effect: app.internalMutation({
      args: { item: v.string() },
      handler: async (ctx, { item }) => {
        await ctx.db.insert("effects", { item });
        return `placed ${item}`;
      },
    }),
  },
});
const job = makeFunctionReference<"action">(
  "chat:job",
) as unknown as GenerateAction;

async function until(check: () => boolean | Promise<boolean>) {
  for (let i = 0; i < 1000; i++) {
    if (await check()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error("timed out waiting");
}

beforeEach(() => {
  txs = [];
  counts.clear();
  started = [];
  ran = [];
  refused = [];
  gates = new Map();
  jobError = undefined;
});

type Stop = "none" | "abortByOrder" | "abortByStreamId";

async function scenario(stop: Stop) {
  const t = createTest();
  install();
  const threadId = await t.mutation((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  if (stop !== "none") ITEMS.forEach(gate);
  await t.mutation((ctx) =>
    agent.saveMessage(ctx, { threadId, prompt: "Place five.", generate: job }),
  );
  const drained = t.finishAllScheduledFunctions(() => {});
  if (stop !== "none") {
    await until(() => started.length === ITEMS.length);
    gates.get("a")!.open();
    gates.get("b")!.open();
    await until(() => ran.length + refused.length === 2);
    const [streamed] = await t.query((ctx) =>
      ctx.runQuery(components.agent.streams.list, { threadId }),
    );
    const stopping = traced(stop, () =>
      t.mutation((ctx) =>
        abortStream(
          ctx,
          components.agent,
          stop === "abortByOrder"
            ? { threadId, order: 0, reason: "Stopped" }
            : { streamId: streamed.streamId, reason: "Stopped" },
        ),
      ),
    );
    for (const item of ["c", "d", "e"]) gates.get(item)!.open();
    await stopping;
  }
  await drained;
  const effects = await t.run((ctx) => ctx.db.query("effects").collect());
  const byItem = new Map<string, number>();
  for (const { item } of effects) byItem.set(item, (byItem.get(item) ?? 0) + 1);
  const found = conflicts();
  const lines = [
    `CONTENTION ${stop} | effects ${JSON.stringify(Object.fromEntries(byItem))} | ran ${ran.join(",")} | refused ${refused.join(",")} | job ${jobError ?? "ok"}`,
    ...txs.map((tx) => {
      const tally = (m: Map<string, string>) => {
        const c = new Map<string, number>();
        for (const table of m.values()) c.set(table, (c.get(table) ?? 0) + 1);
        return JSON.stringify(Object.fromEntries(c));
      };
      return `CONTENTION ${stop} | tx ${tx.label} [${tx.start},${tx.end}] reads ${tally(tx.reads)} writes ${tally(tx.writes)}${tx.error ? ` error ${tx.error}` : ""}`;
    }),
    ...(found.length
      ? found.map(
          (c) =>
            `CONTENTION ${stop} | conflict ${c.writer} writes ${c.table} read by ${c.reader}`,
        )
      : [`CONTENTION ${stop} | conflict none`]),
  ];
  console.log(lines.join("\n"));
  const { page } = await t.query((ctx) =>
    ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
      threadId,
      order: "desc",
      paginationOpts: { numItems: 1, cursor: null },
    }),
  );
  const last = page.map((m) => [m.message?.role, m.status, m.text])[0];
  return { effects, byItem, found, last };
}

test("5 parallel mutation tools in one durable step: each runs once, and none conflicts on the turn", async () => {
  const { effects, byItem, found, last } = await scenario("none");
  expect({ jobError, last }).toEqual({
    jobError: undefined,
    last: ["assistant", "success", "Done."],
  });
  expect(effects).toHaveLength(ITEMS.length);
  expect([...byItem.values()].every((n) => n === 1)).toBe(true);
  expect(refused).toEqual([]);
  const toolRuns = found.filter(
    (c) =>
      c.table === "turns" &&
      (c.writer.startsWith("generations/runMutation") ||
        c.reader.startsWith("generations/runMutation")),
  );
  expect(toolRuns).toEqual([]);
});

test.each(["abortByOrder", "abortByStreamId"] as const)(
  "5 parallel mutation tools, %s while 3 are in flight: none runs twice",
  async (stop) => {
    const { byItem, effects } = await scenario(stop);
    expect([...byItem.values()].every((n) => n === 1)).toBe(true);
    expect(byItem.get("a")).toBe(1);
    expect(byItem.get("b")).toBe(1);
    expect(effects.length).toBe(ran.length);
    expect(ran.length + refused.length).toBe(ITEMS.length);
  },
);
