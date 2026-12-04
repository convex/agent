import { expect, test } from "vitest";
import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { isStepCount, toUIMessageStream, type UIMessageChunk } from "ai";
import { z } from "zod/v4";
import {
  Agent,
  createThread,
  createTool,
  deriveUIMessagesFromDeltas,
  listUIMessages,
  saveMessage,
} from "../index.js";
import type { MessageDoc } from "../../validators.js";
import { components, initConvexTest } from "./setup.test.js";
import { mockModel } from "./mockModel.js";
import type { ActionCtx } from "./types.js";

async function until(check: () => Promise<boolean> | boolean) {
  for (let i = 0; i < 400; i++) {
    if (await check()) return;
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
  throw new Error("timed out waiting");
}

async function promptThread(ctx: ActionCtx) {
  const threadId = await createThread(ctx, components.agent, {});
  const { messageId: promptMessageId } = await saveMessage(
    ctx,
    components.agent,
    { threadId, prompt: "Go." },
  );
  const rows = async () =>
    (
      await ctx.runQuery(components.agent.messages.listMessagesByThreadId, {
        threadId,
        order: "asc",
      })
    ).page as MessageDoc[];
  const streams = () =>
    ctx.runQuery(components.agent.streams.list, {
      threadId,
      statuses: ["streaming", "finished", "aborted"],
    });
  return { threadId, promptMessageId, rows, streams };
}

// Paced so the text waits out the delta throttle, with the last word still
// held back by the default chunking when the stream ends.
function endingModel(end: "error" | "throw" | "abort", stop: () => void) {
  const error = new Error("The provider failed");
  return mockModel({
    doStream: async ({ abortSignal }) => ({
      stream: new ReadableStream<LanguageModelV4StreamPart>({
        async start(controller) {
          controller.enqueue({ type: "stream-start", warnings: [] });
          controller.enqueue({ type: "text-start", id: "t" });
          controller.enqueue({
            type: "text-delta",
            id: "t",
            delta: "A partial ",
          });
          await new Promise((resolve) => setTimeout(resolve, 20));
          controller.enqueue({ type: "text-delta", id: "t", delta: "answer" });
          await new Promise((resolve) => setTimeout(resolve, 20));
          if (end === "abort") {
            stop();
            if (!abortSignal?.aborted) {
              await new Promise((resolve) =>
                abortSignal?.addEventListener("abort", resolve),
              );
            }
            controller.error(new DOMException("Stopped", "AbortError"));
          } else if (end === "throw") {
            controller.error(error);
          } else {
            controller.enqueue({ type: "error", error });
            controller.enqueue({
              type: "finish",
              finishReason: { unified: "error", raw: undefined },
              usage: {
                inputTokens: {
                  total: 1,
                  noCache: 1,
                  cacheRead: 0,
                  cacheWrite: 0,
                },
                outputTokens: { total: 1, text: 1, reasoning: 0 },
              },
            });
            controller.close();
          }
        },
      }),
    }),
  });
}

test.each(["error", "throw", "abort"] as const)(
  "a stream that ends on %s keeps the text its caller saw (#479)",
  async (end) => {
    await initConvexTest().action(async (ctx) => {
      const s = await promptThread(ctx);
      const stop = new AbortController();
      const agent = new Agent(components.agent, {
        name: "lifecycle",
        languageModel: endingModel(end, () => stop.abort("Stopped")),
      });
      let seen = "";
      await agent
        .streamText(
          ctx,
          { threadId: s.threadId },
          {
            promptMessageId: s.promptMessageId,
            abortSignal: stop.signal,
            onChunk: ({ chunk }) => {
              if (chunk.type === "text-delta") seen += chunk.text;
            },
          },
          { saveStreamDeltas: true },
        )
        .then((result) => result.consumeStream())
        .catch(() => {});
      await until(async () => (await s.rows()).at(-1)?.status !== "pending");
      const [stream] = await s.streams();
      const deltas = await ctx.runQuery(components.agent.streams.listDeltas, {
        threadId: s.threadId,
        cursors: [{ streamId: stream.streamId, cursor: 0 }],
      });
      const streamed = deltas
        .flatMap((d) => d.parts as { type: string; delta?: string }[])
        .filter((p) => p.type === "text-delta")
        .map((p) => p.delta)
        .join("");
      // A throw drops the word the default chunking still held.
      expect(seen).toBe(end === "throw" ? "A partial " : "A partial answer");
      expect(stream.status).toBe("aborted");
      expect(streamed).toBe(seen);
      expect((await s.rows()).at(-1)).toMatchObject({
        status: "failed",
        text: seen,
      });
    });
  },
);

test("a tool call with invalid input streams the chunks toUIMessageStream does", async () => {
  await initConvexTest().action(async (ctx) => {
    const s = await promptThread(ctx);
    const tools = {
      lookup: createTool({
        inputSchema: z.object({ q: z.string() }),
        execute: async () => "found",
      }),
    };
    const agent = new Agent(components.agent, {
      name: "lifecycle",
      languageModel: mockModel({
        contentSteps: [
          [
            {
              type: "tool-call",
              toolCallId: "call",
              toolName: "lookup",
              input: '{"q":1}',
            },
          ],
          [{ type: "text", text: "Not found." }],
        ],
      }),
      tools,
      stopWhen: isStepCount(2),
    });
    const result = await agent.streamText(
      ctx,
      { threadId: s.threadId },
      { promptMessageId: s.promptMessageId },
      { saveStreamDeltas: true },
    );
    const chunks: UIMessageChunk[] = [];
    for await (const chunk of toUIMessageStream({
      stream: result.stream,
      tools,
    })) {
      chunks.push(chunk);
    }
    const [stream] = await s.streams();
    const deltas = await ctx.runQuery(components.agent.streams.listDeltas, {
      threadId: s.threadId,
      cursors: [{ streamId: stream.streamId, cursor: 0 }],
    });
    const toolChunks = (parts: { type: string }[]) =>
      parts.filter((part) => part.type.startsWith("tool-"));
    expect(toolChunks(deltas.flatMap((d) => d.parts))).toEqual(
      toolChunks(chunks),
    );
  });
});

test("a stopped step reloads the tool results it streamed", async () => {
  await initConvexTest().action(async (ctx) => {
    const s = await promptThread(ctx);
    const stop = new AbortController();
    const tools = {
      fast: createTool({
        inputSchema: z.object({}),
        execute: async () => "fast result",
      }),
      broken: createTool({
        inputSchema: z.object({}),
        execute: async (): Promise<string> => {
          throw new Error("lookup failed");
        },
      }),
      slow: createTool({
        inputSchema: z.object({}),
        execute: async (_ctx, _input, options): Promise<string> => {
          await new Promise((resolve) =>
            options.abortSignal?.addEventListener("abort", resolve),
          );
          throw new DOMException("Stopped", "AbortError");
        },
      }),
    };
    const agent = new Agent(components.agent, {
      name: "lifecycle",
      languageModel: mockModel({
        contentSteps: [
          [
            { type: "text", text: "Looking. " },
            ...(["fast", "broken", "slow"] as const).map((toolName) => ({
              type: "tool-call" as const,
              toolCallId: toolName,
              toolName,
              input: "{}",
            })),
          ],
          [{ type: "text", text: "Done." }],
        ],
      }),
      tools,
      stopWhen: isStepCount(2),
    });
    const streamed = async () => {
      const streams = await s.streams();
      const deltas = await ctx.runQuery(components.agent.streams.listDeltas, {
        threadId: s.threadId,
        cursors: streams.map((st) => ({ streamId: st.streamId, cursor: 0 })),
      });
      return { streams, deltas };
    };
    const run = agent
      .streamText(
        ctx,
        { threadId: s.threadId },
        { promptMessageId: s.promptMessageId, abortSignal: stop.signal },
        { saveStreamDeltas: { throttleMs: 0 } },
      )
      .then((result) => result.consumeStream())
      .catch(() => {});
    await until(async () => {
      const types = (await streamed()).deltas.flatMap((d) =>
        d.parts.map((p: { type: string }) => p.type),
      );
      return (
        types.includes("tool-output-available") &&
        types.includes("tool-output-error")
      );
    });
    stop.abort("Stopped by the user");
    await run;
    await until(async () =>
      (await s.rows()).every((row) => row.status !== "pending"),
    );
    const { streams, deltas } = await streamed();
    const live = await deriveUIMessagesFromDeltas(s.threadId, streams, deltas);
    const reloaded = await listUIMessages(ctx, components.agent, {
      threadId: s.threadId,
      paginationOpts: { cursor: null, numItems: 10 },
    });
    const view = (parts: readonly object[]) =>
      (parts as Record<string, unknown>[])
        .filter((p) => p.type !== "step-start")
        .map(({ type, state, text, output, errorText }) => ({
          type,
          state,
          text,
          errorText,
          ...(state === "output-available" ? { output } : {}),
        }));
    const assistant = reloaded.page.filter((m) => m.role === "assistant");
    const broken = (messages: typeof live) =>
      messages.flatMap((m) => m.parts).find((p) => p.type === "tool-broken");
    expect(broken(live)).toEqual({
      type: "tool-broken",
      toolCallId: "broken",
      state: "output-error",
      input: {},
      errorText: "Error: lookup failed",
    });
    // A reloaded error part also keeps its output, as it did before.
    expect(broken(assistant)).toEqual({
      ...broken(live),
      output: "Error: lookup failed",
    });
    expect(view(assistant.flatMap((m) => m.parts))).toEqual(
      view(live.flatMap((m) => m.parts)),
    );
    expect(view(live.flatMap((m) => m.parts))).toMatchObject([
      { type: "text", text: "Looking. " },
      { type: "tool-fast", state: "output-available", output: "fast result" },
      {
        type: "tool-broken",
        state: "output-error",
        errorText: "Error: lookup failed",
      },
      { type: "tool-slow", state: "input-available" },
    ]);
  });
});
