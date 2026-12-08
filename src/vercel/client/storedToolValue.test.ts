import { afterEach, describe, expect, test, vi } from "vitest";
import { isStepCount } from "ai";
import type { ModelMessage, StepResult, ToolSet } from "ai";
import type { LanguageModelV4Content } from "@ai-sdk/provider";
import { z } from "zod/v4";
import { Agent, createTool } from "../index.js";
import { mockModel } from "./mockModel.js";
import { createThread } from "../../client/threads.js";
import { projectPersistedUIMessageChunks } from "../../streaming/materializePersistedUIMessageChunks.js";
import { collectContiguousStreamParts } from "../../streaming/persistedUIMessageChunks.js";
import {
  storedValueUrl,
  toolValueJson,
} from "../../streaming/storedToolValue.js";
import type { MessageDoc, StreamMessage } from "../../validators.js";
import {
  loadStoredToolOutputs,
  serializeResponseMessages,
  storeLargeStreamOutputs,
  storeLargeToolOutput,
} from "../mapping.js";
import { toUIMessages } from "../UIMessages.js";
import { fetchContextMessages } from "./search.js";
import { saveMessages } from "./messages.js";
import { components, initConvexTest } from "./setup.test.js";
import { DeltaStreamer } from "./streaming.js";
import type { ActionCtx } from "./types.js";

const big = (n = 300_000) => "x".repeat(n);

/**
 * Serves `fetch` of a stored file's URL from the test's own file storage.
 * convex-test's URLs name no real host, so the stub remembers the storage id
 * behind each URL that `storeFile` in files.ts asks `ctx.storage.getUrl` for.
 */
function fetchFromStorage(ctx: ActionCtx) {
  const ids = new Map<string, string>();
  const getUrl = ctx.storage.getUrl.bind(ctx.storage);
  ctx.storage.getUrl = (async (id: string) => {
    const url = await getUrl(id as never);
    if (url) ids.set(url, id);
    return url;
  }) as typeof ctx.storage.getUrl;
  vi.stubGlobal("fetch", async (url: string) => {
    const id = ids.get(url);
    const blob = id ? await ctx.storage.get(id as never) : null;
    return blob ? new Response(blob) : new Response(null, { status: 404 });
  });
}
afterEach(() => {
  vi.unstubAllGlobals();
});

const doc = (message: MessageDoc["message"]) => ({ message }) as MessageDoc;
const outputsOf = (docs: { message?: MessageDoc["message"] }[]) =>
  docs.flatMap((d) =>
    Array.isArray(d.message?.content)
      ? d.message.content.flatMap((p) =>
          p.type === "tool-result" ? [p.output] : [],
        )
      : [],
  );

describe("a tool result too large for a document", () => {
  test("of type content keeps each long text part in file storage, and loads it back", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const output = {
        type: "content",
        value: [
          { type: "text", text: "short" },
          { type: "text", text: big(1_200_000) },
        ],
      };
      const stored = await storeLargeToolOutput(ctx, components.agent, output);
      const [short, long] = (stored.output as typeof output).value;
      expect({
        files: stored.fileRefs.length,
        short,
        longText: long.text,
        longStored: storedValueUrl(long) === stored.fileRefs[0].url,
      }).toEqual({
        files: 1,
        short: { type: "text", text: "short" },
        longText: "",
        longStored: true,
      });
      const [loaded] = await loadStoredToolOutputs([
        doc({
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "c",
              toolName: "t",
              output: stored.output as never,
            },
          ],
        }),
      ]);
      expect(outputsOf([loaded])).toEqual([output]);
    });
  });

  test("saved in an assistant message, as a provider-executed tool's is, loads back", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const output = { type: "json", value: { rows: big() } };
      const stored = await storeLargeToolOutput(ctx, components.agent, output);
      expect(storedValueUrl(stored.output)).toBeDefined();
      const [loaded] = await loadStoredToolOutputs([
        doc({
          role: "assistant",
          content: [
            {
              type: "tool-result",
              toolCallId: "w",
              toolName: "web_search",
              providerExecuted: true,
              output: stored.output as never,
            },
          ],
        }),
      ]);
      expect(outputsOf([loaded])).toEqual([output]);
    });
  });

  test("is read back by fetchContextMessages in an action", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const threadId = await createThread(ctx, components.agent, {});
      await saveMessages(ctx, components.agent, {
        threadId,
        messages: [
          { role: "user", content: "Go." },
          {
            role: "assistant",
            content: [
              { type: "tool-call", toolCallId: "c", toolName: "t", input: {} },
            ],
          },
          {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "c",
                toolName: "t",
                output: { type: "text", value: big() },
              },
            ],
          },
        ],
      });
      const docs = await fetchContextMessages(ctx, components.agent, {
        userId: undefined,
        threadId,
        contextOptions: {},
      });
      expect(
        outputsOf(docs).map((o) => (o as { value: string }).value.length),
      ).toEqual([300_000]);
    });
  });
});

describe("a step's tool message with several results", () => {
  const step = (messages: ModelMessage[]) =>
    ({
      content: [],
      text: "",
      sources: [
        { type: "source", sourceType: "url", id: "s", url: "https://a" },
      ],
      warnings: undefined,
      usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
      finishReason: "tool-calls",
      response: { id: "r", timestamp: new Date(), modelId: "m", messages },
      providerMetadata: undefined,
    }) as unknown as StepResult<ToolSet>;

  test("is split one result per message even when a result owns a file, each message owning its own files, and the sources saved once", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const result = (toolCallId: string, value: string) => ({
        type: "tool-result" as const,
        toolCallId,
        toolName: "t",
        output: { type: "text" as const, value },
      });
      const messages: ModelMessage[] = [
        {
          role: "tool",
          content: [
            result("stored", big()),
            result("a", big(250_000)),
            result("b", big(250_000)),
            result("c", big(250_000)),
            result("d", big(250_000)),
          ],
        },
      ];
      const saved = await serializeResponseMessages(
        ctx,
        components.agent,
        step(messages),
        undefined,
        messages,
      );
      expect(
        saved.messages.map((m) => ({
          calls: (m.message.content as { toolCallId: string }[]).map(
            (p) => p.toolCallId,
          ),
          files: m.fileIds?.length ?? 0,
          sources: m.sources?.length ?? 0,
        })),
      ).toEqual([
        { calls: ["stored"], files: 1, sources: 1 },
        { calls: ["a"], files: 0, sources: 0 },
        { calls: ["b"], files: 0, sources: 0 },
        { calls: ["c"], files: 0, sources: 0 },
        { calls: ["d"], files: 0, sources: 0 },
      ]);
    });
  });
});

describe("a stream of large tool results", () => {
  const metadata = {
    order: 0,
    stepOrder: 0,
    agentName: "a",
    model: "m",
    provider: "p",
    providerOptions: {},
  };
  const options = {
    throttleMs: 0,
    abortSignal: undefined,
    compress: null,
    onAsyncAbort: async () => {},
  };
  const deltasOf = async (ctx: ActionCtx, threadId: string, streamId: string) =>
    collectContiguousStreamParts(
      await ctx.runQuery(components.agent.streams.listDeltas, {
        threadId,
        cursors: [{ cursor: 0, streamId }],
      }),
    ).parts as Record<string, any>[];

  test("sizes a result that holds a bigint", async () => {
    expect(toolValueJson({ n: 5n, big: 2n ** 70n })).toBe(
      '{"n":5,"big":"1180591620717411303424"}',
    );
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        threadId,
        format: "UIMessageChunk",
      });
      await streamer.addParts([
        { type: "tool-output-available", toolCallId: "c", output: { n: 5n } },
      ]);
      await streamer.finish();
      expect(
        (await deltasOf(ctx, threadId, streamer.streamId!)).map(
          (p) => p.output,
        ),
      ).toEqual([{ n: 5n }]);
    });
  });

  test("keeps a result over a delta's size in file storage, and recovery saves the same output a step's own save does", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        threadId,
        format: "UIMessageChunk",
      });
      const output = { rows: big(900_000) };
      await streamer.addParts([
        { type: "start" },
        { type: "start-step" },
        {
          type: "tool-input-available",
          toolCallId: "c",
          toolName: "t",
          input: {},
        },
        { type: "tool-output-available", toolCallId: "c", output },
      ] as never[]);
      await streamer.finish();
      const chunks = await deltasOf(ctx, threadId, streamer.streamId!);
      const chunk = chunks.find((p) => p.type === "tool-output-available")!;
      const url = chunk.providerMetadata.convexAgent.storedValue as string;
      const [stream] = (await ctx.runQuery(components.agent.streams.list, {
        threadId,
        statuses: ["finished"],
      })) as StreamMessage[];
      const recovered = projectPersistedUIMessageChunks(
        stream,
        chunks,
        { status: "success" },
        [{ url, fileId: "file" }],
      );
      const tool = recovered.find((m) => m.message.role === "tool")!;
      const direct = await storeLargeToolOutput(ctx, components.agent, {
        type: "json",
        value: output,
      });
      expect({
        streamed: chunk.output,
        saved: outputsOf([tool]),
        owns: tool.fileIds,
      }).toEqual({
        streamed: null,
        saved: [direct.output],
        owns: ["file"],
      });
      const [loaded] = await loadStoredToolOutputs([tool]);
      expect(outputsOf([loaded])).toEqual([{ type: "json", value: output }]);
      // The UI shows the same for the streamed chunk and the saved message:
      // no value, and the file's URL in the part's metadata.
      const [ui] = toUIMessages([
        {
          _id: "m",
          _creationTime: 0,
          order: 0,
          stepOrder: 0,
          status: "success",
          threadId,
          tool: true,
          message: tool.message,
        } as never,
      ]);
      const part = ui.parts.find((p) => "toolCallId" in p) as Record<
        string,
        any
      >;
      expect({
        output: part.output,
        stored: part.resultProviderMetadata.convexAgent,
      }).toEqual({
        output: chunk.output,
        stored: chunk.providerMetadata.convexAgent,
      });
    });
  });

  test("in the text stream format stores a tool-result part over a delta's size", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer<Record<string, unknown>>(
        components.agent,
        ctx,
        options,
        { ...metadata, threadId, format: undefined },
      );
      await streamer.addParts([
        {
          type: "tool-result",
          toolCallId: "c",
          toolName: "t",
          input: {},
          output: big(1_200_000),
        },
      ]);
      await streamer.finish();
      const [part] = await deltasOf(ctx, threadId, streamer.streamId!);
      expect({
        output: part.output,
        type: part.providerMetadata.convexAgent.storedType,
        stored: typeof part.providerMetadata.convexAgent.storedValue,
      }).toEqual({ output: "", type: "text", stored: "string" });
    });
  });

  test("writes the parts a size split put back when an abort starts during that write", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      let release!: () => void;
      const gate = new Promise<void>((resolve) => (release = resolve));
      let materializing!: () => void;
      const started = new Promise<void>((resolve) => (materializing = resolve));
      const streamer = new DeltaStreamer<Record<string, unknown>>(
        components.agent,
        ctx,
        {
          ...options,
          materialize: async (parts) => {
            materializing();
            await gate;
            return { parts, fileRefs: [] };
          },
        },
        { ...metadata, threadId, format: "UIMessageChunk" },
      );
      const outputs = ["a", "b", "c"].map((toolCallId) => ({
        type: "tool-output-available",
        toolCallId,
        output: big(200_000),
      }));
      const adding = streamer.addParts(outputs);
      await started;
      const failing = streamer.fail("stopped");
      release();
      await Promise.all([adding, failing]);
      expect(
        (await deltasOf(ctx, threadId, streamer.streamId!)).map(
          (p) => p.toolCallId,
        ),
      ).toEqual(["a", "b", "c"]);
    });
  });
});

test("storeLargeStreamOutputs leaves a small result and other parts as they are", async () => {
  const t = initConvexTest();
  await t.action(async (ctx) => {
    const parts = [
      { type: "text-delta", id: "t", delta: "hi" },
      { type: "tool-output-available", toolCallId: "c", output: "ok" },
    ];
    const stored = await storeLargeStreamOutputs(ctx, components.agent, parts);
    expect(stored).toEqual({ parts, fileRefs: [] });
  });
});

test("a retry of a failed reply sends the model its saved step's stored tool result", async () => {
  const usage = {
    inputTokens: { total: 1, noCache: 1, cacheRead: 0, cacheWrite: 0 },
    outputTokens: { total: 1, text: 1, reasoning: 0 },
  };
  const outputs: (LanguageModelV4Content[] | Error)[] = [
    [{ type: "tool-call", toolCallId: "c1", toolName: "lookup", input: "{}" }],
    new Error("socket hang up"),
    [{ type: "text", text: "Done" }],
  ];
  let calls = 0;
  let ran = 0;
  // The characters of tool messages in the latest model call's prompt.
  let seen = 0;
  const agent = new Agent(components.agent, {
    name: "a",
    languageModel: mockModel({
      doGenerate: async ({ prompt }) => {
        seen = JSON.stringify(prompt.filter((m) => m.role === "tool")).length;
        const content = outputs[calls++];
        if (content instanceof Error) throw content;
        return {
          content,
          finishReason: { unified: "stop" as const, raw: undefined },
          usage,
          warnings: [],
        };
      },
    }),
    stopWhen: isStepCount(3),
    callSettings: { maxRetries: 0 },
    tools: {
      lookup: createTool({
        inputSchema: z.object({}),
        execute: async () => {
          ran++;
          return big();
        },
      }),
    },
  });
  const t = initConvexTest();
  await t.action(async (ctx) => {
    fetchFromStorage(ctx);
    const threadId = await createThread(ctx, components.agent, {});
    const { messageId: promptMessageId } = await agent.saveMessage(ctx, {
      threadId,
      prompt: "Go",
    });
    const generate = () =>
      agent.generateText(ctx, { threadId }, { promptMessageId });
    await generate().catch(() => {});
    const result = await generate();
    expect({ read: seen > 300_000, ran, text: result.text }).toEqual({
      read: true,
      ran: 1,
      text: "Done",
    });
  });
});
