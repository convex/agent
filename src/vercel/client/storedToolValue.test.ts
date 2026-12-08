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
import { convexValueSize } from "../../streaming/valueSize.js";
import type { MessageDoc, StreamMessage } from "../../validators.js";
import {
  loadStoredToolOutputs,
  STORED_VALUE_GONE,
  serializeMessage,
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

  test("holding bytes, an int64, NaN and an infinity loads back unchanged", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const output = {
        type: "json",
        value: {
          rows: big(),
          bytes: new Uint8Array([1, 2, 3]).buffer,
          count: 2n ** 60n,
          ratio: NaN,
          limit: Infinity,
        },
      };
      const stored = await storeLargeToolOutput(ctx, components.agent, output);
      expect(storedValueUrl(stored.output)).toBeDefined();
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
      const value = (outputsOf([loaded])[0] as typeof output).value;
      expect({
        ...value,
        rows: value.rows.length,
        bytes: [...new Uint8Array(value.bytes)],
      }).toEqual({
        rows: 300_000,
        bytes: [1, 2, 3],
        count: 2n ** 60n,
        ratio: NaN,
        limit: Infinity,
      });
    });
  });

  test("with a field name Convex refuses is stored as plain JSON", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const output = { type: "json", value: { $ref: "#/a", rows: big() } };
      const stored = await storeLargeToolOutput(ctx, components.agent, output);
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

describe("a message saved again with a stored tool result in it", () => {
  const toolMessage = (output: unknown) => ({
    role: "tool" as const,
    content: [
      {
        type: "tool-result" as const,
        toolCallId: "c",
        toolName: "t",
        output: output as never,
      },
    ],
  });

  test("counts itself on the result's file, from an action or a mutation, so deleting the first message keeps the file", async () => {
    const t = initConvexTest();
    const { threadId, saved } = await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { messages } = await saveMessages(ctx, components.agent, {
        threadId,
        messages: [toolMessage({ type: "text", value: big() })],
      });
      return { threadId, saved: messages[0] };
    });
    // The app copies the message as it read it, without its fileIds.
    const fromAction = await t.action(async (ctx) => {
      const { messages } = await saveMessages(ctx, components.agent, {
        threadId: await createThread(ctx, components.agent, {}),
        messages: [saved.message!],
      });
      return messages[0];
    });
    const fromMutation = await t.mutation(async (ctx) => {
      const { messages } = await saveMessages(ctx, components.agent, {
        threadId: await createThread(ctx, components.agent, {}),
        messages: [saved.message!],
      });
      return messages[0];
    });
    await t.mutation(components.agent.messages.deleteByIds, {
      messageIds: [saved._id],
    });
    const file = await t.query(components.agent.files.get, {
      fileId: saved.fileIds![0],
    });
    expect({
      owned: [fromAction.fileIds, fromMutation.fileIds],
      refcount: file?.refcount,
      threadId: typeof threadId,
    }).toEqual({
      owned: [saved.fileIds, saved.fileIds],
      refcount: 2,
      threadId: "string",
    });
  });

  test("whose file is gone gives the model an error result, and a failed read still throws", async () => {
    const gone = toolMessage({
      type: "json",
      value: null,
      providerOptions: { convexAgent: { storedValue: "https://files/gone" } },
    });
    vi.stubGlobal("fetch", async () => new Response(null, { status: 404 }));
    expect(outputsOf(await loadStoredToolOutputs([doc(gone)]))).toEqual([
      { type: "error-text", value: STORED_VALUE_GONE },
    ]);
    vi.stubGlobal("fetch", async () => new Response(null, { status: 503 }));
    await expect(loadStoredToolOutputs([doc(gone)])).rejects.toThrow(
      "A stored tool result could not be read",
    );
  });
});

const MEBIBYTE = 1024 * 1024;
// 216,000 bytes as Convex counts them (9 a number) and 48,000 characters of
// JSON.
const zeros = () => Array.from({ length: 3 }, () => Array(8_000).fill(0));

describe("a tool result's size", () => {
  test("is the bytes Convex counts, not its JSON characters", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      // 256,000 characters of JSON, and 1.15 MB in a document.
      const numbers = Array.from({ length: 16 }, () => Array(8_000).fill(0));
      expect(toolValueJson(numbers).length).toBeLessThan(256 * 1024);
      const stored = await Promise.all(
        [
          { type: "json", value: numbers },
          { type: "text", value: "é".repeat(200_000) },
          {
            type: "content",
            value: [{ type: "text", text: "é".repeat(200_000) }],
          },
        ].map((output) => storeLargeToolOutput(ctx, components.agent, output)),
      );
      expect(stored.map((s) => s.fileRefs.length)).toEqual([1, 1, 1]);
    });
  });

  test("counts a content result's text against what its inline files left", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      // Six files of 80,000 base64 characters stay inline, 480 KB of the
      // message's 512 KiB, so 240 KB of text does not fit with them.
      const file = {
        type: "file",
        mediaType: "application/octet-stream",
        data: { type: "data", data: "A".repeat(80_000) },
      };
      const { message, fileIds } = await serializeMessage(
        ctx,
        components.agent,
        {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "c",
              toolName: "t",
              output: {
                type: "content",
                value: [
                  ...Array.from({ length: 6 }, () => file),
                  { type: "text", text: "é".repeat(120_000) },
                ],
              },
            },
          ],
        } as never,
      );
      const [{ output }] = message.content as { output: { value: any[] } }[];
      expect({
        inlineFiles: output.value.filter((p) => p.data?.type === "data").length,
        text: output.value.at(-1).text,
        stored: storedValueUrl(output.value.at(-1)) !== undefined,
        files: fileIds?.length,
      }).toEqual({ inlineFiles: 6, text: "", stored: true, files: 1 });
    });
  });

  test("stays inline from a ctx with runAction and no storage, as a workflow step's is", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const workflowCtx = {
        runQuery: ctx.runQuery,
        runMutation: ctx.runMutation,
        runAction: ctx.runAction,
      } as unknown as ActionCtx;
      const output = { type: "text", value: big() };
      expect(
        await storeLargeToolOutput(workflowCtx, components.agent, output),
      ).toEqual({ output, fileRefs: [] });
    });
  });
});

describe("an assistant message with several provider-executed results", () => {
  test("keeps what fits one document inline and stores the rest", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const { message, fileIds } = await serializeMessage(
        ctx,
        components.agent,
        {
          role: "assistant",
          content: ["a", "b", "c", "d", "e"].map((toolCallId) => ({
            type: "tool-result",
            toolCallId,
            toolName: "search",
            output: { type: "text", value: big(250_000) },
          })),
        } as never,
      );
      expect({
        stored: outputsOf([{ message }]).map(
          (output) => storedValueUrl(output) !== undefined,
        ),
        files: fileIds?.length,
        fits: convexValueSize(message) < MEBIBYTE,
      }).toEqual({
        stored: [false, false, true, true, true],
        files: 3,
        fits: true,
      });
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

  test("keeps what one save mutation can write inline across the step's messages, and stores the rest", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      // Each of the 70 results is under MAX_INLINE_TOOL_OUTPUT and gets a
      // message of its own, so nothing but the step's budget keeps the one
      // `saveStep` call under the 16 MiB a mutation can write.
      const messages: ModelMessage[] = [
        {
          role: "tool",
          content: Array.from({ length: 70 }, (_, i) => ({
            type: "tool-result" as const,
            toolCallId: `c${i}`,
            toolName: "t",
            output: { type: "text" as const, value: big(250_000) },
          })),
        },
      ];
      const saved = await serializeResponseMessages(
        ctx,
        components.agent,
        { ...step(messages), text: "Looking." } as StepResult<ToolSet>,
        undefined,
        messages,
      );
      expect({
        messages: saved.messages.length,
        inlineUnder4MiB:
          convexValueSize(saved.messages.map((m) => m.message)) <
          4 * 1024 * 1024 + 70 * 1024,
        stored: saved.messages.filter((m) => m.fileIds?.length).length,
        withText: saved.messages.filter((m) => m.text !== undefined).length,
      }).toEqual({
        messages: 70,
        inlineUnder4MiB: true,
        stored: 54,
        withText: 1,
      });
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

  test("splits a delta by the bytes Convex counts for its parts", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer<Record<string, unknown>>(
        components.agent,
        ctx,
        options,
        { ...metadata, threadId, format: "UIMessageChunk" },
      );
      // 240,000 characters of JSON between them, and 1.08 MB in a document.
      await streamer.addParts(
        ["a", "b", "c", "d", "e"].map((toolCallId) => ({
          type: "tool-output-available",
          toolCallId,
          output: zeros(),
        })),
      );
      await streamer.finish();
      const deltas = await ctx.runQuery(components.agent.streams.listDeltas, {
        threadId,
        cursors: [{ cursor: 0, streamId: streamer.streamId! }],
      });
      expect({
        calls: deltas.flatMap((d) =>
          (d.parts as { toolCallId: string }[]).map((p) => p.toolCallId),
        ),
        fit: deltas.every((d) => convexValueSize(d) < MEBIBYTE),
      }).toEqual({ calls: ["a", "b", "c", "d", "e"], fit: true });
    });
  });

  test("keeps the results of provider-executed tools in one step to what its assistant message holds", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        threadId,
        format: "UIMessageChunk",
      });
      const calls = ["a", "b", "c", "d", "e"];
      await streamer.addParts([
        { type: "start" },
        { type: "start-step" },
        ...calls.flatMap((toolCallId) => [
          {
            type: "tool-input-available",
            toolCallId,
            toolName: "search",
            input: {},
            providerExecuted: true,
          },
          {
            type: "tool-output-available",
            toolCallId,
            output: big(250_000),
            providerExecuted: true,
          },
        ]),
      ] as never[]);
      await streamer.finish();
      const chunks = await deltasOf(ctx, threadId, streamer.streamId!);
      const [stream] = (await ctx.runQuery(components.agent.streams.list, {
        threadId,
        statuses: ["finished"],
      })) as StreamMessage[];
      const recovered = projectPersistedUIMessageChunks(stream, chunks, {
        status: "failed",
      });
      expect({
        roles: recovered.map((m) => m.message.role),
        stored: outputsOf(recovered).map(
          (output) => storedValueUrl(output) !== undefined,
        ),
        fits: convexValueSize(recovered[0].message) < MEBIBYTE,
      }).toEqual({
        roles: ["assistant"],
        stored: [false, false, true, true, true],
        fits: true,
      });
    });
  });

  test("runs a part a delta's size split left for the next delta through storage once", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        threadId,
        format: "UIMessageChunk",
      });
      const result = (toolCallId: string, size: number) => ({
        type: "tool-output-available",
        toolCallId,
        output: big(size),
        providerExecuted: true,
      });
      // "a" and "b" are each just under MAX_INLINE_TOOL_OUTPUT, counting a
      // string's two extra bytes, so they stay inline and leave the step's
      // assistant message one byte of its 512 KiB. "c" goes to file storage.
      // The first delta has room for "a" only, so "b" and "c" wait for the
      // second.
      await streamer.addParts([
        { type: "start" },
        { type: "start-step" },
        result("a", 262_142),
        result("b", 262_141),
        result("c", 300_000),
      ] as never[]);
      await streamer.finish();
      const chunks = (await deltasOf(ctx, threadId, streamer.streamId!)).filter(
        (chunk) => chunk.type === "tool-output-available",
      ) as {
        output: string;
        providerMetadata?: { convexAgent: { storedValue: string } };
      }[];
      const stored = chunks[2].providerMetadata!.convexAgent.storedValue;
      expect({
        inline: chunks.map((chunk) => chunk.output.length),
        stored: chunks.map((chunk) => chunk.providerMetadata !== undefined),
        file: (await (await fetch(stored)).text()).length,
      }).toEqual({
        inline: [262_142, 262_141, 0],
        stored: [false, false, true],
        file: 300_000,
      });
    });
  });

  test("recovers one tool message per result, as a step's own save makes them", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        threadId,
        format: "UIMessageChunk",
      });
      const calls = ["a", "b", "c", "d", "e"];
      await streamer.addParts([
        { type: "start" },
        { type: "start-step" },
        ...calls.flatMap((toolCallId) => [
          {
            type: "tool-input-available",
            toolCallId,
            toolName: "t",
            input: {},
          },
          { type: "tool-output-available", toolCallId, output: big(250_000) },
        ]),
      ] as never[]);
      await streamer.finish();
      const [stream] = (await ctx.runQuery(components.agent.streams.list, {
        threadId,
        statuses: ["finished"],
      })) as StreamMessage[];
      const recovered = projectPersistedUIMessageChunks(
        stream,
        await deltasOf(ctx, threadId, streamer.streamId!),
        { status: "failed" },
      );
      // The rows a save of the same step makes, which
      // getStreamingMessagesWithMetadata in component/streams.ts counts to
      // skip the ones already saved.
      const messages: ModelMessage[] = [
        {
          role: "assistant",
          content: calls.map((toolCallId) => ({
            type: "tool-call" as const,
            toolCallId,
            toolName: "t",
            input: {},
          })),
        },
        {
          role: "tool",
          content: calls.map((toolCallId) => ({
            type: "tool-result" as const,
            toolCallId,
            toolName: "t",
            output: { type: "text" as const, value: big(250_000) },
          })),
        },
      ];
      const saved = await serializeResponseMessages(
        ctx,
        components.agent,
        {
          content: [],
          text: "",
          sources: [],
          usage: { inputTokens: 1, outputTokens: 1, totalTokens: 2 },
          finishReason: "tool-calls",
          response: { id: "r", timestamp: new Date(), modelId: "m", messages },
        } as unknown as StepResult<ToolSet>,
        undefined,
        messages,
      );
      const rows = (docs: { message: MessageDoc["message"] }[]) =>
        docs.map((m) => ({
          role: m.message!.role,
          calls: (m.message!.content as { toolCallId: string }[]).map(
            (p) => p.toolCallId,
          ),
        }));
      expect(rows(recovered)).toEqual(rows(saved.messages));
      expect(rows(recovered).slice(1)).toEqual(
        calls.map((id) => ({ role: "tool", calls: [id] })),
      );
      expect(
        recovered.every((m) => convexValueSize(m.message) < MEBIBYTE),
      ).toBe(true);
    });
  });

  test("keeps a failed call's error text over a delta's size in file storage, and recovery saves it as a stored error", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      fetchFromStorage(ctx);
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        threadId,
        format: "UIMessageChunk",
      });
      await streamer.addParts([
        { type: "start" },
        { type: "start-step" },
        {
          type: "tool-input-available",
          toolCallId: "c",
          toolName: "t",
          input: {},
        },
        {
          type: "tool-output-error",
          toolCallId: "c",
          errorText: big(1_200_000),
        },
      ] as never[]);
      await streamer.finish();
      const chunks = await deltasOf(ctx, threadId, streamer.streamId!);
      const chunk = chunks.find((p) => p.type === "tool-output-error")!;
      const [stream] = (await ctx.runQuery(components.agent.streams.list, {
        threadId,
        statuses: ["finished"],
      })) as StreamMessage[];
      const recovered = projectPersistedUIMessageChunks(stream, chunks, {
        status: "failed",
      });
      const tool = recovered.find((m) => m.message.role === "tool")!;
      const [saved] = outputsOf([tool]) as { type: string; value: string }[];
      expect({
        streamed: chunk.errorText,
        type: chunk.providerMetadata?.convexAgent.storedType,
        saved: { type: saved.type, value: saved.value },
        stored: storedValueUrl(saved) !== undefined,
      }).toEqual({
        streamed: "",
        type: "error-text",
        saved: { type: "error-text", value: "" },
        stored: true,
      });
      const [loaded] = await loadStoredToolOutputs([tool]);
      expect(outputsOf([loaded])).toEqual([
        { type: "error-text", value: big(1_200_000) },
      ]);
    });
  });

  test("in the text stream format stores a tool-error part over a delta's size", async () => {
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
          type: "tool-error",
          toolCallId: "c",
          toolName: "t",
          input: {},
          error: big(1_200_000),
        },
      ]);
      await streamer.finish();
      const [part] = await deltasOf(ctx, threadId, streamer.streamId!);
      expect({
        error: part.error,
        type: part.providerMetadata?.convexAgent.storedType,
      }).toEqual({ error: "", type: "error-text" });
    });
  });

  test("recovers a small final result, not the stored preliminary one before it", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        threadId,
        format: "UIMessageChunk",
      });
      await streamer.addParts([
        { type: "start" },
        { type: "start-step" },
        {
          type: "tool-input-available",
          toolCallId: "c",
          toolName: "t",
          input: {},
        },
        {
          type: "tool-output-available",
          toolCallId: "c",
          output: big(),
          preliminary: true,
        },
        { type: "tool-output-available", toolCallId: "c", output: "final" },
      ] as never[]);
      await streamer.finish();
      const chunks = await deltasOf(ctx, threadId, streamer.streamId!);
      const [stream] = (await ctx.runQuery(components.agent.streams.list, {
        threadId,
        statuses: ["finished"],
      })) as StreamMessage[];
      const recovered = projectPersistedUIMessageChunks(stream, chunks, {
        status: "failed",
      });
      expect({
        preliminary: chunks
          .filter((p) => p.type === "tool-output-available")
          .map((p) => p.providerMetadata?.convexAgent.storedType),
        saved: outputsOf(recovered),
      }).toEqual({
        preliminary: ["text", undefined],
        saved: [{ type: "text", value: "final" }],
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
