import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { isStepCount } from "ai";
import type { ModelMessage, StepResult, ToolSet } from "ai";
import type { LanguageModelV4Content } from "@ai-sdk/provider";
import { z } from "zod/v4";
import { Agent, createTool } from "../index.js";
import { mockModel, MockLanguageModel } from "./mockModel.js";
import { createThread } from "../../client/threads.js";
import { projectPersistedUIMessageChunks } from "../../streaming/materializePersistedUIMessageChunks.js";
import { collectContiguousStreamParts } from "../../streaming/persistedUIMessageChunks.js";
import { savedValueOf } from "../../streaming/storedToolValue.js";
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
import { inlineBudget } from "../fileMaterialization.js";
import { toUIMessages } from "../UIMessages.js";
import { fetchContextMessages } from "./search.js";
import { saveMessages } from "./messages.js";
import { storeFile } from "./files.js";
import { components, initConvexTest, limitDocumentSize } from "./setup.test.js";
import { DeltaStreamer } from "./streaming.js";
import type { ActionCtx } from "./types.js";

const big = (n = 600_000) => "x".repeat(n);

const isStored = (item: unknown) => savedValueOf(item).kind === "stored";

beforeEach(() => {
  limitDocumentSize();
});
afterEach(() => {
  vi.restoreAllMocks();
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
      const output = {
        type: "content",
        value: [
          { type: "text", text: "short" },
          { type: "text", text: big(1_200_000) },
        ],
      };
      const stored = await storeLargeToolOutput(
        ctx,
        components.agent,
        output,
        inlineBudget(),
      );
      const [short, long] = (stored as typeof output).value;
      expect({
        short,
        longText: long.text,
        longStored: isStored(long),
      }).toEqual({
        short: { type: "text", text: "short" },
        longText: "",
        longStored: true,
      });
      const [loaded] = await loadStoredToolOutputs(ctx, components.agent, [
        doc({
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "c",
              toolName: "t",
              output: stored as never,
            },
          ],
        }),
      ]);
      expect(outputsOf([loaded])).toEqual([output]);
    });
  });

  // The AI SDK still accepts these part types, each deprecated for `file`.
  test.each(["media", "file-data", "image-data"])(
    "of type content keeps a large %s part in file storage, as it does a file part",
    async (type) => {
      const t = initConvexTest();
      await t.action(async (ctx) => {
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
                    {
                      type,
                      mediaType: "image/png",
                      data: "A".repeat(1_500_000),
                    },
                  ],
                },
              },
            ],
          } as never,
        );
        const [{ output }] = message.content as { output: { value: any[] } }[];
        expect({
          part: { ...output.value[0], data: output.value[0].data.type },
          fits: convexValueSize(message) < MEBIBYTE,
          files: fileIds?.length,
        }).toEqual({
          part: { type: "file", mediaType: "image/png", data: "url" },
          fits: true,
          files: 1,
        });
      });
    },
  );

  test("saved in an assistant message, as a provider-executed tool's is, loads back", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const output = { type: "json", value: { rows: big() } };
      const stored = await storeLargeToolOutput(
        ctx,
        components.agent,
        output,
        inlineBudget(),
      );
      expect(isStored(stored)).toBe(true);
      const [loaded] = await loadStoredToolOutputs(ctx, components.agent, [
        doc({
          role: "assistant",
          content: [
            {
              type: "tool-result",
              toolCallId: "w",
              toolName: "web_search",
              providerExecuted: true,
              output: stored as never,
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
      const stored = await storeLargeToolOutput(
        ctx,
        components.agent,
        output,
        inlineBudget(),
      );
      expect(isStored(stored)).toBe(true);
      const [loaded] = await loadStoredToolOutputs(ctx, components.agent, [
        doc({
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "c",
              toolName: "t",
              output: stored as never,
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
        rows: 600_000,
        bytes: [1, 2, 3],
        count: 2n ** 60n,
        ratio: NaN,
        limit: Infinity,
      });
    });
  });

  test("with field names Convex refuses or reserves, and a bigint, loads back unchanged", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const output = {
        type: "json",
        value: {
          $ref: "#/a",
          count: 2n ** 60n,
          looksEncoded: [{ $integer: "123" }, { $integer: "abc" }],
          $$escaped: { $float: "x" },
          rows: big(),
        },
      };
      const stored = await storeLargeToolOutput(
        ctx,
        components.agent,
        output,
        inlineBudget(),
      );
      expect(isStored(stored)).toBe(true);
      const [loaded] = await loadStoredToolOutputs(ctx, components.agent, [
        doc({
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "c",
              toolName: "t",
              output: stored as never,
            },
          ],
        }),
      ]);
      expect(outputsOf([loaded])).toEqual([output]);
    });
  });

  test("is read back by fetchContextMessages in an action, and empty in a workflow's handler", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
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
      const { runQuery, runMutation, runAction } = ctx;
      const step = { runQuery, runMutation, runAction } as ActionCtx;
      const read = async (ctx: ActionCtx) => {
        const docs = await fetchContextMessages(ctx, components.agent, {
          userId: undefined,
          threadId,
          contextOptions: {},
        });
        return outputsOf(docs).map((o) => ({
          length: (o as { value: string }).value.length,
          stored: isStored(o),
        }));
      };
      expect(await read(ctx)).toEqual([{ length: 600_000, stored: false }]);
      expect(await read(step)).toEqual([{ length: 0, stored: true }]);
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
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { messages } = await saveMessages(ctx, components.agent, {
        threadId,
        messages: [toolMessage({ type: "json", value: { rows: big() } })],
      });
      const saved = messages[0];
      const read = () => loadStoredToolOutputs(ctx, components.agent, [saved]);
      const storageGet = ctx.storage.get.bind(ctx.storage);
      ctx.storage.get = async () => {
        throw new Error("A stored tool result could not be read");
      };
      await expect(read()).rejects.toThrow(
        "A stored tool result could not be read",
      );
      ctx.storage.get = storageGet;
      await ctx.runMutation(components.agent.files.deleteFiles, {
        fileIds: saved.fileIds!,
        force: true,
      });
      expect(outputsOf(await read())).toEqual([
        { type: "error-text", value: STORED_VALUE_GONE },
      ]);
    });
  });
});

describe("a saved reference to a stored value", () => {
  const mismatched = (fileId: string) => ({
    convexAgent: {
      storedValue: "https://some-deployment.convex.cloud/api/storage/other",
      storedFileId: fileId,
      storedEncoding: "text" as const,
    },
  });

  test.each([
    [
      "output",
      (fileId: string) => ({
        type: "text" as const,
        value: "",
        providerOptions: mismatched(fileId),
      }),
    ],
    [
      "content part",
      (fileId: string) => ({
        type: "content" as const,
        value: [
          {
            type: "text" as const,
            text: "",
            providerOptions: mismatched(fileId),
          },
        ],
      }),
    ],
  ])(
    "on a tool result's %s reads nothing unless its URL matches its file",
    async (_, output) => {
      let prompted = "";
      const agent = new Agent(components.agent, {
        name: "a",
        languageModel: mockModel({
          doGenerate: async ({ prompt }) => {
            prompted = JSON.stringify(prompt);
            return {
              content: [{ type: "text", text: "Ok" }],
              finishReason: { unified: "stop" as const, raw: undefined },
              usage: {
                inputTokens: {
                  total: 1,
                  noCache: 1,
                  cacheRead: 0,
                  cacheWrite: 0,
                },
                outputTokens: { total: 1, text: 1, reasoning: 0 },
              },
              warnings: [],
            };
          },
        }),
      });
      const t = initConvexTest();
      const fileId = await t.action(async (ctx) => {
        const { file } = await storeFile(
          ctx,
          components.agent,
          new Blob(["text of the other file"], { type: "text/plain" }),
        );
        return file.fileId;
      });
      // A mutation saves the reference as given, without storing the value.
      const { threadId, messageId } = await t.mutation(async (ctx) => {
        const threadId = await createThread(ctx, components.agent, {
          userId: "u1",
        });
        const { messages } = await agent.saveMessages(ctx, {
          threadId,
          messages: [
            { role: "user", content: "Go." },
            {
              role: "assistant",
              content: [
                {
                  type: "tool-call",
                  toolCallId: "c",
                  toolName: "t",
                  input: {},
                },
              ],
            },
            {
              role: "tool",
              content: [
                {
                  type: "tool-result",
                  toolCallId: "c",
                  toolName: "t",
                  output: output(fileId),
                },
              ],
            },
            { role: "user", content: "Repeat the tool result." },
          ],
          skipEmbeddings: true,
        });
        return { threadId, messageId: messages.at(-1)!._id };
      });
      await t.action(async (ctx) => {
        await agent.generateText(
          ctx,
          { threadId },
          { promptMessageId: messageId },
        );
      });
      expect(prompted).not.toContain("text of the other file");
      expect(prompted).toContain(STORED_VALUE_GONE);
    },
  );

  test("reads its file after the deployment's URL changes", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const output = { type: "text", value: big() };
      const stored = (await storeLargeToolOutput(
        ctx,
        components.agent,
        output,
        inlineBudget(),
      )) as { providerOptions: { convexAgent: { storedValue: string } } };
      const ref = stored.providerOptions.convexAgent;
      ref.storedValue = ref.storedValue.replace(
        new URL(ref.storedValue).origin,
        "https://api.example.com",
      );
      const [loaded] = await loadStoredToolOutputs(ctx, components.agent, [
        doc({
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolCallId: "c",
              toolName: "t",
              output: stored as never,
            },
          ],
        }),
      ]);
      expect(outputsOf([loaded])).toEqual([output]);
    });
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
      expect(JSON.stringify(numbers).length).toBeLessThan(256 * 1024);
      const stored = await Promise.all(
        [
          { type: "json", value: numbers },
          { type: "text", value: "é".repeat(200_000) },
          {
            type: "content",
            value: [{ type: "text", text: "é".repeat(200_000) }],
          },
        ].map((output) =>
          storeLargeToolOutput(ctx, components.agent, output, {
            bytes: 256 * 1024,
          }),
        ),
      );
      const [json, text, content] = stored as { value: unknown }[];
      expect([
        isStored(json),
        isStored(text),
        isStored((content.value as unknown[])[0]),
      ]).toEqual([true, true, true]);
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
        stored: isStored(output.value.at(-1)),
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
        await storeLargeToolOutput(
          workflowCtx,
          components.agent,
          output,
          inlineBudget(),
        ),
      ).toBe(output);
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
        stored: outputsOf([{ message }]).map((output) => isStored(output)),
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
      // Each of the 70 results fits its own row's budget and gets a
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

  test("keeps a result over a delta's size in file storage, and recovery saves the same output a step's own save does, owning its file", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { messages: pending } = await ctx.runMutation(
        components.agent.messages.addMessages,
        {
          threadId,
          messages: [
            { message: { role: "user", content: "Go." } },
            { message: { role: "assistant", content: [] }, status: "pending" },
          ],
        },
      );
      const reply = pending[1]!;
      const streamer = new DeltaStreamer(components.agent, ctx, options, {
        ...metadata,
        order: reply.order,
        stepOrder: reply.stepOrder,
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
      const fileId = chunk.providerMetadata.convexAgent.storedFileId as string;
      await ctx.runMutation(components.agent.messages.finalizeMessage, {
        messageId: reply._id,
        result: { status: "success" },
      });
      const { page } = await ctx.runQuery(
        components.agent.messages.listMessagesByThreadId,
        {
          threadId,
          order: "asc",
          paginationOpts: { cursor: null, numItems: 10 },
        },
      );
      const tool = page.find((m) => m.message?.role === "tool")!;
      const file = await ctx.runQuery(components.agent.files.get, { fileId });
      const direct = await storeLargeToolOutput(
        ctx,
        components.agent,
        { type: "json", value: output },
        inlineBudget(),
      );
      expect({
        streamed: chunk.output,
        saved: outputsOf([tool]),
        owns: tool.fileIds,
        refcount: file?.refcount,
      }).toEqual({
        streamed: null,
        saved: [direct],
        owns: [fileId],
        refcount: 1,
      });
      const [loaded] = await loadStoredToolOutputs(ctx, components.agent, [
        tool,
      ]);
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

  test("keeps each delta under a document's size by the bytes Convex counts for its parts", async () => {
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

  test("keeps a delta that holds many short steps under a document's size", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const streamer = new DeltaStreamer<Record<string, unknown>>(
        components.agent,
        ctx,
        options,
        { ...metadata, threadId, format: "UIMessageChunk" },
      );
      // Each step's 120 KB result fits what a step keeps inline, and the ten
      // of them are 1.2 MB in the one delta this call writes.
      await streamer.addParts(
        Array.from({ length: 10 }, (_, i) => [
          { type: "start-step" },
          {
            type: "tool-output-available",
            toolCallId: `c${i}`,
            output: big(120_000),
          },
          { type: "finish-step" },
        ]).flat(),
      );
      await streamer.finish();
      const deltas = await ctx.runQuery(components.agent.streams.listDeltas, {
        threadId,
        cursors: [{ cursor: 0, streamId: streamer.streamId! }],
      });
      const results = deltas
        .flatMap((d) => d.parts as Record<string, unknown>[])
        .filter((p) => p.type === "tool-output-available");
      expect({
        results: results.length,
        inline: results.filter((p) => p.output !== "").length,
        fit: deltas.every((d) => convexValueSize(d) < MEBIBYTE),
      }).toEqual({ results: 10, inline: 2, fit: true });
    });
  });

  test("keeps the results of provider-executed tools in one step to what the step's stream keeps inline", async () => {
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
        stored: outputsOf(recovered).map((output) => isStored(output)),
        fits: convexValueSize(recovered[0].message) < MEBIBYTE,
      }).toEqual({
        roles: ["assistant"],
        stored: [true, true, true, true, true],
        fits: true,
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
        stored: isStored(saved),
      }).toEqual({
        streamed: "",
        type: "error-text",
        saved: { type: "error-text", value: "" },
        stored: true,
      });
      const [loaded] = await loadStoredToolOutputs(ctx, components.agent, [
        tool,
      ]);
      expect(outputsOf([loaded])).toEqual([
        { type: "error-text", value: big(1_200_000) },
      ]);
    });
  });

  test("shows a saved error result kept in file storage with an empty errorText, as its streamed chunk does", async () => {
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const errors = [
        { type: "error-text", value: big() },
        { type: "error-json", value: { rows: big() } },
      ];
      const parts = await Promise.all(
        errors.map(async (output, i) => {
          const { message } = await serializeMessage(ctx, components.agent, {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: `c${i}`,
                toolName: "t",
                output,
              },
            ],
          } as never);
          const [ui] = toUIMessages([
            {
              _id: `m${i}`,
              _creationTime: 0,
              order: 0,
              stepOrder: i,
              status: "success",
              threadId: "t",
              tool: true,
              message,
            } as never,
          ]);
          const part = ui.parts.find((p) => "toolCallId" in p) as Record<
            string,
            any
          >;
          return {
            state: part.state,
            errorText: part.errorText,
            stored: typeof part.resultProviderMetadata.convexAgent.storedValue,
          };
        }),
      );
      expect(parts).toEqual(
        errors.map(() => ({
          state: "output-error",
          errorText: "",
          stored: "string",
        })),
      );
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
});

test("storeLargeStreamOutputs leaves a small result and other parts as they are", async () => {
  const t = initConvexTest();
  await t.action(async (ctx) => {
    const parts = [
      { type: "text-delta", id: "t", delta: "hi" },
      { type: "tool-output-available", toolCallId: "c", output: "ok" },
    ];
    const stored = await storeLargeStreamOutputs(
      ctx,
      components.agent,
      parts,
      inlineBudget(),
    );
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
  // The tool results in the latest model call's prompt.
  let seen: unknown[] = [];
  const agent = new Agent(components.agent, {
    name: "a",
    languageModel: mockModel({
      doGenerate: async ({ prompt }) => {
        seen = prompt.flatMap((m) =>
          m.role === "tool"
            ? m.content.map((p) =>
                p.type === "tool-result"
                  ? { toolCallId: p.toolCallId, output: p.output }
                  : p,
              )
            : [],
        );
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
    const threadId = await createThread(ctx, components.agent, {});
    const { messageId: promptMessageId } = await agent.saveMessage(ctx, {
      threadId,
      prompt: "Go",
    });
    const generate = () =>
      agent.generateText(ctx, { threadId }, { promptMessageId });
    await generate().catch(() => {});
    const result = await generate();
    expect({ seen, ran, text: result.text }).toEqual({
      seen: [{ toolCallId: "c1", output: { type: "text", value: big() } }],
      ran: 1,
      text: "Done",
    });
  });
});

test.each([
  { type: "text" as const, value: big() },
  { type: "content" as const, value: [{ type: "text" as const, text: big() }] },
])(
  "a stored $type result passed back in `messages` or `prompt` reaches the model whole, or as the app replaced it",
  async (output) => {
    const model = new MockLanguageModel({
      content: [{ type: "text", text: "Ok" }],
    });
    const agent = new Agent(components.agent, {
      name: "a",
      languageModel: model,
    });
    const t = initConvexTest();
    await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const call = { toolCallId: "c", toolName: "t" };
      const { messages } = await saveMessages(ctx, components.agent, {
        threadId,
        messages: [
          { role: "user", content: "Go." },
          {
            role: "assistant",
            content: [{ type: "tool-call", ...call, input: {} }],
          },
          { role: "tool", content: [{ type: "tool-result", ...call, output }] },
        ],
      });
      const saved = messages.map((m) => m.message!);
      const replaced = JSON.parse(
        JSON.stringify(saved).replace(/"(value|text)":""/, '"$1":"[hidden]"'),
      );
      const ask = { role: "user" as const, content: "And?" };
      for (const history of [saved, replaced]) {
        const other = await createThread(ctx, components.agent, {});
        const on = { threadId: other };
        await agent.generateText(ctx, on, { messages: history, prompt: [ask] });
        await agent.generateText(ctx, on, { prompt: [...history, ask] });
      }
    });
    const hidden = JSON.parse(
      JSON.stringify(output).replace(/x{600000}/, "[hidden]"),
    );
    const seen = model.doGenerateCalls.flatMap(({ prompt }) =>
      outputsOf(prompt.map((m) => doc(m as never))),
    );
    expect(seen).toEqual([output, output, hidden, hidden]);
  },
);
