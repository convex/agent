import { describe, expect, test } from "vitest";
import type { LanguageModelV4Content } from "@ai-sdk/provider";
import {
  dynamicTool,
  generateText,
  readUIMessageStream,
  stepCountIs,
  tool,
  type ToolSet,
  type UIMessage as AIUIMessage,
} from "ai";
import { z } from "zod/v4";
import {
  Agent,
  createThread,
  createTool,
  fromUIMessages,
  listUIMessages,
  toUIMessages,
} from "../index.js";
import { projectPersistedUIMessageChunks } from "../../streaming/materializePersistedUIMessageChunks.js";
import type { MessageDoc } from "../../validators.js";
import { mockModel } from "./mockModel.js";
import { components, initConvexTest } from "./setup.test.js";

type T = ReturnType<typeof initConvexTest>;

const city = z.object({ city: z.string() });
const tools = {
  weather: createTool({
    title: "Weather",
    metadata: { source: "mcp-weather" },
    inputSchema: city,
    execute: async () => "sunny",
  }),
  plain: createTool({ inputSchema: city, execute: async () => "plain" }),
  lookup: dynamicTool({
    title: "Lookup",
    metadata: { source: "mcp-lookup" },
    inputSchema: city,
    execute: async () => "found",
  }),
  web_search: tool({
    type: "provider",
    id: "test.web_search",
    args: {},
    isProviderExecuted: true,
    title: "Web search",
    metadata: { source: "provider" },
    inputSchema: city,
  }),
  ask: tool({ type: "dynamic", title: "Ask", inputSchema: city }),
} satisfies ToolSet;

const call = (toolCallId: string, toolName: string) =>
  ({
    type: "tool-call",
    toolCallId,
    toolName,
    input: JSON.stringify({ city: "Paris" }),
  }) satisfies LanguageModelV4Content;

const providerResult = (toolCallId: string, toolName: string) =>
  ({
    type: "tool-result",
    toolCallId,
    toolName,
    result: { hits: 1 },
  }) satisfies LanguageModelV4Content;

async function stream(t: T, steps: LanguageModelV4Content[][]) {
  return t.action(async (ctx) => {
    const threadId = await createThread(ctx, components.agent, {});
    const agent = new Agent(components.agent, {
      name: "details",
      tools,
      stopWhen: stepCountIs(3),
      languageModel: mockModel({ contentSteps: steps }),
    });
    const result = await agent.streamText(
      ctx,
      { threadId },
      { prompt: "Weather in Paris?" },
    );
    let streamed: AIUIMessage | undefined;
    for await (const message of readUIMessageStream({
      stream: result.toUIMessageStream(),
    })) {
      streamed = message;
    }
    return { threadId, streamed: toolParts(streamed!.parts) };
  });
}

async function listed(t: T, threadId: string, numItems = 20) {
  const pages: ReturnType<typeof toolParts>[] = [];
  let cursor: string | null = null;
  for (;;) {
    const result = await t.run((ctx) =>
      listUIMessages(ctx, components.agent, {
        threadId,
        paginationOpts: { cursor, numItems },
      }),
    );
    pages.push(toolParts(result.page.flatMap((message) => message.parts)));
    if (result.isDone) return pages;
    cursor = result.continueCursor;
  }
}

function toolParts(
  parts: readonly unknown[],
): Record<string, Record<string, unknown>> {
  return Object.fromEntries(
    (parts as Record<string, unknown>[])
      .filter((part) => typeof part.toolCallId === "string")
      .map((part) => [
        part.toolCallId,
        Object.fromEntries(
          ["type", "toolName", "state", "title", "toolMetadata"]
            .filter((key) => key in part)
            .map((key) => [key, part[key]]),
        ),
      ]),
  );
}

/** The UI messages of a stream stopped mid-step, read back from its chunks. */
function recovered(
  chunks: Parameters<typeof projectPersistedUIMessageChunks>[1],
) {
  const docs = projectPersistedUIMessageChunks(
    {
      streamId: "stream-1",
      status: "aborted",
      format: "UIMessageChunk",
      order: 0,
      stepOrder: 0,
    },
    chunks,
    { status: "failed", error: "aborted" },
  );
  return toUIMessages(
    docs.map(
      (doc, i) =>
        ({
          ...doc,
          _id: `msg-${i}`,
          _creationTime: 0,
          order: 0,
          stepOrder: i,
          threadId: "thread",
          tool: true,
        }) as MessageDoc,
    ),
  );
}

function providerMetadataOf(messages: { parts: readonly unknown[] }[]) {
  return messages
    .flatMap(({ parts }) => parts as Record<string, unknown>[])
    .flatMap((part) =>
      ["providerMetadata", "callProviderMetadata", "resultProviderMetadata"]
        .filter((key) => part[key] !== undefined)
        .map((key) => ({ [key]: part[key] })),
    );
}

describe("tool part details after reload", () => {
  test("a reloaded tool part matches the streamed one", async () => {
    const t = initConvexTest();
    const { threadId, streamed } = await stream(t, [
      [
        call("c-weather", "weather"),
        call("c-plain", "plain"),
        call("c-lookup", "lookup"),
        call("c-search", "web_search"),
        providerResult("c-search", "web_search"),
        {
          ...call("c-remote", "remote_mcp"),
          providerExecuted: true,
          dynamic: true,
        },
        { ...providerResult("c-remote", "remote_mcp"), dynamic: true },
      ],
      [{ type: "text", text: "It is sunny." }],
    ]);
    expect(streamed).toMatchObject({
      "c-weather": { type: "tool-weather", title: "Weather" },
      "c-plain": { type: "tool-plain", state: "output-available" },
      "c-lookup": { type: "dynamic-tool", toolName: "lookup", title: "Lookup" },
      "c-remote": { type: "dynamic-tool", toolName: "remote_mcp" },
    });
    const [reloaded] = await listed(t, threadId);
    expect(reloaded).toStrictEqual(streamed);
  });

  test("a dynamic tool's result on a later page reloads as the same part", async () => {
    const t = initConvexTest();
    const { threadId } = await stream(t, [
      [call("c-lookup", "lookup")],
      [{ type: "text", text: "Found it." }],
    ]);
    const pages = await listed(t, threadId, 1);
    const parts = pages.flatMap((page) => Object.values(page));
    expect(
      parts.sort((a, b) => String(a.state).localeCompare(String(b.state))),
    ).toMatchObject([
      { type: "dynamic-tool", toolName: "lookup", state: "input-available" },
      { type: "dynamic-tool", toolName: "lookup", state: "output-available" },
    ]);
  });

  test("a dynamic client tool's output on a later page reloads as the same part", async () => {
    const t = initConvexTest();
    const { threadId } = await stream(t, [[call("c-ask", "ask")]]);
    await t.run((ctx) =>
      new Agent(components.agent, {
        name: "details",
        tools,
        languageModel: mockModel(),
      }).addToolOutput(ctx, {
        threadId,
        tool: "ask",
        toolCallId: "c-ask",
        output: "Paris",
      }),
    );
    const pages = await listed(t, threadId, 1);
    expect(pages.flatMap((page) => Object.values(page))).toContainEqual({
      type: "dynamic-tool",
      toolName: "ask",
      state: "output-available",
    });
  });

  test("an approved call's result reloads as the saved call's part", async () => {
    const t = initConvexTest();
    // The call is saved static, as a build before dynamic parts saved every
    // dynamic call, and the continuation's tool is dynamic.
    const pay = {
      inputSchema: city,
      needsApproval: true,
      execute: async () => "paid",
    };
    const agent = new Agent(components.agent, {
      name: "details",
      tools: { pay: createTool(pay) },
      languageModel: mockModel({
        contentSteps: [
          [call("c-pay", "pay")],
          [{ type: "text", text: "Paid." }],
        ],
      }),
    });
    const { threadId, approvalId } = await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const { content } = await agent.generateText(
        ctx,
        { threadId },
        { prompt: "Pay Paris" },
      );
      const request = content.find(
        (part) => part.type === "tool-approval-request",
      );
      return { threadId, approvalId: request!.approvalId };
    });
    const { messageId } = await t.run((ctx) =>
      agent.approveToolCall(ctx, { threadId, approvalId }),
    );
    await t.action(async (ctx) => {
      await agent.generateText(
        ctx,
        { threadId },
        { promptMessageId: messageId, tools: { pay: dynamicTool(pay) } },
      );
    });
    const pages = await listed(t, threadId, 1);
    // The decision's page names it only by its approval id.
    expect(pages.flatMap((page) => Object.values(page))).toStrictEqual([
      { type: "dynamic-tool", toolName: "", state: "approval-responded" },
      { type: "tool-pay", state: "output-available" },
      { type: "tool-pay", state: "approval-requested" },
    ]);
  });

  test("a saved step's tool part is the step's, not the agent's same-named tool", async () => {
    const t = initConvexTest();
    const threadId = await t.action(async (ctx) => {
      const threadId = await createThread(ctx, components.agent, {});
      const agent = new Agent(components.agent, {
        name: "details",
        tools: { lookup: tools.plain },
        languageModel: mockModel(),
      });
      const { messageId: promptMessageId } = await agent.saveMessage(ctx, {
        threadId,
        prompt: "Find Paris",
        skipEmbeddings: true,
      });
      const { steps } = await generateText({
        model: mockModel({ contentSteps: [[call("c-lookup", "lookup")]] }),
        tools: { lookup: tools.lookup },
        prompt: "Find Paris",
      });
      await agent.saveStep(ctx, { threadId, promptMessageId, step: steps[0] });
      return threadId;
    });
    const [reloaded] = await listed(t, threadId);
    expect(reloaded["c-lookup"]).toStrictEqual({
      type: "dynamic-tool",
      toolName: "lookup",
      state: "output-available",
      title: "Lookup",
      toolMetadata: { source: "mcp-lookup" },
    });
  });

  test("a recovered stream keeps the tool part's details", () => {
    const [message] = recovered([
      {
        type: "tool-input-available",
        toolCallId: "c-lookup",
        toolName: "lookup",
        input: { city: "Paris" },
        dynamic: true,
        title: "Lookup",
        toolMetadata: { source: "mcp-lookup" },
      },
    ]);
    expect(toolParts(message.parts)).toStrictEqual({
      "c-lookup": {
        type: "dynamic-tool",
        toolName: "lookup",
        state: "input-available",
        title: "Lookup",
        toolMetadata: { source: "mcp-lookup" },
      },
    });
  });

  test("a stopped step's static call stays static next to a dynamic one", async () => {
    const reloaded = recovered([
      {
        type: "tool-input-available",
        toolCallId: "c-lookup",
        toolName: "lookup",
        input: { city: "Paris" },
        dynamic: true,
        title: "Lookup",
      },
      {
        type: "tool-input-available",
        toolCallId: "c-weather",
        toolName: "weather",
        input: { city: "Paris" },
        title: "Weather",
      },
      { type: "tool-output-available", toolCallId: "c-weather", output: "sun" },
    ]);
    expect(providerMetadataOf(reloaded)).toStrictEqual([]);
    const saved = toUIMessages(
      await fromUIMessages(reloaded, { threadId: "thread" }),
    );
    expect(
      Object.values(toolParts(saved.flatMap(({ parts }) => parts))).map(
        ({ type }) => type,
      ),
    ).toStrictEqual(["dynamic-tool", "tool-weather"]);
  });

  test("a stopped step's tool input with a $ref key shows no internal metadata", () => {
    const reloaded = recovered([
      {
        type: "tool-input-available",
        toolCallId: "c-weather",
        toolName: "weather",
        input: { $ref: "#/$defs/city" },
      },
    ]);
    expect(reloaded.flatMap(({ parts }) => parts)).toContainEqual(
      expect.objectContaining({
        type: "tool-weather",
        input: { $ref: "#/$defs/city" },
      }),
    );
    expect(providerMetadataOf(reloaded)).toStrictEqual([]);
  });

  test("a tool part saved from a UI message reloads as the same part", async () => {
    const docs = await fromUIMessages(
      [
        {
          id: "ui-1",
          key: "thread-0-0",
          order: 0,
          stepOrder: 0,
          status: "success",
          role: "assistant",
          text: "",
          _creationTime: 0,
          parts: [
            {
              type: "dynamic-tool",
              toolName: "lookup",
              toolCallId: "c-lookup",
              state: "output-available",
              input: { city: "Paris" },
              output: "found",
              title: "Lookup",
              toolMetadata: { source: "mcp-lookup" },
            },
          ],
        },
      ],
      { threadId: "thread" },
    );
    const [message] = toUIMessages(docs);
    expect(toolParts(message.parts)).toStrictEqual({
      "c-lookup": {
        type: "dynamic-tool",
        toolName: "lookup",
        state: "output-available",
        title: "Lookup",
        toolMetadata: { source: "mcp-lookup" },
      },
    });
  });
});
