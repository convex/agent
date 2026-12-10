import { expect, test } from "vitest";
import { v } from "convex/values";
import { paginationOptsValidator } from "convex/server";
import { dynamicTool, stepCountIs, tool } from "ai";
import { z } from "zod/v4";
import {
  Agent,
  createThread,
  createTool,
  deriveUIMessagesFromDeltas,
  fromUIMessages,
  listMessages,
  listUIMessages,
  saveMessages,
  toUIMessages,
} from "../index.js";
import { toModelMessage } from "../mapping.js";
import { decodeUIMessageToolJson } from "../UIMessages.js";
import { app, components } from "./setup.test.js";
import { mockModel } from "./mockModel.js";

const schema = { $ref: "#/$defs/item" };
const paginationOpts = { cursor: null, numItems: 20 };
const callTool = (toolName: string) =>
  mockModel({
    contentSteps: [
      [
        {
          type: "tool-call",
          toolCallId: "call",
          toolName,
          input: JSON.stringify(schema),
        },
      ],
    ],
  });

// The schema drops the `$ref` key and rewrites `note`, so the approval keeps
// the model's input beside the call's.
const approvalAgent = new Agent(components.agent, {
  name: "approval-tool-json",
  languageModel: mockModel({
    contentSteps: [
      [
        {
          type: "tool-call",
          toolCallId: "call",
          toolName: "note",
          input: JSON.stringify({ ...schema, note: "rent" }),
        },
      ],
      [{ type: "text", text: "Noted." }],
    ],
  }),
  tools: {
    note: createTool({
      inputSchema: z.object({ note: z.string().transform((s) => `${s}!`) }),
      needsApproval: true,
      execute: async (_ctx, input) => input.note,
    }),
  },
});

// What @ai-sdk/mcp passes on from an MCP server's tool `_meta`.
const toolMetadata = { $ref: "#/$defs/item", 名前: "人口", limit: Infinity };
const metadataAgent = new Agent(components.agent, {
  name: "tool-metadata-json",
  languageModel: mockModel({
    contentSteps: [
      [
        {
          type: "tool-call",
          toolCallId: "call",
          toolName: "lookup",
          input: JSON.stringify({ city: "Paris" }),
        },
      ],
      [{ type: "text", text: "Found." }],
    ],
  }),
  tools: {
    lookup: dynamicTool({
      title: "Lookup",
      metadata: toolMetadata,
      inputSchema: z.object({ city: z.string() }),
      execute: async () => "found",
    }),
  },
  stopWhen: stepCountIs(2),
});

const { createTest, api } = app.defineModules({
  toolJson: {
    metadata: app.action({
      args: { threadId: v.string() },
      handler: async (ctx, { threadId }) => {
        const result = await metadataAgent.streamText(
          ctx,
          { threadId },
          { prompt: "Look up Paris" },
          { saveStreamDeltas: true },
        );
        await result.consumeStream();
      },
    }),
    approvalRequest: app.action({
      args: { threadId: v.string() },
      handler: async (ctx, { threadId }) => {
        const result = await approvalAgent.streamText(
          ctx,
          { threadId },
          { prompt: "Note the rent" },
          { saveStreamDeltas: true },
        );
        await result.consumeStream();
      },
    }),
    approve: app.mutation({
      args: { threadId: v.string(), approvalId: v.string() },
      handler: (ctx, args) => approvalAgent.approveToolCall(ctx, args),
    }),
    continueApproved: app.action({
      args: { threadId: v.string(), promptMessageId: v.string() },
      handler: async (ctx, { threadId, promptMessageId }) => {
        await approvalAgent.generateText(
          ctx,
          { threadId },
          { promptMessageId },
        );
      },
    }),
    list: app.query({
      args: { threadId: v.string(), paginationOpts: paginationOptsValidator },
      handler: (ctx, args) => listUIMessages(ctx, components.agent, args),
    }),
    generate: app.action({
      args: { threadId: v.string(), saveStreamDeltas: v.boolean() },
      handler: async (ctx, { threadId, saveStreamDeltas }) => {
        const agent = new Agent(components.agent, {
          name: "tool-json",
          languageModel: callTool("schema"),
          tools: {
            schema: createTool({
              inputSchema: z.record(z.string(), z.string()),
              execute: async () => schema,
            }),
          },
        });
        const result = await agent.streamText(
          ctx,
          { threadId },
          { prompt: "Read this schema" },
          { saveStreamDeltas },
        );
        await result.consumeStream();
      },
    }),
    clientTool: app.action({
      args: { threadId: v.string() },
      handler: async (ctx, { threadId }) => {
        const agent = new Agent(components.agent, {
          name: "client-tool-json",
          languageModel: callTool("pick"),
          tools: {
            pick: tool({ inputSchema: z.record(z.string(), z.string()) }),
          },
        });
        await agent.generateText(ctx, { threadId }, { prompt: "Pick one" });
        await ctx.runMutation(api.toolJson.addOutput, { threadId });
      },
    }),
    addOutput: app.mutation({
      args: { threadId: v.string() },
      handler: async (ctx, { threadId }) => {
        const agent = new Agent(components.agent, {
          name: "client-tool-json",
          languageModel: mockModel({}),
          tools: {
            pick: tool({ inputSchema: z.record(z.string(), z.string()) }),
          },
        });
        await agent.addToolOutput(ctx, {
          threadId,
          tool: "pick",
          toolCallId: "call",
          output: schema,
        });
      },
    }),
  },
});

async function storedToolParts(
  t: ReturnType<typeof createTest>,
  threadId: string,
) {
  const { page } = await t.run((ctx) =>
    listMessages(ctx, components.agent, {
      threadId,
      paginationOpts,
      excludeToolMessages: false,
    }),
  );
  return {
    page,
    parts: page.flatMap((doc): unknown[] => {
      const { content } = toModelMessage(doc.message!);
      return typeof content === "string" ? [] : content;
    }),
  };
}

const call = expect.objectContaining({ type: "tool-call", input: schema });
const result = expect.objectContaining({
  type: "tool-result",
  output: { type: "json", value: schema },
});

test("streams a tool result with a $ref key through deltas", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(api.toolJson.generate, { threadId, saveStreamDeltas: true });
  const streams = await t.query(components.agent.streams.list, {
    threadId,
    statuses: ["finished"],
  });
  const deltas = await t.query(components.agent.streams.listDeltas, {
    threadId,
    cursors: streams.map(({ streamId }) => ({ streamId, cursor: 0 })),
  });
  const messages = await deriveUIMessagesFromDeltas(threadId, streams, deltas);
  expect(messages.flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining({
      type: "tool-schema",
      input: schema,
      output: schema,
    }),
  );
});

test("saves a client tool output with a $ref key", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(api.toolJson.clientTool, { threadId });
  const { parts } = await storedToolParts(t, threadId);
  expect(parts).toEqual(expect.arrayContaining([call, result]));
});

test("reads tool JSON back parsed from toUIMessages and as text from listUIMessages", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(api.toolJson.generate, { threadId, saveStreamDeltas: false });
  const { page } = await storedToolParts(t, threadId);
  const tool = { type: "tool-schema", input: schema, output: schema };
  expect(toUIMessages(page).flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining(tool),
  );
  // A query can't return `$` keys, so it returns the text; useUIMessages
  // parses it.
  const ui = await t.query(api.toolJson.list, { threadId, paginationOpts });
  expect(ui.page.flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining({
      input: '{"$$ref":"#/$defs/item"}',
      output: '{"$$ref":"#/$defs/item"}',
      toolJson: { input: "convex", output: "convex" },
    }),
  );
});

test("reads a row saved before encoding as it is", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const text = JSON.stringify(schema);
  await t.mutation(components.agent.messages.addMessages, {
    threadId,
    messages: [
      {
        message: {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              toolName: "t",
              toolCallId: "c",
              input: text,
              args: text,
            },
          ],
        },
      },
      {
        message: {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolName: "t",
              toolCallId: "c",
              output: { type: "json", value: text },
            },
          ],
        },
      },
    ],
  });
  const { parts } = await storedToolParts(t, threadId);
  expect(parts).toEqual(
    expect.arrayContaining([
      expect.objectContaining({ type: "tool-call", input: text }),
      expect.objectContaining({ output: { type: "json", value: text } }),
    ]),
  );
});

test("reads tool JSON that 0.7.12-beta.0 saved as plain JSON text", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  const text = JSON.stringify(schema);
  await t.mutation(components.agent.messages.addMessages, {
    threadId,
    messages: [
      {
        message: {
          role: "assistant",
          content: [
            {
              type: "tool-call",
              toolName: "t",
              toolCallId: "c",
              input: text,
              args: text,
              providerOptions: {
                convexAgent: { toolJson: { input: true }, toolMetadata: text },
              },
            },
          ],
        },
      },
      {
        message: {
          role: "tool",
          content: [
            {
              type: "tool-result",
              toolName: "t",
              toolCallId: "c",
              output: {
                type: "json",
                value: text,
                providerOptions: { convexAgent: { toolJson: { value: true } } },
              },
            },
          ],
        },
      },
    ],
  });
  const { page, parts } = await storedToolParts(t, threadId);
  expect(parts).toEqual(expect.arrayContaining([call, result]));
  expect(toUIMessages(page).flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining({
      type: "tool-t",
      input: schema,
      output: schema,
      toolMetadata: schema,
    }),
  );
});

test("approves a call whose model input has a $ref key", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(api.toolJson.approvalRequest, { threadId });
  const inputSchemaInput = { ...schema, note: "rent" };

  const streams = await t.query(components.agent.streams.list, {
    threadId,
    statuses: ["finished"],
  });
  const deltas = await t.query(components.agent.streams.listDeltas, {
    threadId,
    cursors: streams.map(({ streamId }) => ({ streamId, cursor: 0 })),
  });
  const streamed = await deriveUIMessagesFromDeltas(threadId, streams, deltas);
  const approval = expect.objectContaining({ inputSchemaInput });
  expect(streamed.flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining({ type: "tool-note", approval }),
  );
  const { page, parts: requested } = await storedToolParts(t, threadId);
  expect(toUIMessages(page).flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining({ type: "tool-note", approval }),
  );
  const ui = await t.query(api.toolJson.list, { threadId, paginationOpts });
  expect(ui.page.flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining({
      approval: expect.objectContaining({
        inputSchemaInput: '{"$$ref":"#/$defs/item","note":"rent"}',
        toolJson: { inputSchemaInput: "convex" },
      }),
    }),
  );

  const { approvalId } = requested.find(
    (part) => (part as { type: string }).type === "tool-approval-request",
  ) as { approvalId: string };
  const { messageId } = await t.mutation(api.toolJson.approve, {
    threadId,
    approvalId,
  });
  await t.action(api.toolJson.continueApproved, {
    threadId,
    promptMessageId: messageId,
  });
  const { parts } = await storedToolParts(t, threadId);
  expect(parts).toContainEqual(
    expect.objectContaining({
      type: "tool-result",
      output: { type: "text", value: "rent!" },
    }),
  );
});

test("saves, streams and lists a tool whose metadata has a $ref key", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(api.toolJson.metadata, { threadId });
  const lookup = expect.objectContaining({
    type: "dynamic-tool",
    toolName: "lookup",
    state: "output-available",
    title: "Lookup",
    toolMetadata,
  });

  const streams = await t.query(components.agent.streams.list, {
    threadId,
    statuses: ["finished"],
  });
  const deltas = await t.query(components.agent.streams.listDeltas, {
    threadId,
    cursors: streams.map(({ streamId }) => ({ streamId, cursor: 0 })),
  });
  const streamed = await deriveUIMessagesFromDeltas(threadId, streams, deltas);
  expect(streamed.flatMap(({ parts }) => parts)).toContainEqual(lookup);

  const { page } = await storedToolParts(t, threadId);
  expect(toUIMessages(page).flatMap(({ parts }) => parts)).toContainEqual(
    lookup,
  );
  const ui = await t.query(api.toolJson.list, { threadId, paginationOpts });
  expect(
    ui.page.map(decodeUIMessageToolJson).flatMap(({ parts }) => parts),
  ).toContainEqual(lookup);
});

test("saves a listed UI message whose tool metadata has a $ref key", async () => {
  const t = createTest();
  const threadId = await t.run((ctx) =>
    createThread(ctx, components.agent, {}),
  );
  await t.action(api.toolJson.metadata, { threadId });
  const ui = await t.query(api.toolJson.list, { threadId, paginationOpts });
  const docs = await fromUIMessages(ui.page, { threadId });
  expect(docs.map(({ message }) => message?.content).flat()).toContainEqual(
    expect.objectContaining({ type: "tool-call", toolMetadata }),
  );

  const savedThreadId = await t.run(async (ctx) => {
    const savedThreadId = await createThread(ctx, components.agent, {});
    await saveMessages(ctx, components.agent, {
      threadId: savedThreadId,
      messages: docs.map(({ message }) => message!),
    });
    return savedThreadId;
  });
  const { page } = await storedToolParts(t, savedThreadId);
  expect(toUIMessages(page).flatMap(({ parts }) => parts)).toContainEqual(
    expect.objectContaining({ type: "dynamic-tool", toolMetadata }),
  );
});
