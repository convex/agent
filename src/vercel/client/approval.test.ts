import { describe, expect, test } from "vitest";
import { Agent, createTool } from "../index.js";
import { v } from "convex/values";
import { stepCountIs, type LanguageModelUsage } from "ai";
import { app, components } from "./setup.test.js";
import { z } from "zod/v4";
import { mockModel, type MockLanguageModel } from "./mockModel.js";
import type { UsageHandler } from "./types.js";

// Tool that always requires approval
const deleteFileTool = createTool({
  description: "Delete a file",
  inputSchema: z.object({ filename: z.string() }),
  needsApproval: () => true,
  execute: async (_ctx, input) => `Deleted: ${input.filename}`,
});

// Track usage handler calls to verify the full flow is exercised
const usageCalls: LanguageModelUsage[] = [];
const testUsageHandler: UsageHandler = async (_ctx, args) => {
  usageCalls.push(args.usage);
};

function getApprovalIdFromSavedMessages(
  savedMessages:
    | Array<{
        message?: { content: unknown };
      }>
    | undefined,
): string {
  const approvalRequest = savedMessages
    ?.flatMap((savedMessage) =>
      Array.isArray(savedMessage.message?.content)
        ? savedMessage.message.content
        : [],
    )
    .find((part) => {
      const maybeApproval = part as { type?: unknown };
      return maybeApproval.type === "tool-approval-request";
    }) as { approvalId?: unknown } | undefined;
  if (typeof approvalRequest?.approvalId !== "string") {
    throw new Error("No approval request found in saved messages");
  }
  return approvalRequest.approvalId;
}

// Second tool that also requires approval
const renameFileTool = createTool({
  description: "Rename a file",
  inputSchema: z.object({
    oldName: z.string(),
    newName: z.string(),
  }),
  needsApproval: () => true,
  execute: async (_ctx, input) =>
    `Renamed: ${input.oldName} → ${input.newName}`,
});

// Validation rewrites `note`, so validating the approved input again would
// rewrite it twice.
const wireTool = createTool({
  description: "Wire money",
  inputSchema: z.object({
    amount: z.number(),
    note: z.string().transform((s) => `NOTE:${s.trim().toUpperCase()}`),
    currency: z.string().default("USD"),
  }),
  needsApproval: true,
  execute: async (_ctx, input) => ({ wired: input }),
});

// --- Agents (separate mock model instances to avoid shared callIndex) ---

const approvalAgent = new Agent(components.agent, {
  name: "approval-test",
  instructions: "You delete files when asked.",
  tools: { deleteFile: deleteFileTool },
  languageModel: mockModel({
    contentSteps: [
      // Step 1: model makes a tool call (LanguageModelV3 uses `input` as JSON string)
      [
        {
          type: "tool-call",
          toolCallId: "tc-approve",
          toolName: "deleteFile",
          input: JSON.stringify({ filename: "test.txt" }),
        },
      ],
      // Step 2: after tool execution, model responds with text
      [{ type: "text", text: "Done! I deleted test.txt." }],
    ],
  }),
  stopWhen: stepCountIs(5),
  usageHandler: testUsageHandler,
});

const denialAgent = new Agent(components.agent, {
  name: "denial-test",
  instructions: "You delete files when asked.",
  tools: { deleteFile: deleteFileTool },
  languageModel: mockModel({
    contentSteps: [
      [
        {
          type: "tool-call",
          toolCallId: "tc-deny",
          toolName: "deleteFile",
          input: JSON.stringify({ filename: "secret.txt" }),
        },
      ],
      [{ type: "text", text: "OK, I won't delete that file." }],
    ],
  }),
  stopWhen: stepCountIs(5),
  usageHandler: testUsageHandler,
});

const transformAgent = new Agent(components.agent, {
  name: "transform-test",
  instructions: "You wire money when asked.",
  tools: { wire: wireTool },
  languageModel: mockModel({
    contentSteps: [
      [
        {
          type: "tool-call",
          toolCallId: "tc-wire",
          toolName: "wire",
          input: JSON.stringify({ amount: 7, note: "  rent  " }),
        },
      ],
      [{ type: "text", text: "Wired." }],
    ],
  }),
  stopWhen: stepCountIs(5),
});

// --- Test helpers ---

const testApproveFlow = app.action({
  args: { recentMessages: v.optional(v.number()) },
  handler: async (
    ctx,
    { recentMessages },
  ): Promise<{
    approvalId: string;
    firstText: string;
    secondText: string;
    firstSavedCount: number;
    secondSavedCount: number;
    totalThreadMessages: number;
    threadMessageRoles: (string | undefined)[];
    toolResults: unknown[];
    usageCallCount: number;
    lastUsage: LanguageModelUsage | undefined;
  }> => {
    const { thread } = await approvalAgent.createThread(ctx, { userId: "u1" });

    // Step 1: Generate text — model returns tool call, SDK sees needsApproval → stops
    const result1 = await thread.generateText({
      prompt: "Delete test.txt",
    });

    const approvalId = getApprovalIdFromSavedMessages(result1.savedMessages);

    // Step 2: Approve the tool call
    const { messageId } = await ctx.runMutation(
      api.approval.submitApprovalForApprovalAgent,
      { threadId: thread.threadId, approvalId },
    );

    // Step 3: Continue generation — SDK executes tool, model responds
    const result2 = await thread.generateText(
      { promptMessageId: messageId },
      { contextOptions: { recentMessages } },
    );

    // Verify thread has all messages persisted
    const allMessages = await approvalAgent.listMessages(ctx, {
      threadId: thread.threadId,
      paginationOpts: { cursor: null, numItems: 20 },
    });
    const toolResults = allMessages.page.flatMap((message) =>
      Array.isArray(message.message?.content)
        ? message.message.content.filter(
            (part) =>
              part.type === "tool-result" && part.toolCallId === "tc-approve",
          )
        : [],
    );

    return {
      approvalId,
      firstText: result1.text,
      secondText: result2.text,
      firstSavedCount: result1.savedMessages?.length ?? 0,
      secondSavedCount: result2.savedMessages?.length ?? 0,
      totalThreadMessages: allMessages.page.length,
      threadMessageRoles: allMessages.page.map((m) => m.message?.role),
      toolResults,
      usageCallCount: usageCalls.length,
      // Verify usage data includes detail fields.
      lastUsage: usageCalls.at(-1),
    };
  },
});

const testDenyFlow = app.action({
  args: {},
  handler: async (
    ctx,
  ): Promise<{
    approvalId: string;
    firstText: string;
    secondText: string;
    totalThreadMessages: number;
    threadMessageRoles: (string | undefined)[];
    usageCallCount: number;
    lastUsage: LanguageModelUsage | undefined;
  }> => {
    const { thread } = await denialAgent.createThread(ctx, { userId: "u2" });

    // Step 1: Generate — model returns tool call, approval requested
    const result1 = await thread.generateText({
      prompt: "Delete secret.txt",
    });

    const approvalId = getApprovalIdFromSavedMessages(result1.savedMessages);

    // Step 2: Deny the tool call
    const { messageId } = await ctx.runMutation(
      api.approval.submitDenialForDenialAgent,
      {
        threadId: thread.threadId,
        approvalId,
        reason: "This file is important",
      },
    );

    // Step 3: Continue generation — SDK creates execution-denied, model responds
    const result2 = await thread.generateText({
      promptMessageId: messageId,
    });

    // Verify thread state
    const allMessages = await denialAgent.listMessages(ctx, {
      threadId: thread.threadId,
      paginationOpts: { cursor: null, numItems: 20 },
    });

    return {
      approvalId,
      firstText: result1.text,
      secondText: result2.text,
      totalThreadMessages: allMessages.page.length,
      threadMessageRoles: allMessages.page.map((m) => m.message?.role),
      usageCallCount: usageCalls.length,
      lastUsage: usageCalls.at(-1),
    };
  },
});

const testApproveFlowWithInterveningMessage = app.action({
  args: {},
  handler: async (
    ctx,
  ): Promise<{
    secondText: string;
    approvalResponseOrder: number;
    approvalRequestId: string;
    approvalRequestOrder: number;
    interveningOrder: number;
  }> => {
    const { thread } = await approvalAgent.createThread(ctx, { userId: "u3" });

    const result1 = await thread.generateText({
      prompt: "Delete test.txt",
    });
    const approvalId = getApprovalIdFromSavedMessages(result1.savedMessages);

    const approvalRequest = (
      await approvalAgent.listMessages(ctx, {
        threadId: thread.threadId,
        paginationOpts: { cursor: null, numItems: 20 },
      })
    ).page.find((m) => {
      const content = m.message?.content;
      return (
        Array.isArray(content) &&
        content.some(
          (p) =>
            p.type === "tool-approval-request" && p.approvalId === approvalId,
        )
      );
    });
    if (!approvalRequest) {
      throw new Error("Approval request message not found");
    }

    const intervening = await approvalAgent.saveMessage(ctx, {
      threadId: thread.threadId,
      prompt: "Intervening user message",
      skipEmbeddings: true,
    });

    const { messageId } = await ctx.runMutation(
      api.approval.submitApprovalForApprovalAgent,
      { threadId: thread.threadId, approvalId },
    );

    const result2 = await thread.generateText({
      promptMessageId: messageId,
    });

    const allMessages = await approvalAgent.listMessages(ctx, {
      threadId: thread.threadId,
      paginationOpts: { cursor: null, numItems: 40 },
    });
    const approvalResponse = allMessages.page.find((m) => m._id === messageId);
    if (!approvalResponse) {
      throw new Error("Saved approval response message not found");
    }

    return {
      secondText: result2.text,
      approvalResponseOrder: approvalResponse.order,
      approvalRequestId: approvalRequest._id,
      approvalRequestOrder: approvalRequest.order,
      interveningOrder: intervening.message.order,
    };
  },
});

// Agent that calls two tools in one step, both needing approval
const multiToolAgent = new Agent(components.agent, {
  name: "multi-tool-test",
  instructions: "You manage files.",
  tools: { deleteFile: deleteFileTool, renameFile: renameFileTool },
  languageModel: mockModel({
    contentSteps: [
      // Step 1: model calls two tools at once
      [
        {
          type: "tool-call",
          toolCallId: "tc-multi-1",
          toolName: "deleteFile",
          input: JSON.stringify({ filename: "old.txt" }),
        },
        {
          type: "tool-call",
          toolCallId: "tc-multi-2",
          toolName: "renameFile",
          input: JSON.stringify({ oldName: "a.txt", newName: "b.txt" }),
        },
      ],
      // Step 2: after both tools execute, model responds
      [
        {
          type: "text",
          text: "Done! Deleted old.txt and renamed a.txt to b.txt.",
        },
      ],
    ],
  }),
  stopWhen: stepCountIs(5),
  usageHandler: testUsageHandler,
});

const testMultiToolApproveFlow = app.action({
  args: {},
  handler: async (
    ctx,
  ): Promise<{
    approvalCount: number;
    firstText: string;
    secondText: string;
    toolResultIds: string[];
  }> => {
    const { thread } = await multiToolAgent.createThread(ctx, {
      userId: "u-multi",
    });

    // Step 1: Generate — model calls two tools, both need approval
    const result1 = await thread.generateText({
      prompt: "Delete old.txt and rename a.txt to b.txt",
    });

    // Extract both approval IDs
    const approvalParts = result1.savedMessages
      ?.flatMap((m) =>
        Array.isArray(m.message?.content)
          ? (m.message.content as unknown[])
          : [],
      )
      .filter(
        (
          p,
        ): p is {
          type: "tool-approval-request";
          approvalId: string;
          toolCallId: string;
        } => (p as { type?: string }).type === "tool-approval-request",
      );

    if (!approvalParts || approvalParts.length !== 2) {
      throw new Error(
        `Expected 2 approval requests, got ${approvalParts?.length ?? 0}`,
      );
    }

    // Approve both tool calls
    const { messageId: _msgId1 } = await ctx.runMutation(
      api.approval.submitApprovalForMultiToolAgent,
      { threadId: thread.threadId, approvalId: approvalParts[0].approvalId },
    );
    const { messageId: msgId2 } = await ctx.runMutation(
      api.approval.submitApprovalForMultiToolAgent,
      { threadId: thread.threadId, approvalId: approvalParts[1].approvalId },
    );

    // Continue generation with the last approval message
    const result2 = await thread.generateText({
      promptMessageId: msgId2,
    });

    const allMessages = await multiToolAgent.listMessages(ctx, {
      threadId: thread.threadId,
      paginationOpts: { cursor: null, numItems: 40 },
    });

    return {
      approvalCount: approvalParts.length,
      firstText: result1.text,
      secondText: result2.text,
      toolResultIds: allMessages.page
        .flatMap((message) =>
          message.message?.role === "tool"
            ? message.message.content.flatMap((part) =>
                part.type === "tool-result" ? [part.toolCallId] : [],
              )
            : [],
        )
        .sort(),
    };
  },
});

const testTransformApproveFlow = app.action({
  args: {},
  handler: async (ctx): Promise<{ secondText: string; outputs: unknown[] }> => {
    const { thread } = await transformAgent.createThread(ctx, {
      userId: "u-transform",
    });
    const result1 = await thread.generateText({ prompt: "Wire 7 for rent" });
    const approvalId = getApprovalIdFromSavedMessages(result1.savedMessages);
    const { messageId } = await ctx.runMutation(
      api.approval.submitApprovalForTransformAgent,
      { threadId: thread.threadId, approvalId },
    );
    const result2 = await thread.generateText({ promptMessageId: messageId });
    const allMessages = await transformAgent.listMessages(ctx, {
      threadId: thread.threadId,
      paginationOpts: { cursor: null, numItems: 20 },
    });
    return {
      secondText: result2.text,
      outputs: allMessages.page.flatMap((message) =>
        message.message?.role === "tool"
          ? message.message.content.flatMap((part) =>
              part.type === "tool-result" ? [part.output] : [],
            )
          : [],
      ),
    };
  },
});

const submitApprovalForTransformAgent = app.mutation({
  args: { threadId: v.string(), approvalId: v.string() },
  handler: async (ctx, { threadId, approvalId }) => {
    return transformAgent.approveToolCall(ctx, { threadId, approvalId });
  },
});

const submitApprovalForMultiToolAgent = app.mutation({
  args: {
    threadId: v.string(),
    approvalId: v.string(),
  },
  handler: async (ctx, { threadId, approvalId }) => {
    return multiToolAgent.approveToolCall(ctx, { threadId, approvalId });
  },
});

const submitApprovalForApprovalAgent = app.mutation({
  args: {
    threadId: v.string(),
    approvalId: v.string(),
    reason: v.optional(v.string()),
  },
  handler: async (ctx, { threadId, approvalId, reason }) => {
    return approvalAgent.approveToolCall(ctx, { threadId, approvalId, reason });
  },
});

const submitDenialForDenialAgent = app.mutation({
  args: {
    threadId: v.string(),
    approvalId: v.string(),
    reason: v.optional(v.string()),
  },
  handler: async (ctx, { threadId, approvalId, reason }) => {
    return denialAgent.denyToolCall(ctx, { threadId, approvalId, reason });
  },
});

const deletedAgain: string[] = [];
const againModel = mockModel({
  contentSteps: [
    [
      {
        type: "tool-call",
        toolCallId: "tc-again",
        toolName: "deleteFile",
        input: JSON.stringify({ filename: "again.txt" }),
      },
    ],
    [{ type: "text", text: "Deleted it." }],
    [{ type: "text", text: "It is deleted." }],
  ],
}) as MockLanguageModel;
const againAgent = new Agent(components.agent, {
  name: "again-test",
  tools: {
    deleteFile: createTool({
      inputSchema: z.object({ filename: z.string() }),
      needsApproval: true,
      execute: async (_ctx, input) => {
        deletedAgain.push(input.filename);
        return `Deleted: ${input.filename}`;
      },
    }),
  },
  languageModel: againModel,
  stopWhen: stepCountIs(5),
});

const submitApprovalForAgainAgent = app.mutation({
  args: { threadId: v.string(), approvalId: v.string() },
  handler: async (ctx, { threadId, approvalId }) =>
    againAgent.approveToolCall(ctx, { threadId, approvalId }),
});

const testApproveAgain = app.action({
  args: {},
  handler: async (ctx): Promise<{ texts: string[]; lastRequest: unknown }> => {
    const { threadId } = await againAgent.createThread(ctx);
    const first = await againAgent.generateText(
      ctx,
      { threadId },
      { prompt: "Delete again.txt" },
    );
    const { messageId } = await ctx.runMutation(
      api.approval.submitApprovalForAgainAgent,
      {
        threadId,
        approvalId: getApprovalIdFromSavedMessages(first.savedMessages),
      },
    );
    const texts = [];
    for (let i = 0; i < 2; i++) {
      const { text } = await againAgent.generateText(
        ctx,
        { threadId },
        { promptMessageId: messageId },
      );
      texts.push(text);
    }
    return {
      texts,
      lastRequest: JSON.parse(
        JSON.stringify(againModel.doGenerateCalls.at(-1)!.prompt),
      ),
    };
  },
});

const { api, createTest } = app.defineModules({
  approval: {
    testApproveAgain,
    submitApprovalForAgainAgent,
    testApproveFlow,
    testDenyFlow,
    testApproveFlowWithInterveningMessage,
    testMultiToolApproveFlow,
    testTransformApproveFlow,
    submitApprovalForTransformAgent,
    submitApprovalForMultiToolAgent,
    submitApprovalForApprovalAgent,
    submitDenialForDenialAgent,
  },
});

describe("Tool Approval Workflow", () => {
  test("approve: generate → approval request → approve → tool executes → final text", async () => {
    usageCalls.length = 0;
    const t = createTest();
    const result = await t.action(api.approval.testApproveFlow, {});

    expect(result.approvalId).toBeDefined();
    // First call produces no text (just a tool call)
    expect(result.firstText).toBe("");
    // Second call produces the final text
    expect(result.secondText).toBe("Done! I deleted test.txt.");
    // First call: user message + assistant (tool-call + approval-request)
    expect(result.firstSavedCount).toBeGreaterThanOrEqual(2);
    // Second call: tool-result + assistant text
    expect(result.secondSavedCount).toBeGreaterThanOrEqual(1);
    // listMessages returns descending order:
    expect(result.threadMessageRoles).toEqual([
      "assistant", // final text
      "tool", // tool-result
      "tool", // approval-response
      "assistant", // tool-call + approval-request
      "user", // prompt
    ]);
    expect(result.toolResults).toEqual([
      {
        type: "tool-result",
        toolCallId: "tc-approve",
        toolName: "deleteFile",
        output: { type: "text", value: "Deleted: test.txt" },
      },
    ]);
    // Usage handler should be called for each generateText call
    expect(result.usageCallCount).toBeGreaterThanOrEqual(2);
    // Usage data should include detail fields.
    expect(result.lastUsage).toBeDefined();
    expect(result.lastUsage!.inputTokenDetails).toBeDefined();
    expect(result.lastUsage!.outputTokenDetails).toBeDefined();
  });

  test("deny: generate → approval request → deny → model acknowledges denial", async () => {
    usageCalls.length = 0;
    const t = createTest();
    const result = await t.action(api.approval.testDenyFlow, {});

    expect(result.approvalId).toBeDefined();
    expect(result.firstText).toBe("");
    expect(result.secondText).toBe("OK, I won't delete that file.");
    // Same message ordering as approve flow.
    expect(result.threadMessageRoles).toEqual([
      "assistant",
      "tool",
      "tool",
      "assistant",
      "user",
    ]);
    // Usage handler exercised
    expect(result.usageCallCount).toBeGreaterThanOrEqual(2);
    expect(result.lastUsage!.inputTokenDetails).toBeDefined();
    expect(result.lastUsage!.outputTokenDetails).toBeDefined();
  });

  test("multi-tool: approve two tool calls from the same step", async () => {
    usageCalls.length = 0;
    const t = createTest();
    const result = await t.action(api.approval.testMultiToolApproveFlow, {});

    expect(result.approvalCount).toBe(2);
    expect(result.firstText).toBe("");
    expect(result.secondText).toBe(
      "Done! Deleted old.txt and renamed a.txt to b.txt.",
    );
    expect(result.toolResultIds).toEqual(["tc-multi-1", "tc-multi-2"]);
  });

  test("approve remains valid with an intervening thread message", async () => {
    usageCalls.length = 0;
    const t = createTest();
    const result = await t.action(
      api.approval.testApproveFlowWithInterveningMessage,
      {},
    );

    expect(result.secondText).toBe("Done! I deleted test.txt.");
    expect(result.approvalResponseOrder).toBe(result.approvalRequestOrder);
    expect(result.interveningOrder).toBeGreaterThan(
      result.approvalResponseOrder,
    );
  });

  test("approve continues its turn when recentMessages is 0 (#559)", async () => {
    const t = createTest();
    const result = await t.action(api.approval.testApproveFlow, {
      recentMessages: 0,
    });

    expect(result.secondText).toBe("Done! I deleted test.txt.");
    expect(result.toolResults).toEqual([
      {
        type: "tool-result",
        toolCallId: "tc-approve",
        toolName: "deleteFile",
        output: { type: "text", value: "Deleted: test.txt" },
      },
    ]);
  });

  test("approve runs a tool whose input schema transforms its input", async () => {
    const t = createTest();
    const result = await t.action(api.approval.testTransformApproveFlow, {});

    expect(result.outputs).toEqual([
      {
        type: "json",
        value: { wired: { amount: 7, note: "NOTE:RENT", currency: "USD" } },
      },
    ]);
    expect(result.secondText).toBe("Wired.");
  });
  test("continuing an approval again answers its result, not the earlier answer (#562)", async () => {
    const t = createTest();
    const result = await t.action(api.approval.testApproveAgain, {});

    expect(result.texts).toEqual(["Deleted it.", "It is deleted."]);
    expect(deletedAgain).toEqual(["again.txt"]);
    expect(result.lastRequest).toEqual([
      { role: "user", content: [{ type: "text", text: "Delete again.txt" }] },
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: "tc-again",
            toolName: "deleteFile",
            input: { filename: "again.txt" },
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: "tc-again",
            toolName: "deleteFile",
            output: { type: "text", value: "Deleted: again.txt" },
          },
        ],
      },
    ]);
  });
});
