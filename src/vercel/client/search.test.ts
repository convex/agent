import {
  describe,
  it,
  expect,
  vi,
  beforeEach,
  type MockedFunction,
} from "vitest";
import type { ModelMessage } from "ai";
import { MockEmbeddingModelV4 } from "ai/test";
import {
  type Auth,
  type StorageActionWriter,
  type StorageReader,
} from "convex/server";
import type { Message, MessageDoc } from "../../validators.js";
import type { ActionCtx, QueryCtx } from "./types.js";
import {
  embedMany,
  embedMessages,
  fetchContextWithPrompt,
  fetchContextMessages,
  filterOutOrphanedToolMessages,
  getPromptArray,
  trimIncompleteOldestOrder,
} from "./search.js";
import { components, initConvexTest } from "./setup.test.js";
import { createThread } from "../../client/threads.js";
import { saveMessages } from "../../client/messages.js";

// Helper to create mock MessageDoc
const createMockMessageDoc = (
  id: string,
  role: "user" | "assistant" | "tool" | "system",
  content: any,
  order: number = 1,
  stepOrder: number = 0,
): MessageDoc => ({
  _id: id,
  _creationTime: Date.now(),
  userId: "test-user",
  threadId: "test-thread",
  order,
  stepOrder,
  status: "success",
  tool: false,
  message: { role, content },
});

describe("search.ts", () => {
  let t = initConvexTest();
  let mockCtx: ActionCtx;
  let ctx: ActionCtx;

  // Shared helper functions
  async function createTestThread(userId: string) {
    return await t.run(async (mutCtx) => {
      return await createThread(mutCtx, components.agent, {
        userId,
      });
    });
  }

  async function createTestMessages(
    threadId: string,
    userId: string,
    messages: Array<{
      role: "user" | "assistant";
      content: string;
      order: number;
    }>,
  ) {
    await t.run(async (mutCtx) => {
      await saveMessages(mutCtx, components.agent, {
        threadId,
        userId,
        messages: messages.map((msg) => ({
          role: msg.role,
          content: msg.content,
        })),
        metadata: messages.map((msg) => ({
          order: msg.order,
          stepOrder: msg.order,
          status: "success" as const,
        })),
      });
    });
  }

  beforeEach(() => {
    vi.clearAllMocks();
    t = initConvexTest();
    ctx = {
      runQuery: t.query,
      runAction: t.action,
      runMutation: t.mutation,
    } as ActionCtx;

    mockCtx = {
      runQuery: vi.fn(),
      runAction: vi.fn(),
      runMutation: vi.fn(),
      auth: {} as Auth,
      storage: {} as StorageActionWriter,
    } satisfies ActionCtx;

    // Mock process.env to avoid file inlining in tests
    process.env.CONVEX_CLOUD_URL = "https://example.convex.cloud";
  });

  describe("embedMany", () => {
    it("passes the provider metadata to the usage handler", async () => {
      const providerMetadata = { testProvider: { cost: 0.000002 } };
      const embeddingModel = new MockEmbeddingModelV4({
        modelId: "test-embedding",
        doEmbed: {
          embeddings: [[0.1, 0.2]],
          usage: { tokens: 3 },
          providerMetadata,
          warnings: [],
        },
      });
      const usageHandler = vi.fn();

      await embedMany({} as ActionCtx, {
        userId: "user",
        threadId: "thread",
        values: ["hello"],
        embeddingModel,
        usageHandler,
      });

      expect(usageHandler).toHaveBeenCalledWith(
        expect.anything(),
        expect.objectContaining({
          model: "test-embedding",
          providerMetadata,
          usage: expect.objectContaining({ inputTokens: 3 }),
        }),
      );
    });
  });

  it("embedMessages gives each message its own vector past a blank one", async () => {
    const embedded = await embedMessages(
      ctx,
      {
        userId: undefined,
        threadId: undefined,
        embeddingModel: new MockEmbeddingModelV4({
          doEmbed: async ({ values }) => ({
            embeddings: values.map((text) => Array(128).fill(text.length)),
            warnings: [],
          }),
        }),
      },
      ["\n", "hi", "hello"].map((content) => ({ role: "user", content })),
    );
    expect(embedded?.vectors.map((vector) => vector?.[0])).toEqual([
      undefined,
      2,
      5,
    ]);
    expect(embedded?.vectors[0]).toBeNull();
  });

  describe("getPromptArray", () => {
    it("should return empty array for undefined prompt", () => {
      expect(getPromptArray(undefined)).toEqual([]);
    });

    it("should return array as-is for array prompt", () => {
      const prompt: ModelMessage[] = [
        { role: "user", content: "Hello" },
        { role: "assistant", content: "Hi there!" },
      ];
      expect(getPromptArray(prompt)).toEqual(prompt);
    });

    it("should convert string prompt to user message", () => {
      const prompt = "Hello world";
      expect(getPromptArray(prompt)).toEqual([
        { role: "user", content: "Hello world" },
      ]);
    });
  });

  describe("trimIncompleteOldestOrder", () => {
    it("keeps a window that begins at the start of an order", () => {
      const messages = [
        createMockMessageDoc("user", "user", "Question", 1, 0),
        createMockMessageDoc("assistant", "assistant", "Answer", 1, 1),
      ];

      expect(trimIncompleteOldestOrder(messages)).toEqual(messages);
    });

    it("omits only the incomplete oldest order", () => {
      const messages = [
        createMockMessageDoc("partial", "assistant", "Partial", 1, 2),
        createMockMessageDoc("next-user", "user", "Next question", 2, 0),
        createMockMessageDoc("next-answer", "assistant", "Next answer", 2, 1),
      ];

      expect(trimIncompleteOldestOrder(messages)).toEqual(messages.slice(1));
    });
  });

  describe("filterOutOrphanedToolMessages", () => {
    it("should keep non-tool messages", () => {
      const messages: MessageDoc[] = [
        {
          _id: "1",
          message: { role: "user", content: "Hello" },
          order: 1,
        } as MessageDoc,
        {
          _id: "2",
          message: { role: "assistant", content: "Hi!" },
          order: 2,
        } as MessageDoc,
      ];

      const result = filterOutOrphanedToolMessages(messages);
      expect(result).toHaveLength(2);
      expect(result).toEqual(messages);
    });

    it("should keep tool messages with corresponding tool calls", () => {
      const messages: MessageDoc[] = [
        {
          _id: "1",
          message: {
            role: "assistant",
            content: [
              { type: "text", text: "I'll help you with that" },
              {
                type: "tool-call",
                toolCallId: "call_123",
                toolName: "test",
                input: {},
                args: {},
              },
            ],
          },
          order: 1,
        } as MessageDoc,
        {
          _id: "2",
          message: {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "call_123",
                result: "success",
              },
            ],
          },
          order: 2,
        } as MessageDoc,
      ];

      const result = filterOutOrphanedToolMessages(messages);
      expect(result).toHaveLength(2);
      expect(result).toEqual(messages);
    });

    it("should filter out orphaned tool messages", () => {
      const messages: MessageDoc[] = [
        {
          _id: "0",
          message: { role: "user", content: "Hello" },
          order: 1,
        } as MessageDoc,
        {
          _id: "1",
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                toolCallId: "call_orphaned",
                toolName: "test",
                input: {},
                args: {},
              },
            ],
          },
          order: 1,
        } as MessageDoc,
        {
          _id: "2",
          message: {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "result_orphaned",
                result: "orphaned",
              },
            ],
          },
          order: 2,
        } as MessageDoc,
        {
          _id: "3",
          message: { role: "assistant", content: "I'll help you with that" },
          order: 1,
        } as MessageDoc,
      ];

      const result = filterOutOrphanedToolMessages(messages);
      expect(result).toHaveLength(2);
      expect(result[0]._id).toBe("0");
      expect(result[1]._id).toBe("3");
    });

    it("should keep tool calls with approval responses (but no tool-result yet)", () => {
      const messages: MessageDoc[] = [
        {
          _id: "1",
          message: {
            role: "assistant",
            content: [
              { type: "text", text: "I'll run the dangerous tool" },
              {
                type: "tool-call",
                toolCallId: "call_123",
                toolName: "dangerousTool",
                input: { action: "delete" },
                args: { action: "delete" },
              },
              {
                type: "tool-approval-request",
                toolCallId: "call_123",
                approvalId: "approval_456",
              },
            ],
          },
          order: 1,
        } as MessageDoc,
        {
          _id: "2",
          message: {
            role: "tool",
            content: [
              {
                type: "tool-approval-response",
                approvalId: "approval_456",
                approved: true,
              },
            ],
          },
          order: 2,
        } as MessageDoc,
      ];

      const result = filterOutOrphanedToolMessages(messages);
      expect(result).toHaveLength(2);
      // The assistant message should still contain the tool-call
      expect(result[0]._id).toBe("1");
      const assistantContent = result[0].message?.content;
      expect(Array.isArray(assistantContent)).toBe(true);
      if (Array.isArray(assistantContent)) {
        const toolCall = assistantContent.find((p) => p.type === "tool-call");
        expect(toolCall).toBeDefined();
        expect(toolCall?.toolCallId).toBe("call_123");
      }
      // The tool message with approval response should be kept
      expect(result[1]._id).toBe("2");
    });

    it("should keep tool calls with approval request but NO approval response (auto-deny handles them)", () => {
      const messages: MessageDoc[] = [
        {
          _id: "1",
          message: {
            role: "assistant",
            content: [
              { type: "text", text: "I'll run the dangerous tool" },
              {
                type: "tool-call",
                toolCallId: "call_123",
                toolName: "dangerousTool",
                input: { action: "delete" },
                args: { action: "delete" },
              },
              {
                type: "tool-approval-request",
                toolCallId: "call_123",
                approvalId: "approval_456",
              },
            ],
          },
          order: 1,
        } as MessageDoc,
        // No approval response provided
      ];

      const result = filterOutOrphanedToolMessages(messages);
      expect(result).toHaveLength(1);
      // The assistant message should keep the tool-call (auto-deny resolves it downstream)
      const assistantContent = result[0].message?.content;
      expect(Array.isArray(assistantContent)).toBe(true);
      if (Array.isArray(assistantContent)) {
        expect(assistantContent).toHaveLength(3);
        expect(assistantContent.find((p) => p.type === "text")).toBeDefined();
        expect(
          assistantContent.find((p) => p.type === "tool-approval-request"),
        ).toBeDefined();
        expect(
          assistantContent.find((p) => p.type === "tool-call"),
        ).toBeDefined();
      }
    });

    it("should handle mix of tool calls with results and with approvals", () => {
      const messages: MessageDoc[] = [
        {
          _id: "1",
          message: {
            role: "assistant",
            content: [
              {
                type: "tool-call",
                toolCallId: "call_with_result",
                toolName: "safeTool",
                input: {},
                args: {},
              },
              {
                type: "tool-call",
                toolCallId: "call_with_approval",
                toolName: "dangerousTool",
                input: {},
                args: {},
              },
              {
                type: "tool-approval-request",
                toolCallId: "call_with_approval",
                approvalId: "approval_789",
              },
            ],
          },
          order: 1,
        } as MessageDoc,
        {
          _id: "2",
          message: {
            role: "tool",
            content: [
              {
                type: "tool-result",
                toolCallId: "call_with_result",
                result: "success",
              },
              {
                type: "tool-approval-response",
                approvalId: "approval_789",
                approved: true,
              },
            ],
          },
          order: 2,
        } as MessageDoc,
      ];

      const result = filterOutOrphanedToolMessages(messages);
      expect(result).toHaveLength(2);
      // Both tool calls should be kept
      const assistantContent = result[0].message?.content;
      expect(Array.isArray(assistantContent)).toBe(true);
      if (Array.isArray(assistantContent)) {
        const toolCalls = assistantContent.filter(
          (p) => p.type === "tool-call",
        );
        expect(toolCalls).toHaveLength(2);
      }
    });
  });

  describe("fetchContextMessages", () => {
    it("should throw error if neither userId nor threadId provided", async () => {
      await expect(
        fetchContextMessages(mockCtx, components.agent, {
          userId: undefined,
          threadId: undefined,
          contextOptions: {},
        }),
      ).rejects.toThrow("Specify userId or threadId");
    });

    it("should fetch recent messages when threadId provided", async () => {
      const mockPage = [
        createMockMessageDoc("2", "assistant", "Hi!", 2),
        createMockMessageDoc("1", "user", "Hello", 1),
      ];

      (
        mockCtx.runQuery as MockedFunction<ActionCtx["runQuery"]>
      ).mockResolvedValue({
        page: mockPage,
      });

      const result = await fetchContextMessages(mockCtx, components.agent, {
        userId: undefined,
        threadId: "thread123",
        contextOptions: { recentMessages: 10 },
      });

      expect(mockCtx.runQuery).toHaveBeenCalledWith(expect.anything(), {
        threadId: "thread123",
        paginationOpts: { numItems: 10, cursor: null },
        order: "desc",
        excludeToolMessages: undefined,
        statuses: ["success"],
        upToAndIncludingMessageId: undefined,
      });

      expect(result.length).toBe(2);
      expect(result[0]._id).toBe("1"); // Should be reversed back to asc order
      expect(result[1]._id).toBe("2");
      expect(mockCtx.runQuery).toHaveBeenCalledTimes(1);
    });

    it("should skip recent messages when recentMessages is 0", async () => {
      const result = await fetchContextMessages(mockCtx, components.agent, {
        userId: "user123",
        threadId: "thread123",
        contextOptions: { recentMessages: 0 },
      });

      expect(mockCtx.runQuery).not.toHaveBeenCalled();
      expect(result).toEqual([]);
    });

    it("should perform search when searchOptions provided", async () => {
      const searchResults = [
        createMockMessageDoc("search1", "user", "Search result", 0),
      ];

      (
        mockCtx.runAction as MockedFunction<ActionCtx["runAction"]>
      ).mockResolvedValue(searchResults);

      const result = await fetchContextMessages(mockCtx, components.agent, {
        userId: "user123",
        threadId: "thread123",
        searchText: "test query",
        contextOptions: {
          recentMessages: 0,
          searchOptions: {
            textSearch: true,
            limit: 5,
          },
        },
      });

      expect(result.length).toBe(1);
      expect(result[0]._id).toBe("search1");
    });

    it("should throw error when trying to search in non-action context", async () => {
      const mockQueryCtx = {
        runQuery: vi.fn().mockResolvedValue({ page: [] }),
        // No runAction method
        storage: {} as StorageReader,
      } as QueryCtx;

      await expect(
        fetchContextMessages(mockQueryCtx, components.agent, {
          userId: "user123",
          threadId: "thread123",
          contextOptions: {
            searchOptions: {
              textSearch: true,
              limit: 5,
            },
          },
        }),
      ).rejects.toThrow("searchUserMessages only works in an action");
    });
  });

  describe("fetchContextWithPrompt", () => {
    const baseArgs = {
      userId: "user123",
      threadId: "thread123",
      agentName: "test-agent",
      contextOptions: {},
      usageHandler: undefined,
      callSettings: {},
    };

    beforeEach(() => {
      // Mock fetchContextMessages to return empty array by default
      vi.mocked(mockCtx.runQuery).mockResolvedValue({ page: [] });
      vi.mocked(mockCtx.runAction).mockResolvedValue([]);
    });

    it("should handle string prompt correctly", async () => {
      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: "Hello, how are you?",
        messages: undefined,
        promptMessageId: undefined,
      });

      expect(result.messages).toHaveLength(1);
      expect(result.messages[0]).toEqual({
        role: "user",
        content: "Hello, how are you?",
      });
      expect(result.order).toBeUndefined();
      expect(result.stepOrder).toBeUndefined();
    });

    it("should handle array prompt correctly", async () => {
      const promptMessages: ModelMessage[] = [
        { role: "user", content: "Hello" },
        { role: "assistant", content: "Hi there!" },
        { role: "user", content: "How are you?" },
      ];

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: promptMessages,
        messages: undefined,
        promptMessageId: undefined,
      });

      expect(result.messages).toHaveLength(3);
      expect(result.messages).toEqual(promptMessages);
    });

    it("should combine context messages with prompt", async () => {
      const contextMessages: MessageDoc[] = [
        {
          _id: "ctx1",
          message: { role: "user", content: "Context message 1" },
          order: 1,
          stepOrder: 0,
        } as MessageDoc,
        {
          _id: "ctx2",
          message: { role: "assistant", content: "Context response 1" },
          order: 2,
          stepOrder: 0,
        } as MessageDoc,
      ];

      // Mock the internal fetchContextMessages call
      vi.mocked(mockCtx.runQuery).mockResolvedValue({
        page: [...contextMessages].reverse(),
      });

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: "New prompt",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(3);
      expect(result.messages[0].content).toBe("Context message 1");
      expect(result.messages[1].content).toBe("Context response 1");
      expect(result.messages[2]).toEqual({
        role: "user",
        content: "New prompt",
      });
    });

    it("should complete an order truncated by the recent messages limit", async () => {
      const toolCallId = "call_issue_309";
      vi.mocked(mockCtx.runQuery)
        .mockResolvedValueOnce({
          page: [
            createMockMessageDoc(
              "assistant-final",
              "assistant",
              [{ type: "text", text: "The result is 72." }],
              1,
              3,
            ),
            createMockMessageDoc(
              "tool-result",
              "tool",
              [
                {
                  type: "tool-result",
                  toolCallId,
                  toolName: "getWeather",
                  output: {
                    type: "json",
                    value: { temperature: 72 },
                  },
                },
              ],
              1,
              2,
            ),
            createMockMessageDoc(
              "assistant-tool-call",
              "assistant",
              [
                {
                  type: "tool-call",
                  toolCallId,
                  toolName: "getWeather",
                  input: { city: "New York" },
                },
              ],
              1,
              1,
            ),
          ],
          continueCursor: "complete-order",
          isDone: false,
        })
        .mockResolvedValueOnce({
          page: [
            createMockMessageDoc("user", "user", "What is the weather?", 1, 0),
          ],
          continueCursor: "done",
          isDone: true,
        });

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: "What should I do next?",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 3 },
      });

      expect(result.messages.map((message) => message.role)).toEqual([
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
      ]);
      expect(mockCtx.runQuery).toHaveBeenNthCalledWith(2, expect.anything(), {
        threadId: "thread123",
        excludeToolMessages: undefined,
        paginationOpts: { numItems: 1, cursor: "complete-order" },
        upToAndIncludingMessageId: undefined,
        order: "desc",
        statuses: ["success"],
      });
    });

    it("should omit an order when its boundary cannot be fetched", async () => {
      vi.mocked(mockCtx.runQuery)
        .mockResolvedValueOnce({
          page: [
            createMockMessageDoc(
              "assistant-final",
              "assistant",
              "Partial answer",
              1,
              2,
            ),
          ],
          continueCursor: "complete-order",
          isDone: false,
        })
        .mockResolvedValueOnce({
          page: [
            createMockMessageDoc(
              "assistant-step",
              "assistant",
              "Still partial",
              1,
              1,
            ),
          ],
          continueCursor: "done",
          isDone: true,
        });

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: "New prompt",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 1 },
      });

      expect(result.messages).toEqual([
        { role: "user", content: "New prompt" },
      ]);
      expect(mockCtx.runQuery).toHaveBeenCalledTimes(2);
    });

    it("should handle input messages correctly", async () => {
      const inputMessages: ModelMessage[] = [
        { role: "user", content: "Input message 1" },
        { role: "assistant", content: "Input response 1" },
      ];

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: "Final prompt",
        messages: inputMessages,
        promptMessageId: undefined,
      });

      expect(result.messages).toHaveLength(3);
      expect(result.messages[0]).toEqual(inputMessages[0]);
      expect(result.messages[1]).toEqual(inputMessages[1]);
      expect(result.messages[2]).toEqual({
        role: "user",
        content: "Final prompt",
      });
    });

    it("should splice prompt messages when promptMessageId provided", async () => {
      const contextMessages: MessageDoc[] = [
        {
          _id: "msg1",
          message: { role: "user", content: "Before prompt" },
          order: 1,
          stepOrder: 0,
        } as MessageDoc,
        {
          _id: "prompt-msg",
          message: { role: "user", content: "Original prompt" },
          order: 2,
          stepOrder: 0,
        } as MessageDoc,
        {
          _id: "msg3",
          message: { role: "assistant", content: "After prompt" },
          order: 3,
          stepOrder: 0,
        } as MessageDoc,
      ];

      vi.mocked(mockCtx.runQuery).mockResolvedValue({
        page: [...contextMessages].reverse(),
      });

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: "New replacement prompt",
        messages: undefined,
        promptMessageId: "prompt-msg",
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(3);
      expect(result.messages[0].content).toBe("Before prompt");
      expect(result.messages[1]).toEqual({
        role: "user",
        content: "New replacement prompt",
      });
      expect(result.messages[2].content).toBe("After prompt");
      expect(result.order).toBe(2);
    });

    it("should use original prompt message when no new prompt provided", async () => {
      const contextMessages: MessageDoc[] = [
        {
          _id: "msg1",
          message: { role: "user", content: "Before prompt" },
          order: 1,
          stepOrder: 0,
        } as MessageDoc,
        {
          _id: "prompt-msg",
          message: { role: "user", content: "Original prompt" },
          order: 2,
          stepOrder: 0,
        } as MessageDoc,
        {
          _id: "msg3",
          message: { role: "assistant", content: "After prompt" },
          order: 3,
          stepOrder: 0,
        } as MessageDoc,
      ];

      vi.mocked(mockCtx.runQuery).mockResolvedValue({
        page: [...contextMessages].reverse(),
      });

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: undefined,
        messages: undefined,
        promptMessageId: "prompt-msg",
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(3);
      expect(result.messages[0].content).toBe("Before prompt");
      expect(result.messages[1].content).toBe("Original prompt");
      expect(result.messages[2].content).toBe("After prompt");
    });

    it("should handle complex message ordering correctly", async () => {
      const contextMessages: MessageDoc[] = [
        {
          _id: "ctx1",
          message: { role: "user", content: "Context 1" },
          order: 1,
          stepOrder: 0,
        } as MessageDoc,
        {
          _id: "prompt-msg",
          message: { role: "user", content: "Prompt" },
          order: 3,
          stepOrder: 0,
        } as MessageDoc,
        {
          _id: "ctx2",
          message: { role: "assistant", content: "Context 2" },
          order: 5,
          stepOrder: 0,
        } as MessageDoc,
      ];

      vi.mocked(mockCtx.runQuery).mockResolvedValue({
        page: [...contextMessages].reverse(),
      });

      const inputMessages: ModelMessage[] = [
        { role: "user", content: "Input message" },
      ];

      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: "New prompt",
        messages: inputMessages,
        promptMessageId: "prompt-msg",
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(4);
      expect(result.messages[0].content).toBe("Context 1"); // Pre-prompt
      expect(result.messages[1].content).toBe("Input message"); // Input messages
      expect(result.messages[2].content).toBe("New prompt"); // New prompt
      expect(result.messages[3].content).toBe("Context 2"); // Post-prompt
    });

    it("should handle empty context and messages", async () => {
      const result = await fetchContextWithPrompt(mockCtx, components.agent, {
        ...baseArgs,
        prompt: undefined,
        messages: undefined,
        promptMessageId: undefined,
      });

      expect(result.messages).toHaveLength(0);
      expect(result.order).toBeUndefined();
      expect(result.stepOrder).toBeUndefined();
    });
  });

  describe("fetchContextWithPrompt - Integration Tests", () => {
    const baseArgs = {
      userId: "user123",
      threadId: "thread123",
      agentName: "test-agent",
      contextOptions: {},
      usageHandler: undefined,
      callSettings: {},
    };

    it("should fetch and combine real messages with prompt", async () => {
      const threadId = await createTestThread("user123");

      await createTestMessages(threadId, "user123", [
        { role: "user", content: "Hello", order: 1 },
        { role: "assistant", content: "Hi there!", order: 2 },
        { role: "user", content: "How are you?", order: 3 },
      ]);

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        threadId,
        prompt: "What's the weather?",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(4);
      expect(result.messages[0].content).toBe("Hello");
      expect(result.messages[1].content).toBe("Hi there!");
      expect(result.messages[2].content).toBe("How are you?");
      expect(result.messages[3]).toEqual({
        role: "user",
        content: "What's the weather?",
      });
    });

    it("should handle prompt message replacement in real data", async () => {
      const threadId = await createTestThread("user456");

      // Create messages and capture the prompt message ID
      const messages = [
        { role: "user" as const, content: "Before prompt" },
        { role: "user" as const, content: "Original prompt" },
        { role: "assistant" as const, content: "Assistant response" },
      ];

      const { messages: savedMessages } = await t.run(async (mutCtx) => {
        return await saveMessages(mutCtx, components.agent, {
          threadId,
          userId: "user456",
          messages: messages.map((msg) => ({
            role: msg.role,
            content: msg.content,
          })),
          metadata: messages.map(() => ({})),
        });
      });

      const promptMessageId = savedMessages[1]._id; // The prompt message

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "user456",
        threadId,
        prompt: "New replacement prompt",
        messages: undefined,
        promptMessageId,
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(3);
      expect(result.messages[0].content).toBe("Before prompt");
      expect(result.messages[1]).toEqual({
        role: "user",
        content: "New replacement prompt",
      });
      expect(result.messages[2].content).toBe("Assistant response");
      // The prompt is the second user message, each on a new order.
      expect(result.order).toBe(1);
      expect(result.stepOrder).toBe(0);
    });

    it("should combine input messages with context and prompt", async () => {
      const threadId = await createTestThread("user789");

      await createTestMessages(threadId, "user789", [
        { role: "user", content: "Context message", order: 1 },
        { role: "assistant", content: "Context response", order: 2 },
      ]);

      const inputMessages: ModelMessage[] = [
        { role: "user", content: "Input message 1" },
        { role: "user", content: "Input message 2" },
      ];

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "user789",
        threadId,
        prompt: "Final prompt",
        messages: inputMessages,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(5);
      expect(result.messages[0].content).toBe("Context message");
      expect(result.messages[1].content).toBe("Context response");
      expect(result.messages[2].content).toBe("Input message 1");
      expect(result.messages[3].content).toBe("Input message 2");
      expect(result.messages[4]).toEqual({
        role: "user",
        content: "Final prompt",
      });
    });

    it("should extend recentMessages to complete an order", async () => {
      const threadId = await createTestThread("user999");

      // Start with a two-message window that splits the previous order.
      await createTestMessages(threadId, "user999", [
        { role: "user", content: "Message 1", order: 1 },
        { role: "assistant", content: "Response 1", order: 2 },
        { role: "user", content: "Message 2", order: 3 },
        { role: "assistant", content: "Response 2", order: 4 },
        { role: "user", content: "Message 3", order: 5 },
      ]);

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "user999",
        threadId,
        prompt: "New prompt",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 2 },
      });

      // The limit splits the previous order after its user message, so the
      // context extends backward to include the whole order.
      expect(result.messages).toHaveLength(4);
      expect(result.messages[0].content).toBe("Message 2");
      expect(result.messages[1].content).toBe("Response 2");
      expect(result.messages[2].content).toBe("Message 3");
      expect(result.messages[3]).toEqual({
        role: "user",
        content: "New prompt",
      });
    });

    it("should handle empty thread gracefully", async () => {
      const threadId = await createTestThread("user000");

      // Don't create any messages

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "user000",
        threadId,
        prompt: "Only prompt",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
      });

      expect(result.messages).toHaveLength(1);
      expect(result.messages[0]).toEqual({
        role: "user",
        content: "Only prompt",
      });
    });
    it("keeps the whole order being continued when it is longer than the window (#433)", async () => {
      const threadId = await createTestThread("user433");
      const save = (
        messages: { role: "user" | "assistant"; content: string }[],
      ) =>
        t.run((mutCtx) =>
          saveMessages(mutCtx, components.agent, {
            threadId,
            userId: "user433",
            messages,
            metadata: messages.map(() => ({})),
          }),
        );
      await save([
        { role: "user", content: "Earlier question" },
        { role: "assistant", content: "Earlier answer" },
      ]);
      const steps = Array.from({ length: 1_103 }, (_, i) => ({
        role: "assistant" as const,
        content: `Step ${i + 1}`,
      }));
      const { messages: saved } = await save([
        { role: "user", content: "Prompt" },
        ...steps,
      ]);

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "user433",
        threadId,
        prompt: undefined,
        messages: undefined,
        promptMessageId: saved[0]._id,
      });

      expect(result.messages.map((m) => m.content)).toEqual([
        "Prompt",
        ...steps.map((s) => s.content),
      ]);
    });

    it("reads the prompt's turn without recent messages, once beside search (#559)", async () => {
      const threadId = await createTestThread("user559");
      const vector = Array.from({ length: 128 }, (_, i) => (i === 0 ? 1 : 0));
      const save = (
        messages: { role: "user" | "assistant"; content: string }[],
        vectors: (number[] | null)[],
      ) =>
        t.run((mutCtx) =>
          saveMessages(mutCtx, components.agent, {
            threadId,
            userId: "user559",
            messages,
            embeddings: { model: "test-embedding", vectors },
          }),
        );
      await save(
        [
          { role: "user", content: "The keyword is mango" },
          { role: "assistant", content: "Noted" },
        ],
        [vector, null],
      );
      const { messages: saved } = await save(
        [
          { role: "user", content: "What was the keyword?" },
          { role: "assistant", content: "Checking" },
        ],
        [null, null],
      );

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "user559",
        threadId,
        prompt: undefined,
        messages: undefined,
        promptMessageId: saved[0]._id,
        embeddingModel: new MockEmbeddingModelV4({
          modelId: "test-embedding",
          doEmbed: async ({ values }) => ({
            embeddings: values.map(() => vector),
            warnings: [],
          }),
        }),
        contextOptions: {
          recentMessages: 0,
          searchOptions: {
            vectorSearch: true,
            limit: 1,
            // Reaches the prompt's turn from the search hit before it.
            messageRange: { before: 0, after: 2 },
          },
        },
      });

      expect(result.messages.map((m) => m.content)).toEqual([
        "The keyword is mango",
        "What was the keyword?",
        "Checking",
      ]);
      expect([result.order, result.stepOrder]).toEqual([saved[0].order, 0]);
    });

    it("reads no history without recent messages when the prompt is pending or another thread's", async () => {
      const threadId = await createTestThread("user559-guard");
      const otherThreadId = await createTestThread("user559-guard");
      const save = (
        id: string,
        messages: { role: "user" | "assistant"; content: string }[],
        status: "pending" | "success" = "success",
      ) =>
        t.run((mutCtx) =>
          saveMessages(mutCtx, components.agent, {
            threadId: id,
            userId: "user559-guard",
            messages,
            metadata: messages.map(() => ({ status })),
          }),
        );
      await save(threadId, [
        { role: "user", content: "Earlier question" },
        { role: "assistant", content: "Earlier answer" },
      ]);
      const prompt = [{ role: "user" as const, content: "Prompt" }];
      const { messages: pending } = await save(threadId, prompt, "pending");
      const { messages: foreign } = await save(otherThreadId, prompt);

      for (const prompt of [pending[0], foreign[0]]) {
        const result = await fetchContextWithPrompt(ctx, components.agent, {
          ...baseArgs,
          userId: "user559-guard",
          threadId,
          prompt: undefined,
          messages: undefined,
          promptMessageId: prompt._id,
          contextOptions: { recentMessages: 0 },
        });
        expect(result).toEqual({
          messages: [],
          order: undefined,
          stepOrder: undefined,
        });
      }
    });

    it("reads the prompt with only a userId, and another user's or a deleted one like a missing one (#574)", async () => {
      const save = async (userId: string, content: string) => {
        const threadId = await createTestThread(userId);
        const { messages } = await t.run((mutCtx) =>
          saveMessages(mutCtx, components.agent, {
            threadId,
            userId,
            messages: [{ role: "user", content }],
          }),
        );
        return messages[0];
      };
      const fetch = (promptMessageId: string) =>
        fetchContextWithPrompt(ctx, components.agent, {
          ...baseArgs,
          userId: "user574",
          threadId: undefined,
          prompt: undefined,
          messages: undefined,
          promptMessageId,
        });
      const mine = await save("user574", "What was the code word?");
      const theirs = await save("someone else", "Not yours");
      const deleted = await save("user574", "Deleted");
      await t.run((mutCtx) =>
        mutCtx.runMutation(components.agent.messages.deleteByIds, {
          messageIds: [deleted._id],
        }),
      );

      expect(await fetch(mine._id)).toEqual({
        messages: [{ role: "user", content: "What was the code word?" }],
        order: mine.order,
        stepOrder: 0,
      });
      for (const prompt of [theirs, deleted]) {
        expect(await fetch(prompt._id)).toEqual({
          messages: [],
          order: undefined,
          stepOrder: undefined,
        });
      }
    });

    it("fills the recent window past a page the byte cap cut short", async () => {
      const threadId = await createTestThread("userBig");
      const big = "x".repeat(400_000);
      for (let batch = 0; batch < 3; batch++) {
        await t.run((mutCtx) =>
          saveMessages(mutCtx, components.agent, {
            threadId,
            userId: "userBig",
            messages: Array.from({ length: 5 }, (_, i) => ({
              role: "user" as const,
              content: `${batch * 5 + i} ${big}`,
            })),
          }),
        );
      }

      const recent = await fetchContextMessages(ctx, components.agent, {
        userId: "userBig",
        threadId,
        contextOptions: { recentMessages: 15 },
      });

      expect(recent.map((m) => Number(m.text!.split(" ", 1)[0]))).toEqual(
        Array.from({ length: 15 }, (_, i) => i),
      );
    });

    it("still omits an older order longer than the window when the continued one has no successful messages", async () => {
      const threadId = await createTestThread("user433b");
      const steps = Array.from({ length: 1_103 }, (_, i) => ({
        role: "assistant" as const,
        content: `Step ${i + 1}`,
      }));
      const older = [{ role: "user" as const, content: "Older" }, ...steps];
      await t.run((mutCtx) =>
        saveMessages(mutCtx, components.agent, {
          threadId,
          userId: "user433b",
          messages: older,
          metadata: older.map(() => ({})),
        }),
      );
      const { messages: saved } = await t.run((mutCtx) =>
        saveMessages(mutCtx, components.agent, {
          threadId,
          userId: "user433b",
          messages: [{ role: "user", content: "Pending prompt" }],
          metadata: [{ status: "pending" }],
        }),
      );

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "user433b",
        threadId,
        prompt: undefined,
        messages: undefined,
        promptMessageId: saved[0]._id,
      });

      expect(result.messages).toEqual([]);
    });
  });

  describe("fetchContextWithPrompt - contextHandler Tests", () => {
    const baseArgs = {
      userId: "user123",
      threadId: "thread123",
      agentName: "test-agent",
      contextOptions: {},
      usageHandler: undefined,
      callSettings: {},
    };

    it("should use custom contextHandler to reorder messages", async () => {
      const threadId = await createTestThread("userContext");

      await createTestMessages(threadId, "userContext", [
        { role: "user", content: "Recent message 1", order: 1 },
        { role: "assistant", content: "Recent response 1", order: 2 },
      ]);

      // Create a contextHandler that puts inputMessages first, then inputPrompt, then recent
      const contextHandler = vi.fn(async (ctx, args) => {
        return [
          ...args.inputMessages,
          ...args.inputPrompt,
          ...args.recent,
          ...args.search,
          ...args.existingResponses,
        ];
      });

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "userContext",
        threadId,
        prompt: "Custom prompt",
        messages: [{ role: "user", content: "Input message" }],
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
        contextHandler,
      });

      // Verify contextHandler was called with correct arguments
      expect(contextHandler).toHaveBeenCalledWith(
        ctx,
        expect.objectContaining({
          search: [], // No search performed in this test
          recent: expect.arrayContaining([
            expect.objectContaining({ content: "Recent message 1" }),
            expect.objectContaining({ content: "Recent response 1" }),
          ]),
          inputMessages: expect.arrayContaining([
            expect.objectContaining({ content: "Input message" }),
          ]),
          inputPrompt: expect.arrayContaining([
            expect.objectContaining({ content: "Custom prompt" }),
          ]),
          existingResponses: [], // No existing responses in this test
          userId: "userContext",
          threadId,
        }),
      );

      // Result should follow the custom order: inputMessages, inputPrompt, recent
      expect(result.messages).toHaveLength(4);
      expect(result.messages[0].content).toBe("Input message"); // inputMessages
      expect(result.messages[1].content).toBe("Custom prompt"); // inputPrompt
      expect(result.messages[2].content).toBe("Recent message 1"); // recent
      expect(result.messages[3].content).toBe("Recent response 1"); // recent
    });

    it("should allow contextHandler to filter out messages", async () => {
      const threadId = await createTestThread("userFilter");

      await createTestMessages(threadId, "userFilter", [
        { role: "user", content: "Keep this message", order: 1 },
        { role: "assistant", content: "Filter this out", order: 2 },
        { role: "user", content: "Keep this too", order: 3 },
      ]);

      // Create a contextHandler that filters out assistant messages
      const contextHandler = vi.fn(async (ctx, args) => {
        const allMessages = [
          ...args.search,
          ...args.recent,
          ...args.inputMessages,
          ...args.inputPrompt,
          ...args.existingResponses,
        ];

        // Filter out assistant messages
        return allMessages.filter((msg) => msg.role !== "assistant");
      });

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "userFilter",
        threadId,
        prompt: "Filter prompt",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
        contextHandler,
      });

      // Should only have user messages and the prompt
      expect(result.messages).toHaveLength(3);
      expect(result.messages[0].content).toBe("Keep this message");
      expect(result.messages[1].content).toBe("Keep this too");
      expect(result.messages[2].content).toBe("Filter prompt");

      // Should not contain the filtered assistant message
      expect(
        result.messages.find((m) => m.content === "Filter this out"),
      ).toBeUndefined();
    });

    it("should allow contextHandler to add custom messages", async () => {
      const threadId = await createTestThread("userCustom");

      await createTestMessages(threadId, "userCustom", [
        { role: "user", content: "Original message", order: 1 },
      ]);

      // Create a contextHandler that adds a custom system message
      const contextHandler = vi.fn(async (ctx, args) => {
        const customSystemMessage = {
          role: "system" as const,
          content: "This is a custom system message added by contextHandler",
        };

        return [customSystemMessage, ...args.recent, ...args.inputPrompt];
      });

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "userCustom",
        threadId,
        prompt: "Test prompt",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
        contextHandler,
      });

      expect(result.messages).toHaveLength(3);
      expect(result.messages[0].role).toBe("system");
      expect(result.messages[0].content).toBe(
        "This is a custom system message added by contextHandler",
      );
      expect(result.messages[1].content).toBe("Original message");
      expect(result.messages[2].content).toBe("Test prompt");
    });

    it("should work with search messages in contextHandler", async () => {
      const threadId = await createTestThread("userSearch");

      // Create multiple messages for search to find
      await createTestMessages(threadId, "userSearch", [
        { role: "user", content: "Searchable content about cats", order: 1 },
        { role: "assistant", content: "Response about cats", order: 2 },
        { role: "user", content: "Recent non-searchable message", order: 3 },
      ]);

      const contextHandler = vi.fn(async (ctx, args) => {
        // Put search messages first, then recent, then prompt
        return [...args.search, ...args.recent, ...args.inputPrompt];
      });

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "userSearch",
        threadId,
        prompt: "Tell me about cats",
        messages: undefined,
        promptMessageId: undefined,
        contextOptions: {
          recentMessages: 1, // Only get 1 recent message
          searchOptions: {
            textSearch: true,
            limit: 2,
          },
        },
        contextHandler,
      });

      expect(contextHandler).toHaveBeenCalledWith(
        ctx,
        expect.objectContaining({
          search: expect.any(Array),
          recent: expect.any(Array),
          inputPrompt: expect.arrayContaining([
            expect.objectContaining({ content: "Tell me about cats" }),
          ]),
        }),
      );

      // Should have recent + prompt (search may not return results in test environment)
      expect(result.messages.length).toBeGreaterThanOrEqual(2);
      expect(result.messages[result.messages.length - 1].content).toBe(
        "Tell me about cats",
      );
    });

    it("should handle existingResponses in contextHandler when promptMessageId provided", async () => {
      const threadId = await createTestThread("userResponses");

      const { messages: savedMessages } = await t.run(async (mutCtx) => {
        return await saveMessages(mutCtx, components.agent, {
          threadId,
          userId: "userResponses",
          messages: [
            { role: "user", content: "Before prompt" },
            { role: "user", content: "Original prompt" },
            { role: "assistant", content: "Existing response 1" },
            { role: "assistant", content: "Existing response 2" },
          ],
          metadata: [{}, {}, {}, {}],
        });
      });

      const promptMessageId = savedMessages[1]._id; // The prompt message

      const contextHandler = vi.fn(async (ctx, args) => {
        // Put existing responses first to test they're properly identified
        return [...args.recent, ...args.existingResponses, ...args.inputPrompt];
      });

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "userResponses",
        threadId,
        prompt: "New replacement prompt",
        messages: undefined,
        promptMessageId,
        contextOptions: { recentMessages: 10 },
        contextHandler,
      });

      expect(contextHandler).toHaveBeenCalledWith(
        ctx,
        expect.objectContaining({
          recent: expect.arrayContaining([
            expect.objectContaining({ content: "Before prompt" }),
          ]),
          existingResponses: expect.arrayContaining([
            expect.objectContaining({ content: "Existing response 1" }),
            expect.objectContaining({ content: "Existing response 2" }),
          ]),
          inputPrompt: expect.arrayContaining([
            expect.objectContaining({ content: "New replacement prompt" }),
          ]),
        }),
      );

      expect(result.messages).toHaveLength(4);
      expect(result.messages[0].content).toBe("Before prompt");
      expect(result.messages[1].content).toBe("Existing response 1");
      expect(result.messages[2].content).toBe("Existing response 2");
      expect(result.messages[3].content).toBe("New replacement prompt");
    });

    it("should work without contextHandler (default behavior)", async () => {
      const threadId = await createTestThread("userDefault");

      await createTestMessages(threadId, "userDefault", [
        { role: "user", content: "Default order test", order: 1 },
      ]);

      const result = await fetchContextWithPrompt(ctx, components.agent, {
        ...baseArgs,
        userId: "userDefault",
        threadId,
        prompt: "Default prompt",
        messages: [{ role: "user", content: "Input message" }],
        promptMessageId: undefined,
        contextOptions: { recentMessages: 10 },
        // No contextHandler provided
      });

      // Should follow default order: recent, input, prompt
      expect(result.messages).toHaveLength(3);
      expect(result.messages[0].content).toBe("Default order test"); // recent
      expect(result.messages[1].content).toBe("Input message"); // inputMessages
      expect(result.messages[2].content).toBe("Default prompt"); // inputPrompt
    });
  });

  it("searches by a target message from another of the user's threads", async () => {
    const mine = await createTestThread("me");
    const older = await createTestThread("me");
    await createTestMessages(mine, "me", [
      { role: "user", content: "banana bread", order: 0 },
    ]);
    const { messages } = await t.run((mutCtx) =>
      saveMessages(mutCtx, components.agent, {
        threadId: older,
        userId: "me",
        messages: [{ role: "user", content: "banana" }],
      }),
    );

    const found = await fetchContextMessages(ctx, components.agent, {
      userId: undefined,
      threadId: mine,
      targetMessageId: messages[0]._id,
      contextOptions: {
        recentMessages: 0,
        searchOtherThreads: true,
        searchOptions: { textSearch: true, limit: 5 },
      },
    });
    expect(found.map((m) => m.text)).toContain("banana bread");
  });

  it("treats another user's target like a missing one when given only a userId", async () => {
    const theirs = await createTestThread("someone else");
    const save = (content: string) =>
      t.run((mutCtx) =>
        saveMessages(mutCtx, components.agent, {
          threadId: theirs,
          userId: "someone else",
          messages: [{ role: "user", content }],
        }),
      );
    const { messages } = await save("banana");
    const { messages: deleted } = await save("deleted");
    await t.run((mutCtx) =>
      mutCtx.runMutation(components.agent.messages.deleteByIds, {
        messageIds: [deleted[0]._id],
      }),
    );
    const fetch = (targetMessageId: string) =>
      fetchContextMessages(ctx, components.agent, {
        userId: "me",
        threadId: undefined,
        targetMessageId,
        contextOptions: {
          recentMessages: 0,
          searchOptions: { textSearch: true, limit: 5 },
        },
      }).then(
        (found) => found.map((m) => m.text),
        (e: Error) => e.message,
      );

    expect(await fetch(messages[0]._id)).toEqual(await fetch(deleted[0]._id));
  });

  it("leaves failed and stopped replies out of text search results", async () => {
    const threadId = await createTestThread("me");
    await t.run((mutCtx) =>
      saveMessages(mutCtx, components.agent, {
        threadId,
        userId: "me",
        messages: [
          { role: "user", content: "What is the zebra code?" },
          { role: "assistant", content: "The zebra code is WRONG-" },
          { role: "assistant", content: "The zebra code is WRONG-" },
          { role: "assistant", content: "The zebra code is WRONG-" },
        ],
        metadata: [
          {},
          { status: "failed", error: "provider failed" },
          { status: "failed", error: "provider failed" },
          { status: "failed", error: "provider failed" },
        ],
      }),
    );

    const found = await fetchContextMessages(ctx, components.agent, {
      userId: undefined,
      threadId,
      searchText: "zebra code",
      contextOptions: {
        recentMessages: 0,
        searchOptions: { textSearch: true, limit: 1 },
      },
    });
    expect(found.map((m) => [m.status, m.text])).toEqual([
      ["success", "What is the zebra code?"],
    ]);
  });

  it("searches nothing for a prompt with no text, like an image alone", async () => {
    const threadId = await createTestThread("me");
    await createTestMessages(threadId, "me", [
      { role: "user", content: "earlier question", order: 0 },
    ]);

    const result = await fetchContextWithPrompt(ctx, components.agent, {
      userId: "me",
      threadId,
      agentName: "test-agent",
      usageHandler: undefined,
      callSettings: {},
      prompt: [
        {
          role: "user",
          content: [
            {
              type: "image",
              image: new URL("https://example.com/cat.png"),
              mediaType: "image/png",
            },
          ],
        },
      ],
      messages: undefined,
      promptMessageId: undefined,
      contextOptions: {
        recentMessages: 0,
        searchOptions: { textSearch: true, limit: 5 },
      },
    });
    expect(result.messages).toHaveLength(1);
    expect(result.messages[0].role).toBe("user");
  });

  it("vector searches with the stored embedding of a target with no text", async () => {
    const threadId = await createTestThread("me");
    const vector = Array.from({ length: 128 }, (_, i) => (i === 0 ? 1 : 0));
    const save = (message: Message) =>
      t.run((mutCtx) =>
        saveMessages(mutCtx, components.agent, {
          threadId,
          userId: "me",
          messages: [message],
          embeddings: { model: "m", vectors: [vector] },
        }),
      );
    await save({ role: "user", content: "a photo of my cat" });
    const { messages } = await save({
      role: "user",
      content: [
        {
          type: "image",
          image: "https://example.com/cat.png",
          mediaType: "image/png",
        },
      ],
    });

    const found = await fetchContextMessages(ctx, components.agent, {
      userId: "me",
      threadId,
      targetMessageId: messages[0]._id,
      contextOptions: {
        recentMessages: 0,
        searchOptions: { vectorSearch: true, limit: 5 },
      },
    });
    expect(found.map((m) => m.text)).toEqual(["a photo of my cat", ""]);
  });

  it("keeps each thread's turns together when searching other threads", async () => {
    const save = async (content: string[]) => {
      const threadId = await createTestThread("me");
      await t.run((mutCtx) =>
        saveMessages(mutCtx, components.agent, {
          threadId,
          userId: "me",
          messages: [
            { role: "user", content: content[0] },
            { role: "assistant", content: content[1] },
          ],
        }),
      );
      return threadId;
    };
    const a = await save([
      "How do otters sleep?",
      "Otters sleep holding hands.",
    ]);
    const b = await save(["Where do otters live?", "Otters live in rivers."]);
    const current = await createTestThread("me");

    const found = await fetchContextMessages(ctx, components.agent, {
      userId: "me",
      threadId: current,
      searchText: "otters",
      contextOptions: {
        recentMessages: 0,
        searchOtherThreads: true,
        searchOptions: { textSearch: true, limit: 10 },
      },
    });
    const threads = found.map((m) => m.threadId);
    expect(found).toHaveLength(4);
    expect([
      [a, a, b, b],
      [b, b, a, a],
    ]).toContainEqual(threads);
    expect(found.map((m) => m.message?.role)).toEqual([
      "user",
      "assistant",
      "user",
      "assistant",
    ]);
  });
});
