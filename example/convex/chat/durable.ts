// See the docs at https://docs.convex.dev/agents/durable-generations
import { components, internal } from "../_generated/api";
import { mutation } from "../_generated/server";
import { v } from "convex/values";
import { abortStream } from "@convex-dev/agent";
import { approvalAgent as agent } from "../agents/approval";
import { authorizeThreadAccess } from "../threads";

// The job that answers a turn. It is scheduled in the same transaction as the
// prompt, so a reply is never lost between the two. The agent's tools ask for
// approval, which `approve` answers.
export const respond = agent.generateAction();

export const sendMessage = mutation({
  args: { prompt: v.string(), threadId: v.string() },
  returns: v.null(),
  handler: async (ctx, { prompt, threadId }): Promise<null> => {
    await authorizeThreadAccess(ctx, threadId);
    await agent.saveMessage(ctx, {
      threadId,
      prompt,
      skipEmbeddings: true,
      generate: internal.chat.durable.respond,
    });
    return null;
  },
});

// Runs the thread's newest turn again if its job crashed or threw.
export const retry = mutation({
  args: { threadId: v.string() },
  returns: v.null(),
  handler: async (ctx, { threadId }): Promise<null> => {
    await authorizeThreadAccess(ctx, threadId);
    await agent.retryGeneration(ctx, { threadId });
    return null;
  },
});

// Stops the turn at the prompt's order, with or without a stream.
export const stop = mutation({
  args: { threadId: v.string(), order: v.number() },
  returns: v.null(),
  handler: async (ctx, { threadId, order }): Promise<null> => {
    await authorizeThreadAccess(ctx, threadId);
    await abortStream(ctx, components.agent, {
      threadId,
      order,
      reason: "Stopped by user",
    });
    return null;
  },
});

// Continues a turn waiting on an approval once its step's decisions are in.
export const approve = mutation({
  args: { threadId: v.string(), approvalId: v.string() },
  returns: v.null(),
  handler: async (ctx, { threadId, approvalId }): Promise<null> => {
    await authorizeThreadAccess(ctx, threadId);
    await agent.approveToolCall(ctx, {
      threadId,
      approvalId,
      generate: internal.chat.durable.respond,
    });
    return null;
  },
});
