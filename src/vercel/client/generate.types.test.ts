import type { FunctionReference } from "convex/server";
import { expectTypeOf, test } from "vitest";
import type { Agent } from "../index.js";
import type { MutationCtx } from "../../client/types.js";

type Ids = { threadId: string; promptMessageId: string };
declare const agent: Agent;
declare const ctx: MutationCtx;
declare const internalGenerate: FunctionReference<"action", "internal", Ids>;
declare const publicGenerate: FunctionReference<"action", "public", Ids>;

test("generate takes an internal action, not one any client can call", () => {
  expectTypeOf(async () => {
    await agent.saveMessage(ctx, {
      threadId: "t",
      prompt: "Go.",
      generate: internalGenerate,
    });
    await agent.approveToolCall(ctx, {
      threadId: "t",
      approvalId: "a",
      generate: internalGenerate,
    });
    await agent.saveMessage(ctx, {
      threadId: "t",
      prompt: "Go.",
      // @ts-expect-error A public action could be called by any client on any thread.
      generate: publicGenerate,
    });
    await agent.approveToolCall(ctx, {
      threadId: "t",
      approvalId: "a",
      // @ts-expect-error A public action could be called by any client on any thread.
      generate: publicGenerate,
    });
  }).toBeFunction();
});
