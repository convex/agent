import type { Infer } from "convex/values";
import type { Message, MessageDoc, vToolResultOutput } from "./validators.js";
import {
  resultDetails,
  savedToolDetails,
  withToolDetails,
  type ToolDetails,
} from "./streaming/toolDetails.js";
import { sorted, stepWaits } from "./shared.js";

export type ToolCallApprovalDecision = {
  approvalId: string;
  approved: boolean;
  // `| undefined` lets an app with `exactOptionalPropertyTypes` on pass a
  // stored `tool-approval-response` part, whose `reason` comes from
  // `v.optional`. test-floor/exact-optional-inputs.mjs checks this.
  reason?: string | undefined;
};

export type ToolCallOutput = {
  toolCallId: string;
  toolName: string;
  output: Infer<typeof vToolResultOutput>;
};

// The window a batch is resolved against. Approvals and client tool calls are
// near the end of a thread, so reading back at most this many messages finds
// them.
export const APPROVAL_LOOKUP_MESSAGES = 100;

export async function planToolCallResponses(
  messages: AsyncIterable<MessageDoc>,
  {
    decisions,
    outputs,
  }: { decisions: ToolCallApprovalDecision[]; outputs: ToolCallOutput[] },
  threadId: string,
): Promise<{
  requestMessageId: string;
  message: Extract<Message, { role: "tool" }>;
}> {
  if (decisions.length + outputs.length === 0) {
    throw new Error("A batch must contain at least one decision or output");
  }
  const pendingApprovals = new Set(
    decisions.map(({ approvalId }) => approvalId),
  );
  if (pendingApprovals.size !== decisions.length) {
    throw new Error("Duplicate approval ids in batch");
  }
  const pendingCalls = new Set(outputs.map(({ toolCallId }) => toolCallId));
  if (pendingCalls.size !== outputs.length) {
    throw new Error("Duplicate tool call ids in batch");
  }
  let requestMessageId: string | undefined;
  const claim = (doc: MessageDoc) => {
    if (requestMessageId && requestMessageId !== doc._id) {
      throw new Error(
        "Decisions and outputs in one batch must belong to the same request message",
      );
    }
    requestMessageId = doc._id;
  };
  const providerExecuted = new Set<string>();
  const callDetails = new Map<string, ToolDetails>();
  const continuedOrders = new Set<number>();
  const read: MessageDoc[] = [];

  // Newest first, so a step's later rows, its answers, are read before it.
  for await (const doc of messages) {
    read.push(doc);
    if (doc.message?.role === "tool") continue;
    const content = Array.isArray(doc.message?.content)
      ? doc.message.content
      : [];
    if (doc.status === "success") {
      const waits = stepWaits(
        sorted(read.filter((row) => row.order === doc.order)),
      );
      const providerCalls = new Set(
        content.flatMap((part) =>
          part.type === "tool-call" && part.providerExecuted
            ? [part.toolCallId]
            : [],
        ),
      );
      for (const part of content) {
        if (
          part.type === "tool-approval-request" &&
          pendingApprovals.has(part.approvalId)
        ) {
          if (
            waits.kind !== "awaitsApproval" ||
            !waits.approvals.has(part.approvalId)
          ) {
            throw new Error(`Approval ${part.approvalId} was already handled`);
          }
          claim(doc);
          if (providerCalls.has(part.toolCallId)) {
            providerExecuted.add(part.approvalId);
          }
          pendingApprovals.delete(part.approvalId);
        } else if (
          part.type === "tool-call" &&
          pendingCalls.has(part.toolCallId)
        ) {
          if (
            waits.kind === "answered" ||
            !waits.outputs.has(part.toolCallId)
          ) {
            if (
              waits.kind === "awaitsApproval" &&
              [...waits.approvals.values()].includes(part.toolCallId)
            ) {
              throw new Error(
                `Tool call ${part.toolCallId} is awaiting approval`,
              );
            }
            if (part.providerExecuted) {
              throw new Error(
                `Tool call ${part.toolCallId} is provider-executed`,
              );
            }
            throw new Error(`Tool call ${part.toolCallId} was already handled`);
          }
          const { toolName } = outputs.find(
            ({ toolCallId }) => toolCallId === part.toolCallId,
          )!;
          if (part.toolName !== toolName) {
            throw new Error(
              `Tool call ${part.toolCallId} is a call to ${part.toolName}, not ${toolName}`,
            );
          }
          // The result would be saved after the step's continuation, away from
          // the call: a generation that continued before every client call had
          // an output, a message saved by hand, or a race moved past it.
          if (continuedOrders.has(doc.order)) {
            throw new Error(
              `Tool call ${part.toolCallId} was not answered before its step continued`,
            );
          }
          claim(doc);
          callDetails.set(
            part.toolCallId,
            resultDetails(savedToolDetails(part)),
          );
          pendingCalls.delete(part.toolCallId);
        }
      }
    }
    if (doc.status === "failed") {
      for (const part of content) {
        if (
          (part.type === "tool-approval-request" &&
            pendingApprovals.has(part.approvalId)) ||
          (part.type === "tool-call" && pendingCalls.has(part.toolCallId))
        ) {
          throw new Error(
            `${part.type === "tool-call" ? `Tool call ${part.toolCallId}` : `Approval request ${part.approvalId}`} is in a failed step: the model will never see its answer`,
          );
        }
      }
    } else {
      continuedOrders.add(doc.order);
    }
    if (pendingApprovals.size === 0 && pendingCalls.size === 0) break;
  }

  if (pendingApprovals.size > 0) {
    throw new Error(
      `Approval request ${pendingApprovals.values().next().value} was not found in the last ${APPROVAL_LOOKUP_MESSAGES} messages of thread ${threadId}`,
    );
  }
  if (pendingCalls.size > 0) {
    throw new Error(
      `Tool call ${pendingCalls.values().next().value} was not found in the last ${APPROVAL_LOOKUP_MESSAGES} messages of thread ${threadId}`,
    );
  }

  return {
    requestMessageId: requestMessageId!,
    message: {
      role: "tool",
      content: [
        ...decisions.map(({ approvalId, approved, reason }) => ({
          type: "tool-approval-response" as const,
          approvalId,
          approved,
          ...(reason !== undefined && { reason }),
          ...(providerExecuted.has(approvalId)
            ? { providerExecuted: true }
            : {}),
        })),
        ...outputs.map(({ toolCallId, toolName, output }) =>
          withToolDetails(
            { type: "tool-result" as const, toolCallId, toolName, output },
            callDetails.get(toolCallId) ?? {},
          ),
        ),
      ],
    },
  };
}
