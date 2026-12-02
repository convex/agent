import type { ToolResultOutput } from "@ai-sdk/provider-utils";
import type {
  ModelMessage,
  Tool,
  ToolExecutionOptions,
  ToolResultPart,
  ToolSet,
} from "ai";
import { serializeMessage, toModelMessage } from "../mapping.js";
import {
  resultDetails,
  withToolDetails,
  type ToolDetails,
} from "../../streaming/toolDetails.js";
import {
  encodeToolJsonInMessages,
  sendToolJson,
} from "../../streaming/toolJson.js";
import type { ApprovalDecision } from "./search.js";
import type { ActionCtx, AgentComponent } from "./types.js";

export const STARTED_ELSEWHERE =
  "This approved call was started by an earlier generation that saved no result, so it was not run again. It may have taken effect.";

/**
 * An approval continuation's approved calls, which the AI SDK runs before the
 * first step: each is claimed before its tool runs, and every result the SDK
 * gives before the first step goes in the row holding its decision before
 * the model is called, so a retry or another continuation finds it.
 */
export function approvalClaims(
  ctx: ActionCtx,
  component: AgentComponent,
  {
    threadId,
    generationId,
    decisions,
    savedCalls,
    onSaveMessages,
  }: {
    threadId: string;
    generationId: string;
    /** By the call's id. */
    decisions: Map<string, ApprovalDecision>;
    savedCalls: Map<string, ToolDetails> | undefined;
    onSaveMessages: string | undefined;
  },
) {
  let answering: Promise<ModelMessage[]> | undefined;
  // A reused result, which the tool's toModelOutput gives back as stored.
  const known = new Map<string, ToolResultOutput>();

  const claimed = (tool: Tool): Tool => {
    const execute = tool.execute;
    if (!execute) return tool;
    const toModelOutput = tool.toModelOutput;
    return {
      ...tool,
      execute: function (
        this: Tool,
        input: unknown,
        options: ToolExecutionOptions<any>,
      ) {
        const decision = decisions.get(options.toolCallId);
        // Later steps' calls aren't approved ones, even with a reused id.
        if (!decision || answering) {
          return execute.call(this, input, options);
        }
        return ctx
          .runMutation(component.messages.claimApproval, {
            threadId,
            approvalId: decision.approvalId,
            toolCallId: options.toolCallId,
            messageId: decision.messageId,
            generationId,
          })
          .then((claim) => {
            if (claim.kind === "run") return execute.call(this, input, options);
            // The SDK keeps a rejected string as the result's text as it is,
            // where an Error's would gain an "Error: " prefix.
            if (claim.kind === "refused") {
              return Promise.reject(STARTED_ELSEWHERE);
            }
            const [part] = toModelMessage({
              role: "tool",
              content: [claim.part],
            }).content as ToolResultPart[];
            const output = part.output;
            if (output.type === "error-text") {
              return Promise.reject(output.value);
            }
            known.set(options.toolCallId, output);
            return "value" in output ? output.value : undefined;
          });
      } as typeof execute,
      ...(toModelOutput
        ? {
            toModelOutput(
              this: Tool,
              options: Parameters<typeof toModelOutput>[0],
            ) {
              return (
                known.get(options.toolCallId) ??
                toModelOutput.call(this, options)
              );
            },
          }
        : {}),
    } as Tool;
  };

  return {
    tools: (tools: ToolSet | undefined) =>
      tools &&
      (Object.fromEntries(
        Object.entries(tools).map(([name, tool]) => [name, claimed(tool)]),
      ) as ToolSet),
    /**
     * Saves the results the SDK gave before the first step in their decisions'
     * rows, once, and returns what is left of those messages for the step.
     */
    answer: (responseMessages: ModelMessage[]) =>
      (answering ??= (async () => {
        const answered: ToolResultPart[] = [];
        const left = responseMessages.flatMap((message): ModelMessage[] => {
          if (message.role !== "tool") return [message];
          const content = message.content.filter((part) => {
            if (part.type !== "tool-result" || !decisions.has(part.toolCallId))
              return true;
            answered.push(part);
            return false;
          });
          return content.length ? [{ ...message, content }] : [];
        });
        if (answered.length === 0) return left;
        const results = await Promise.all(
          answered.map(async (part) => {
            const { message, fileIds } = await serializeMessage(
              ctx,
              component,
              {
                role: "tool",
                content: [
                  withToolDetails(
                    part,
                    resultDetails(savedCalls?.get(part.toolCallId) ?? {}),
                  ),
                ],
              },
            );
            return {
              ...decisions.get(part.toolCallId)!,
              message,
              ...(fileIds?.length ? { fileIds } : {}),
            };
          }),
        );
        await sendToolJson(results, encodeToolJsonInMessages, (encoded) =>
          ctx.runMutation(component.messages.answerApprovals, {
            threadId,
            generationId,
            onSaveMessages,
            results: encoded.map(({ message, ...result }) => ({
              ...result,
              part: (message.content as [unknown])[0],
            })),
          } as never),
        );
        return left;
      })()),
  };
}
