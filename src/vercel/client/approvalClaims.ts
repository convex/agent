import type { ToolResultOutput } from "@ai-sdk/provider-utils";
import type {
  ModelMessage,
  Tool,
  ToolExecutionOptions,
  ToolResultPart,
  ToolSet,
} from "ai";
import { createToolModelOutput } from "ai/internal";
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
export const RESTARTED =
  "This generation was restarted before it ran the approved call, so it left the call to the generation that restarted it.";
export const RESULT_DELETED =
  "This approved call already ran and its result was saved, but the message holding that result was deleted, so it was not run again.";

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
    pendingMessageId,
    stepKey,
  }: {
    threadId: string;
    generationId: string;
    /** By the call's id. */
    decisions: Map<string, ApprovalDecision>;
    savedCalls: Map<string, ToolDetails> | undefined;
    onSaveMessages: string | undefined;
    /** The generation's pending message now, undefined if it saves none. */
    pendingMessageId: () => string | undefined;
    /**
     * The step key this generation's durable mutation tools record under, so
     * claimApproval lets it replay a call an earlier attempt recorded.
     */
    stepKey: () => string | undefined;
  },
) {
  let answering: Promise<ModelMessage[]> | undefined;
  // A reused result, which the tool's toModelOutput gives back as stored.
  const known = new Map<string, ToolResultOutput>();
  // Each approved call's result as the AI SDK gives it to the model, kept by
  // the claimed tool's execute so answerRan can save it when a caller's own
  // prepareStep means answer never ran.
  const ran = new Map<string, ToolResultPart>();
  // Calls claimApproval left to the retry that restarted this generation:
  // answer keeps their error out of the decision row, where it would be
  // reused as the call's result.
  const leftToRetry = new Set<string>();

  const claimed = (toolName: string, tool: Tool): Tool => {
    const execute = tool.execute;
    if (!execute) return tool;
    const toModelOutput = tool.toModelOutput;
    const wrapper: Tool = {
      ...tool,
      execute: function (
        this: Tool,
        input: unknown,
        options: ToolExecutionOptions<any>,
      ) {
        const decision = decisions.get(options.toolCallId);
        // Later steps' calls aren't approved ones, even with a reused id.
        if (!decision || answering || ran.has(options.toolCallId)) {
          return execute.call(this, input, options);
        }
        // createToolModelOutput is the AI SDK's own conversion of a tool's
        // output or error to the result the model sees, so answerRan saves
        // what a step's prepareStep would have been given.
        const keep = async (output: unknown, errorMode: "none" | "text") => {
          ran.set(options.toolCallId, {
            type: "tool-result",
            toolCallId: options.toolCallId,
            toolName,
            output: await createToolModelOutput({
              toolCallId: options.toolCallId,
              input,
              output,
              tool: wrapper,
              errorMode,
            }),
          });
        };
        return ctx
          .runMutation(component.messages.claimApproval, {
            threadId,
            approvalId: decision.approvalId,
            toolCallId: options.toolCallId,
            messageId: decision.messageId,
            generationId,
            pendingMessageId: pendingMessageId(),
            stepKey: stepKey(),
          })
          .then((claim) => {
            if (claim.kind === "run") return execute.call(this, input, options);
            if (claim.kind === "restarted") {
              leftToRetry.add(options.toolCallId);
              throw new Error(RESTARTED);
            }
            // The SDK keeps a rejected string as the result's text as it is,
            // where an Error's would gain an "Error: " prefix.
            if (claim.kind === "refused") {
              return Promise.reject(
                claim.answered ? RESULT_DELETED : STARTED_ELSEWHERE,
              );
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
          })
          .then(
            async (output) => {
              // A streaming tool's AsyncIterable isn't its result yet, so only
              // answer from prepareStep saves it.
              if (!isAsyncIterable(output)) await keep(output, "none");
              return output;
            },
            async (error: unknown) => {
              await keep(error, "text");
              throw error;
            },
          );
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
    return wrapper;
  };

  return {
    tools: (tools: ToolSet | undefined) =>
      tools &&
      (Object.fromEntries(
        Object.entries(tools).map(([name, tool]) => [
          name,
          claimed(name, tool),
        ]),
      ) as ToolSet),
    /**
     * Saves the results the SDK gave before the first step in their decisions'
     * rows, once, and returns what is left of those messages for the step.
     */
    answer,
    /**
     * Saves the approved calls' results the claimed tools kept, unless answer
     * already ran: for agent.start callers whose own prepareStep replaced the
     * one that calls answer.
     */
    answerRan: () =>
      answer([{ role: "tool", content: [...ran.values()] }]).then(() => {}),
  };

  /**
   * Saves the results the SDK gave before the first step in their decisions'
   * rows, once, and returns what is left of those messages for the step.
   */
  function answer(responseMessages: ModelMessage[]) {
    return (answering ??= (async () => {
      const answered: ToolResultPart[] = [];
      const left = responseMessages.flatMap((message): ModelMessage[] => {
        if (message.role !== "tool") return [message];
        const content = message.content.filter((part) => {
          if (part.type !== "tool-result" || !decisions.has(part.toolCallId))
            return true;
          if (!leftToRetry.has(part.toolCallId)) answered.push(part);
          return false;
        });
        return content.length ? [{ ...message, content }] : [];
      });
      if (answered.length === 0) return left;
      const results = await Promise.all(
        answered.map(async (part) => {
          const { message, fileIds } = await serializeMessage(ctx, component, {
            role: "tool",
            content: [
              withToolDetails(
                part,
                resultDetails(savedCalls?.get(part.toolCallId) ?? {}),
              ),
            ],
          });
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
    })());
  }
}

function isAsyncIterable(value: unknown): value is AsyncIterable<unknown> {
  return (
    value != null &&
    typeof (value as AsyncIterable<unknown>)[Symbol.asyncIterator] ===
      "function"
  );
}
