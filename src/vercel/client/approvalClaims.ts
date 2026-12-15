import { omitUndefined } from "../../shared.js";
import type { ToolResultOutput } from "@ai-sdk/provider-utils";
import type {
  ModelMessage,
  Tool,
  ToolExecutionOptions,
  ToolResultPart,
  ToolSet,
} from "ai";
import { createToolModelOutput } from "ai/internal";
import {
  loadStoredToolOutputs,
  serializeMessage,
  toModelMessage,
} from "../mapping.js";
import { inlineBudget } from "../fileMaterialization.js";
import {
  resultDetails,
  withToolDetails,
  type ToolDetails,
} from "../../streaming/toolDetails.js";
import {
  encodeToolJsonInMessages,
  sendToolJson,
} from "../../streaming/toolJson.js";
import { isAsyncIterable, yieldsOutputs } from "./createTool.js";
import type { ApprovalDecision } from "./search.js";
import { APPROVED, MUTATION, type Approved } from "./durable.js";
import type { ActionCtx, AgentComponent } from "./types.js";

export const STARTED_ELSEWHERE =
  "This approved call was started by an earlier generation that saved no result, so it was not run again. It may have taken effect.";
export const SECOND_CALL =
  "An approval continuation's agent.start args run one AI SDK call: call agent.start again to run another";

/**
 * An approval continuation's approved calls, which the AI SDK runs before the
 * first step: each is claimed before its tool runs, and every result the SDK
 * gives before the first step goes in the row holding its decision before
 * the model is called, so a retry or another continuation finds it. Only the
 * first AI SDK call on the args runs them: a later one is refused.
 */
export function approvalClaims(
  ctx: ActionCtx,
  component: AgentComponent,
  {
    threadId,
    generationId,
    initialMessages,
    turn,
    decisions,
    savedCalls,
    onSaveMessages,
  }: {
    threadId: string;
    generationId: string;
    /**
     * The messages the AI SDK is given. It runs approved calls on this array
     * itself, and each step's calls on an array of their own.
     */
    initialMessages: ModelMessage[];
    /** A turn's generation's handle and generation: none for a plain one. */
    turn: { handle: string; generation: number } | undefined;
    /** By the call's id: the decided calls with no result yet. */
    decisions: Map<string, ApprovalDecision>;
    savedCalls: Map<string, ToolDetails> | undefined;
    onSaveMessages: string | undefined;
  },
) {
  // By the AI SDK's first step's options, which each of its prepareSteps gets.
  const answers = new WeakMap<object, Promise<ModelMessage[]>>();
  const begun = new Set<string>();
  // Each approved call's result as the AI SDK gives it to the model, until
  // it is saved.
  const ran = new Map<string, ToolResultPart>();
  // By the call's id: what failed outside its tool's run, a claim that
  // didn't commit or a conversion of a result it gave. It fails the AI SDK
  // call instead of being saved as the call's result.
  const failed = new Map<string, unknown>();
  // By the call's id: the kind of tool it was claimed as.
  const kinds = new Map<string, "execute" | "mutation">();

  // Resolves to the result to reuse, or to the claim this generation runs the
  // call under.
  const claimCall = async (
    decision: ApprovalDecision,
    toolCallId: string,
    kind: "execute" | "mutation",
  ): Promise<
    { output: unknown; modelOutput: ToolResultOutput } | { keyed: boolean }
  > => {
    // The SDK keeps a thrown string as the result's text as it is, where an
    // Error's would gain an "Error: " prefix.
    if (begun.has(toolCallId)) throw SECOND_CALL;
    begun.add(toolCallId);
    kinds.set(toolCallId, kind);
    const claim = await ctx
      .runMutation(
        component.messages.claimApproval,
        omitUndefined({
          tool: kind,
          threadId,
          approvalId: decision.approvalId,
          toolCallId,
          messageId: decision.messageId,
          generationId,
          turn: turn?.handle,
          generation: turn?.generation,
        }),
      )
      .catch((error: unknown) => {
        failed.set(toolCallId, error);
        throw error;
      });
    if (claim.kind === "run") return { keyed: claim.keyed };
    if (claim.kind === "refused") throw STARTED_ELSEWHERE;
    // The saved result may keep its value in file storage. A failed read of
    // that file is not the tool's error: recorded in `failed`, it fails the
    // AI SDK call, where the execute wrapper's catch would save it as the
    // call's result and give it to the model.
    const [saved] = await loadStoredToolOutputs(ctx, component, [
      { message: { role: "tool" as const, content: [claim.part] } },
    ]).catch((error: unknown) => {
      failed.set(toolCallId, error);
      throw error;
    });
    const [part] = toModelMessage(saved.message).content as ToolResultPart[];
    const modelOutput = part.output;
    if (modelOutput.type === "error-text") throw modelOutput.value;
    return {
      output: "value" in modelOutput ? modelOutput.value : undefined,
      modelOutput,
    };
  };
  const decisionOf = (options: ToolExecutionOptions<any>) =>
    options.messages === initialMessages
      ? decisions.get(options.toolCallId)
      : undefined;

  // A `ToolSet` value, not `Tool`: the AI SDK types a tool without an output
  // as `outputSchema?: undefined`, which `Tool`'s `outputSchema?:
  // FlexibleSchema` rejects under `exactOptionalPropertyTypes`.
  const claimed = (
    toolName: string,
    tool: ToolSet[string],
  ): ToolSet[string] => {
    const execute = tool.execute;
    if (!execute) return tool;
    // The AI SDK's own conversion of what this generation's run or claim
    // gave to what the model sees. A reused result is its row's already, and
    // a refused second call leaves the first call's result.
    const keep = async (
      toolCallId: string,
      input: unknown,
      output: unknown,
      errorMode: "none" | "text",
    ) => {
      if (failed.has(toolCallId)) return;
      if (errorMode === "text" && output === SECOND_CALL) return;
      try {
        ran.set(toolCallId, {
          type: "tool-result",
          toolCallId,
          toolName,
          output: await createToolModelOutput({
            toolCallId,
            input,
            output,
            tool,
            errorMode,
          }),
        });
      } catch (error) {
        failed.set(toolCallId, error);
      }
    };
    const toModelOutput = tool.toModelOutput;
    const kind = MUTATION in tool ? "mutation" : "execute";
    const approvedOptions = (
      decision: ApprovalDecision,
      options: ToolExecutionOptions<any>,
      keyed: boolean,
    ) => ({
      ...options,
      [APPROVED]: {
        approvalId: decision.approvalId,
        generationId,
        keyed,
      } satisfies Approved,
    });
    // A reused result's stored model output, for its one execution.
    const replayed = new Map<string, ToolResultOutput>();
    const reuse = (
      toolCallId: string,
      claim: { output: unknown; modelOutput: ToolResultOutput },
    ) => {
      if (toModelOutput) replayed.set(toolCallId, claim.modelOutput);
      return claim.output;
    };
    return {
      ...tool,
      execute: yieldsOutputs(execute)
        ? async function* (
            this: Tool,
            input: unknown,
            options: ToolExecutionOptions<any>,
          ) {
            const decision = decisionOf(options);
            if (!decision) {
              yield* execute.call(
                this,
                input,
                options,
              ) as AsyncIterable<unknown>;
              return;
            }
            let last: unknown;
            try {
              const claim = await claimCall(decision, options.toolCallId, kind);
              if ("output" in claim) {
                yield reuse(options.toolCallId, claim);
                return;
              }
              for await (const output of execute.call(
                this,
                input,
                approvedOptions(decision, options, claim.keyed),
              ) as AsyncIterable<unknown>) {
                last = output;
                yield output;
              }
            } catch (error) {
              await keep(options.toolCallId, input, error, "text");
              throw error;
            }
            await keep(options.toolCallId, input, last, "none");
          }
        : (function (
            this: Tool,
            input: unknown,
            options: ToolExecutionOptions<any>,
          ) {
            const decision = decisionOf(options);
            if (!decision) return execute.call(this, input, options);
            return claimCall(decision, options.toolCallId, kind)
              .then(async (claim) => {
                if ("output" in claim) return reuse(options.toolCallId, claim);
                const result = execute.call(
                  this,
                  input,
                  approvedOptions(decision, options, claim.keyed),
                );
                let output: unknown;
                if (isAsyncIterable(result)) {
                  // Read here, as the SDK would have, since what it gets is
                  // a promise: only the last output reaches it.
                  for await (const each of result) output = each;
                } else {
                  output = await result;
                }
                await keep(options.toolCallId, input, output, "none");
                return output;
              })
              .catch(async (error: unknown) => {
                await keep(options.toolCallId, input, error, "text");
                throw error;
              });
          } as typeof execute),
      ...(toModelOutput
        ? {
            toModelOutput(
              this: Tool,
              options: Parameters<typeof toModelOutput>[0],
            ) {
              const stored = replayed.get(options.toolCallId);
              replayed.delete(options.toolCallId);
              return stored ?? toModelOutput.call(this, options);
            },
          }
        : {}),
    } as Tool;
  };

  const saveAnswers = async (responseMessages: ModelMessage[]) => {
    const answered: ToolResultPart[] = [];
    const left = responseMessages.flatMap((message): ModelMessage[] => {
      if (message.role !== "tool") return [message];
      const content = message.content.filter((part) => {
        if (part.type !== "tool-result" || !decisions.has(part.toolCallId))
          return true;
        if (failed.has(part.toolCallId)) return false;
        if (
          part.output.type === "error-text" &&
          part.output.value === SECOND_CALL
        ) {
          throw new Error(SECOND_CALL);
        }
        answered.push(part);
        ran.delete(part.toolCallId);
        return false;
      });
      return content.length ? [{ ...message, content }] : [];
    });
    if (answered.length) await save(answered);
    const [error] = failed.values();
    if (failed.size) throw error;
    return left;
  };
  const save = async (answered: ToolResultPart[]) => {
    // `answerApprovals` puts each result in its decision's row, so the
    // results of one row share its inline budget.
    const budgets = new Map(
      answered.map((part) => [
        decisions.get(part.toolCallId)!.messageId,
        inlineBudget(),
      ]),
    );
    const results = await Promise.all(
      answered.map(async (part) => {
        const { approvalId, messageId } = decisions.get(part.toolCallId)!;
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
          budgets.get(messageId),
        );
        return {
          approvalId,
          messageId,
          message,
          tool: kinds.get(part.toolCallId),
          ...(fileIds?.length ? { fileIds } : {}),
        };
      }),
    );
    await sendToolJson(results, encodeToolJsonInMessages, (encoded) =>
      ctx.runMutation(component.messages.answerApprovals, {
        threadId,
        generationId,
        turn: turn?.handle,
        generation: turn?.generation,
        onSaveMessages,
        results: encoded.map(({ message, ...result }) => ({
          ...result,
          part: (message.content as [unknown])[0],
        })),
      } as never),
    );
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
     * Saves the results the SDK gave before its first step in their
     * decisions' rows, once per AI SDK call, and returns what is left of
     * those messages for the step.
     */
    answer: (step: { responseMessages: ModelMessage[] }) => {
      const answering = answers.get(step) ?? saveAnswers(step.responseMessages);
      answers.set(step, answering);
      return answering;
    },
    /**
     * Saves the results the claimed tools kept that answer has not: a job
     * whose own prepareStep replaced the one that calls answer saves them
     * with its first step.
     */
    answerRan: async () => {
      if (ran.size || failed.size)
        await saveAnswers([{ role: "tool", content: [...ran.values()] }]);
    },
  };
}
