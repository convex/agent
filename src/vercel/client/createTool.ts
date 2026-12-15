import { omitUndefined } from "../../shared.js";
import type { JSONObject, LanguageModelV4Content } from "@ai-sdk/provider";
import type {
  Context,
  Experimental_SandboxSession,
  ToolResultOutput,
} from "@ai-sdk/provider-utils";
import type {
  FlexibleSchema,
  ModelMessage,
  Tool,
  ToolApprovalStatus,
  ToolExecutionOptions,
  ToolSet,
} from "ai";
import { jsonSchema, tool } from "ai";
import { createToolModelOutput, resolveToolApproval } from "ai/internal";
import type {
  DefaultFunctionArgs,
  FunctionReference,
  GenericActionCtx,
  GenericDataModel,
} from "convex/server";
import type { ProviderOptions } from "../../validators.js";
import type { Agent } from "../index.js";
import { createFunctionHandle } from "convex/server";
import {
  acceptedContent,
  APPROVED,
  callsIn,
  GENERATION,
  recordable,
  MUTATION,
  type Approved,
  type GenerationState,
  type RecordedOutputs,
  type SavedStep,
  type StepReplay,
} from "./durable.js";

const MIGRATION_URL = "node_modules/@convex-dev/agent/MIGRATION.md";
const warnedDeprecations = new Set<string>();
function warnDeprecation(key: string, message: string) {
  if (!warnedDeprecations.has(key)) {
    warnedDeprecations.add(key);
    console.warn(`[@convex-dev/agent] ${message}\n  See: ${MIGRATION_URL}`);
  }
}

/** The AI SDK's test for an execute result whose outputs it reads. */
export const isAsyncIterable = (
  value: unknown,
): value is AsyncIterable<unknown> =>
  value != null &&
  typeof (value as AsyncIterable<unknown>)[Symbol.asyncIterator] === "function";

/**
 * Whether a tool's execute yields its outputs, so the AI SDK gives each as a
 * preliminary result and the last as the result. An async generator
 * function's prototype is the prototype of every generator it returns, so the
 * SDK's test on it answers before execute is called.
 */
export const yieldsOutputs = (execute: (...args: never[]) => unknown) =>
  isAsyncIterable(execute.prototype);

export type ToolCtx<DataModel extends GenericDataModel = GenericDataModel> =
  GenericActionCtx<DataModel> & {
    agent?: Agent;
    userId?: string;
    threadId?: string;
    promptMessageId?: string;
  };

export type AgentToolExecutionOptions<TOOL_CONTEXT extends Context = Context> =
  ToolExecutionOptions<TOOL_CONTEXT>;

/**
 * Function that is called to determine if the tool needs approval before it can be executed.
 */
export type ToolNeedsApprovalFunctionCtx<
  INPUT,
  Ctx extends ToolCtx = ToolCtx,
  TOOL_CONTEXT extends Context = Context,
> = (
  ctx: Ctx,
  input: INPUT,
  options: {
    /**
     * The ID of the tool call. You can use it e.g. when sending tool-call related information with stream data.
     */
    toolCallId: string;
    /**
     * Messages that were sent to the language model to initiate the response that contained the tool call.
     * The messages **do not** include the system prompt nor the assistant response that contained the tool call.
     */
    messages: ModelMessage[];
    /**
     * Additional context.
     *
     * Experimental (can break in patch releases).
     */
    context: TOOL_CONTEXT;
  },
) => boolean | PromiseLike<boolean>;

export type ToolExecuteFunctionCtx<
  INPUT,
  OUTPUT,
  Ctx extends ToolCtx = ToolCtx,
  TOOL_CONTEXT extends Context = Context,
> = (
  ctx: Ctx,
  input: INPUT,
  options: AgentToolExecutionOptions<TOOL_CONTEXT> & {
    /**
     * A key for this call, to pass to an API like Stripe or Resend so it ignores
     * a repeat. A retry of a durable generation runs the same call again with
     * the same key. Throws in a plain generation, unless the call was approved:
     * there a retry asks the model again, and gets calls with new ids.
     */
    idempotencyKey: () => Promise<string>;
  },
) => AsyncIterable<OUTPUT> | PromiseLike<OUTPUT>;

type NeverOptional<N, T> = 0 extends 1 & N
  ? Partial<T>
  : [N] extends [never]
    ? Partial<Record<keyof T, undefined>>
    : T;

/**
 * Error message type for deprecated 'handler' property.
 * Using a string literal type causes TypeScript to show this message in errors.
 */
type HANDLER_REMOVED_ERROR =
  "⚠️ 'handler' was removed in @convex-dev/agent v0.6.0. Rename to 'execute'. See: node_modules/@convex-dev/agent/MIGRATION.md";

type MutationArgsOf<INPUT, ARGS> = (
  input: INPUT,
  ids: { userId?: string; threadId?: string },
) => NoInfer<ARGS>;

export type ToolOutputPropertiesCtx<
  INPUT,
  OUTPUT,
  Ctx extends ToolCtx = ToolCtx,
  TOOL_CONTEXT extends Context = Context,
  ARGS extends DefaultFunctionArgs = DefaultFunctionArgs,
> = NeverOptional<
  OUTPUT,
  {
    outputSchema?: FlexibleSchema<OUTPUT>;
    /**
     * @deprecated Removed in v0.6.0. Use `execute` instead.
     */
    handler?: HANDLER_REMOVED_ERROR;
  } & (
    | {
        /**
         * An async function that is called with the arguments from the tool call and produces a result.
         * If `execute` is not provided, the tool will not be executed automatically.
         *
         * @param input - The input of the tool call.
         * @param options.abortSignal - A signal that can be used to abort the tool call.
         */
        execute?: ToolExecuteFunctionCtx<INPUT, OUTPUT, Ctx, TOOL_CONTEXT>;
        mutation?: never;
        mutationArgs?: never;
      }
    | ({
        /**
         * In place of `execute`: the one mutation a call runs, whose return is
         * the call's output. In a durable generation it runs once per call,
         * whichever attempt runs the call, and a retry gets its recorded
         * result.
         */
        mutation: FunctionReference<
          "mutation",
          "public" | "internal",
          ARGS,
          OUTPUT
        >;
        execute?: never;
      } & ([INPUT] extends [ARGS]
        ? {
            /**
             * The mutation's args, from the call's input and the generation's
             * user and thread: the input if left out. A durable job runs
             * without the caller's `ctx.auth`: pass the user here.
             */
            mutationArgs?: MutationArgsOf<INPUT, ARGS>;
          }
        : {
            /**
             * The mutation's args, from the call's input and the generation's
             * user and thread. A durable job runs without the caller's
             * `ctx.auth`: pass the user here.
             */
            mutationArgs: MutationArgsOf<INPUT, ARGS>;
          }))
  )
>;

/**
 * Error message type for deprecated 'args' property.
 * Using a string literal type causes TypeScript to show this message in errors.
 */
type ARGS_REMOVED_ERROR =
  "⚠️ 'args' was removed in @convex-dev/agent v0.6.0. Rename to 'inputSchema'. See: node_modules/@convex-dev/agent/MIGRATION.md";

export type ToolInputProperties<INPUT> = {
  /**
   * The schema of the input that the tool expects.
   * The language model will use this to generate the input.
   * It is also used to validate the output of the language model.
   *
   * You can use descriptions on the schema properties to make the input understandable for the language model.
   */
  inputSchema: FlexibleSchema<INPUT>;
  /**
   * @deprecated Removed in v0.6.0. Use `inputSchema` instead.
   */
  args?: ARGS_REMOVED_ERROR;
};

/**
 * This is a wrapper around the ai.tool function that adds extra context to the
 * tool call, including the action context, userId, threadId, and promptMessageId.
 * @param tool The tool. See https://sdk.vercel.ai/docs/ai-sdk-core/tools-and-tool-calling
 * Currently contains deprecated parameters `args` and `handler` to maintain backwards compatibility
 * but these will be removed in the future. Use `inputSchema` and `execute` instead, respectively.
 *
 * @returns A tool to be used with the AI SDK.
 */
export function createTool<
  INPUT,
  OUTPUT,
  Ctx extends ToolCtx = ToolCtx,
  TOOL_CONTEXT extends Context = Context,
  ARGS extends DefaultFunctionArgs = DefaultFunctionArgs,
>(
  def: {
    /**
     * An optional description of what the tool does.
     * Will be used by the language model to decide whether to use the tool.
     * Not used for provider-defined tools.
     */
    description?:
      | string
      | ((options: {
          context: NoInfer<TOOL_CONTEXT>;
          experimental_sandbox?: Experimental_SandboxSession;
        }) => string);
    /**
     * An optional title of the tool.
     */
    title?: string;
    /**
     * Additional provider-specific metadata. They are passed through
     * to the provider from the AI SDK and enable provider-specific
     * functionality that can be fully encapsulated in the provider.
     */
    providerOptions?: ProviderOptions;
    metadata?: JSONObject;
    contextSchema?: FlexibleSchema<TOOL_CONTEXT>;
  } & ToolInputProperties<INPUT> & {
      /**
       * An optional list of input examples that show the language
       * model what the input should look like.
       */
      inputExamples?: Array<{
        input: NoInfer<INPUT>;
      }>;
      /**
       * Whether the tool needs approval before it can be executed.
       */
      needsApproval?:
        | boolean
        | ToolNeedsApprovalFunctionCtx<
            [INPUT] extends [never] ? unknown : INPUT,
            Ctx,
            TOOL_CONTEXT
          >;
      /**
       * Strict mode setting for the tool.
       *
       * Providers that support strict mode will use this setting to determine
       * how the input should be generated. Strict mode will always produce
       * valid inputs, but it might limit what input schemas are supported.
       */
      strict?: boolean;
      /**
       * Provide the context to use, e.g. when defining the tool at runtime.
       */
      ctx?: Ctx;
      /**
       * Optional function that is called when the argument streaming starts.
       * Only called when the tool is used in a streaming context.
       */
      onInputStart?: (
        ctx: Ctx,
        options: AgentToolExecutionOptions<TOOL_CONTEXT>,
      ) => void | PromiseLike<void>;
      /**
       * Optional function that is called when an argument streaming delta is available.
       * Only called when the tool is used in a streaming context.
       */
      onInputDelta?: (
        ctx: Ctx,
        options: {
          inputTextDelta: string;
        } & AgentToolExecutionOptions<TOOL_CONTEXT>,
      ) => void | PromiseLike<void>;
      /**
       * Optional function that is called when a tool call can be started,
       * even if the execute function is not provided.
       */
      onInputAvailable?: (
        ctx: Ctx,
        options: {
          input: [INPUT] extends [never] ? unknown : INPUT;
        } & AgentToolExecutionOptions<TOOL_CONTEXT>,
      ) => void | PromiseLike<void>;
    } & ToolOutputPropertiesCtx<INPUT, OUTPUT, Ctx, TOOL_CONTEXT, ARGS> & {
      /**
       * Optional conversion function that maps the tool result to an output that can be used by the language model.
       *
       * If not provided, the tool result will be sent as a JSON object.
       */
      toModelOutput?: (
        ctx: Ctx,
        options: {
          /**
           * The ID of the tool call. You can use it e.g. when sending tool-call related information with stream data.
           */
          toolCallId: string;
          /**
           * The input of the tool call.
           */
          input: [INPUT] extends [never] ? unknown : INPUT;
          /**
           * The output of the tool call.
           */
          output: 0 extends 1 & OUTPUT
            ? any
            : [OUTPUT] extends [never]
              ? any
              : NoInfer<OUTPUT>;
        },
      ) => ToolResultOutput | PromiseLike<ToolResultOutput>;
    },
): Tool<INPUT, OUTPUT, TOOL_CONTEXT> {
  const mutation = def.mutation;
  // Runtime backwards compat - types will show errors but runtime still works
  const inputSchema = def.inputSchema ?? (def as any).args;
  if (!inputSchema)
    throw new Error("To use a Convex tool, you must provide an `inputSchema`");

  if ((def as any).args && !def.inputSchema) {
    warnDeprecation(
      "createTool.args",
      "createTool: 'args' is deprecated. Use 'inputSchema' instead.",
    );
  }
  if ((def as any).handler && !def.execute) {
    warnDeprecation(
      "createTool.handler",
      "createTool: 'handler' is deprecated. Use 'execute' instead.",
    );
  }

  if (mutation && (def.execute || (def as any).handler)) {
    throw new Error("A tool takes mutation or execute, not both");
  }
  const executeHandler:
    | ToolExecuteFunctionCtx<INPUT, OUTPUT, Ctx, TOOL_CONTEXT>
    | undefined =
    def.execute ??
    (def as any).handler ??
    (mutation &&
      ((ctx: Ctx, input: INPUT, options: ToolExecutionOptions<TOOL_CONTEXT>) =>
        runRecorded(
          ctx,
          options,
          mutation,
          def.mutationArgs
            ? def.mutationArgs(
                input,
                omitUndefined({
                  userId: ctx.userId,
                  threadId: ctx.threadId,
                }),
              )
            : input,
        ) as Promise<OUTPUT>));
  if (!executeHandler && def.needsApproval) {
    throw new Error(
      "A client tool (one without execute) cannot need approval." +
        " Ask the user in the client before calling addToolOutput.",
    );
  }

  function withCtx(
    this: Tool<INPUT, OUTPUT, TOOL_CONTEXT>,
    input: INPUT,
    options: ToolExecutionOptions<TOOL_CONTEXT>,
  ) {
    if (!getCtx(this)) {
      throw new Error(
        "To use a Convex tool, you must either provide the ctx" +
          " at definition time (dynamically in an action), or use the Agent to" +
          " call it (which injects the ctx, userId and threadId)",
      );
    }
    return executeHandler!.call(this, getCtx(this), input, {
      ...options,
      idempotencyKey: keyOf(getCtx(this), options),
    });
  }

  const t = tool<INPUT, OUTPUT, TOOL_CONTEXT>({
    type: "function",
    __acceptsCtx: true,
    ...(def.ctx !== undefined && { ctx: def.ctx }),
    ...(def.description !== undefined && { description: def.description }),
    ...(def.title !== undefined && { title: def.title }),
    ...(def.providerOptions !== undefined && {
      providerOptions: def.providerOptions,
    }),
    ...(def.metadata !== undefined && { metadata: def.metadata }),
    inputSchema,
    ...(def.contextSchema !== undefined && {
      contextSchema: def.contextSchema,
    }),
    ...(def.inputExamples !== undefined && {
      inputExamples: def.inputExamples,
    }),
    needsApproval(this: Tool<INPUT, OUTPUT, TOOL_CONTEXT>, input, options) {
      const needsApproval = def.needsApproval;
      if (!needsApproval || typeof needsApproval === "boolean")
        return Boolean(needsApproval);

      if (!getCtx(this)) {
        throw new Error(
          "To use a Convex tool, you must either provide the ctx" +
            " at definition time (dynamically in an action), or use the Agent to" +
            " call it (which injects the ctx, userId and threadId)",
        );
      }
      return needsApproval(getCtx(this), input, options);
    },
    ...(def.strict !== undefined && { strict: def.strict }),
    ...(executeHandler
      ? {
          execute: yieldsOutputs(executeHandler)
            ? async function* (
                this: Tool<INPUT, OUTPUT, TOOL_CONTEXT>,
                input: INPUT,
                options: ToolExecutionOptions<TOOL_CONTEXT>,
              ) {
                yield* withCtx.call(
                  this,
                  input,
                  options,
                ) as AsyncIterable<OUTPUT>;
              }
            : withCtx,
        }
      : {}),
    ...(def.outputSchema !== undefined && {
      outputSchema: def.outputSchema,
    }),
  });
  if (mutation) {
    (t as { [MUTATION]?: true })[MUTATION] = true;
  }
  if (def.onInputStart) {
    const origOnInputStart = def.onInputStart;
    t.onInputStart = function (
      this: Tool<INPUT, OUTPUT, TOOL_CONTEXT>,
      options,
    ) {
      return origOnInputStart.call(this, getCtx(this), options);
    };
  }
  if (def.onInputDelta) {
    const origOnInputDelta = def.onInputDelta;
    t.onInputDelta = function (
      this: Tool<INPUT, OUTPUT, TOOL_CONTEXT>,
      options,
    ) {
      return origOnInputDelta.call(this, getCtx(this), options);
    };
  }
  if (def.onInputAvailable) {
    const origOnInputAvailable = def.onInputAvailable;
    t.onInputAvailable = function (
      this: Tool<INPUT, OUTPUT, TOOL_CONTEXT>,
      options,
    ) {
      return origOnInputAvailable.call(this, getCtx(this), options);
    };
  }
  if (def.toModelOutput) {
    const origToModelOutput = def.toModelOutput;
    t.toModelOutput = function (
      this: Tool<INPUT, OUTPUT, TOOL_CONTEXT>,
      options,
    ) {
      return origToModelOutput.call(this, getCtx(this), options);
    };
  }
  return t;
}

function getCtx<Ctx extends ToolCtx>(tool: any): Ctx {
  return (tool as { ctx: Ctx }).ctx;
}

/**
 * A mutation tool's call runs its one mutation, so the call is the mutation's
 * identity. In a turn's generation it goes through the component, which runs
 * it once per call and records its result in the same transaction. The key's
 * step is the one the call started in, or for an approved call, the step its
 * claim holds. A plain generation's approved call whose claim holds none runs
 * it with the caller's ctx: the caller's identity does not reach an app
 * mutation the component calls.
 */
async function runRecorded(
  ctx: ToolCtx,
  options: ToolExecutionOptions<any>,
  ref: FunctionReference<"mutation", "public" | "internal">,
  args: unknown,
): Promise<unknown> {
  const generation = (ctx as { [GENERATION]?: GenerationState })[GENERATION];
  const at = callAtOf(generation, options);
  switch (at.kind) {
    case "caller":
      return ctx.runMutation(ref, args as DefaultFunctionArgs);
    case "component":
      return ctx.runMutation(at.generation.component.generations.runMutation, {
        ...at.args,
        mutation: await createFunctionHandle(ref),
        args,
        content: await recordedContent(ctx, at.generation, options.toolCallId),
      });
  }
}

/** Where a call's mutation is recorded, as the component's `vCallAt` names it. */
type CallAt =
  | {
      kind: "component";
      generation: GenerationState;
      args: {
        threadId: string;
        turn?: string;
        generation?: number;
        step?: number;
        approvalId?: string;
        generationId?: string;
        toolCallId: string;
      };
    }
  /** A plain generation's call: it runs its mutation with the caller's ctx. */
  | { kind: "caller" };

/**
 * Where the component records a call's mutation, for its run and for a read
 * of what it recorded: an approved call's claim's step, or the step the call
 * started in.
 */
function callAtOf(
  generation: GenerationState | undefined,
  options: ToolExecutionOptions<any>,
): CallAt {
  if (generation === undefined) return { kind: "caller" };
  const approved = (options as { [APPROVED]?: Approved })[APPROVED];
  const { threadId, turn, step } = generation;
  const args = {
    threadId,
    ...(turn !== undefined && {
      turn: turn.handle,
      generation: turn.generation,
    }),
    toolCallId: options.toolCallId,
  };
  if (approved !== undefined) {
    if (!approved.keyed && turn === undefined) return { kind: "caller" };
    return {
      kind: "component",
      generation,
      args: {
        ...args,
        approvalId: approved.approvalId,
        generationId: approved.generationId,
      },
    };
  }
  if (turn === undefined || step === undefined) return { kind: "caller" };
  return { kind: "component", generation, args: { ...args, step } };
}

/** What the call's mutation recorded, wherever the component recorded it. */
async function recordOf(
  ctx: Pick<ToolCtx, "runMutation">,
  generation: GenerationState,
  options: ToolExecutionOptions<any>,
): Promise<{ output: unknown } | null> {
  const at = callAtOf(generation, options);
  switch (at.kind) {
    case "caller":
      return null;
    case "component":
      return ctx.runMutation(
        generation.component.generations.recordedOutput,
        at.args,
      );
  }
}

/** The step's content as a call's record keeps it: what a retry replays. */
const recordedContent = (
  ctx: ToolCtx,
  generation: GenerationState,
  toolCallId: string,
) =>
  recordable(
    ctx,
    generation.component,
    acceptedContent(
      generation,
      (id) => id === toolCallId || generation.ran.has(id),
    ),
  );

/** A call's options.idempotencyKey, for the step the call started in. */
function keyOf(
  ctx: ToolCtx,
  options: ToolExecutionOptions<any>,
): () => Promise<string> {
  const generation = (ctx as { [GENERATION]?: GenerationState })[GENERATION];
  const approved = (options as { [APPROVED]?: Approved })[APPROVED];
  const step = generation?.step;
  return async () => {
    if (generation && approved) {
      return `${generation.threadId}:${approved.approvalId}`;
    }
    if (!generation?.turn || step === undefined) {
      throw new Error(
        "idempotencyKey needs a durable generation: a retry of a plain one asks the model for new calls. Start the reply with saveMessage's generate.",
      );
    }
    const { component, threadId, turn } = generation;
    return ctx.runMutation(component.generations.callKey, {
      threadId,
      turn: turn.handle,
      generation: turn.generation,
      step,
      toolCallId: options.toolCallId,
      content: await recordedContent(ctx, generation, options.toolCallId),
    });
  };
}

/** What an earlier attempt has for a call of the running step. */
type CallReplay =
  /** A replayed step's call: what it gave the model, from its saved rows. */
  | { kind: "saved"; output: ToolResultOutput }
  /** A replayed step's call that ran, whose saved result was deleted. */
  | { kind: "deleted" }
  /** A replayed step's call its saved rows left waiting for approval. */
  | { kind: "awaitingApproval" }
  /**
   * A replayed step's call its saved rows left waiting for the client's
   * output, without asking approval or approved by a policy: it never ran.
   */
  | { kind: "awaitingOutput" }
  /** The open step's call whose mutation committed: what it returned. */
  | { kind: "recorded"; output: unknown }
  /**
   * An approved call, run under its claim: its claim holds what an earlier
   * attempt's mutation recorded, if one committed.
   */
  | { kind: "claimed" }
  /** A call no earlier attempt ran. */
  | { kind: "none" };

export function callReplay(replay: StepReplay, toolCallId: string): CallReplay {
  switch (replay.kind) {
    case "approved":
      return { kind: "claimed" };
    case "saved": {
      const output = replay.step.outputs.get(toolCallId);
      if (output !== undefined) return { kind: "saved", output };
      if (replay.step.awaitingApproval.has(toolCallId)) {
        return { kind: "awaitingApproval" };
      }
      if (replay.step.awaitingOutput.has(toolCallId)) {
        return { kind: "awaitingOutput" };
      }
      return { kind: "deleted" };
    }
    case "open": {
      const record = replay.recorded.get(toolCallId);
      if (record !== undefined) {
        return { kind: "recorded", output: record.output };
      }
      return { kind: "none" };
    }
    case "live":
      return { kind: "none" };
  }
}

type ReplayedExecution =
  | { kind: "run" }
  | { kind: "return"; output: unknown }
  | { kind: "throw"; error: unknown };

/** What a call's execute does on a retry: only a call that never ran runs. */
export function replayedExecution(replay: CallReplay): ReplayedExecution {
  switch (replay.kind) {
    case "none":
    case "awaitingOutput":
    case "claimed":
      return { kind: "run" };
    case "recorded":
      return { kind: "return", output: replay.output };
    case "saved":
      return savedExecution(replay.output);
    case "deleted":
      return {
        kind: "throw",
        error: new Error("The saved result of this call was deleted"),
      };
    case "awaitingApproval":
      // Never reached: replayedToolApproval asks a waiting call again, and
      // the SDK runs no call that waits for approval.
      return {
        kind: "throw",
        error: new Error("A call waiting for approval isn't run"),
      };
  }
}

/**
 * A saved result as the call's execute gives it back. An error returns too:
 * the SDK formats a thrown error itself, without toModelOutput, which gives
 * the model the saved output. The replayed step then makes its result an
 * error again, in start.ts's restoreSavedStep.
 */
function savedExecution(output: ToolResultOutput): ReplayedExecution {
  switch (output.type) {
    case "text":
    case "json":
    case "content":
    case "error-text":
    case "error-json":
      return { kind: "return", output: output.value };
    case "execution-denied":
      // A denial has no value: toolApproval gives it again before execute.
      return { kind: "return", output: undefined };
  }
}

export function wrapTools(
  ctx: ToolCtx,
  generation: GenerationState,
  ...toolSets: (ToolSet | undefined)[]
): ToolSet {
  const output = {} as ToolSet;
  for (const toolSet of toolSets) {
    if (!toolSet) {
      continue;
    }
    for (const [name, tool] of Object.entries(toolSet)) {
      const own =
        tool && !(tool as any).__acceptsCtx
          ? tool
          : ({ ...tool, ctx } as unknown as Tool);
      const execute = tool?.execute;
      if (!execute) {
        output[name] = own;
        continue;
      }
      // A `ToolSet` value, not `Tool`: the AI SDK types a tool without an
      // output as `outputSchema?: undefined`, which `Tool`'s `outputSchema?:
      // FlexibleSchema` rejects under `exactOptionalPropertyTypes`.
      const out: ToolSet[string] = { ...own };
      const reruns = !(MUTATION in tool);
      // A replayed call's toModelOutput is applied once.
      out.execute = (
        yieldsOutputs(execute)
          ? async function* (
              input: unknown,
              options: ToolExecutionOptions<any>,
            ) {
              generation.ran.add(options.toolCallId);
              const replayed = replayedExecution(
                callReplay(generation.replay, options.toolCallId),
              );
              switch (replayed.kind) {
                case "return":
                  yield replayed.output;
                  return;
                case "throw":
                  throw replayed.error;
                case "run":
                  break;
              }
              if (reruns) generation.executed = true;
              yield* execute.call(
                out,
                input,
                options,
              ) as AsyncIterable<unknown>;
            }
          : function (input: unknown, options: ToolExecutionOptions<any>) {
              generation.ran.add(options.toolCallId);
              const replayed = replayedExecution(
                callReplay(generation.replay, options.toolCallId),
              );
              switch (replayed.kind) {
                case "return":
                  return Promise.resolve(replayed.output);
                case "throw":
                  return Promise.reject(replayed.error);
                case "run":
                  break;
              }
              if (reruns) generation.executed = true;
              return execute.call(out, input, options);
            }
      ) as typeof execute;
      // A saved output is given as it was saved: execute's return can't
      // carry every output type, such as `content`, back through formatting.
      const toModelOutput = tool.toModelOutput;
      out.toModelOutput = (options: ModelOutputOptions) => {
        const replay = callReplay(generation.replay, options.toolCallId);
        if (replay.kind === "saved") return replay.output;
        if (toModelOutput !== undefined) {
          return toModelOutput.call(out, options as never);
        }
        return defaultModelOutput(options);
      };
      output[name] = out;
    }
  }
  return output;
}

/**
 * The current tool's toModelOutput, for a tool that lost its execute. It is
 * bound to its tool: `createTool`'s toModelOutput reads the ctx from `this`.
 */
function formatter(tools: ToolSet, name: string) {
  if (!Object.hasOwn(tools, name)) return undefined;
  return tools[name].toModelOutput?.bind(tools[name]);
}

type ModelOutputOptions = {
  toolCallId: string;
  input: unknown;
  output: unknown;
};

/** The AI SDK's model output for a tool without toModelOutput. */
function defaultModelOutput(options: ModelOutputOptions) {
  return createToolModelOutput({
    ...options,
    tool: undefined,
    errorMode: "none",
  });
}

type ReplayPlan = {
  steps: { content: LanguageModelV4Content[] }[];
  saved: SavedStep[];
};

/**
 * What the open step's mutations recorded for its calls, by call: the open
 * step follows the saved ones in `plan.steps`.
 */
export async function recordedOutputs(
  ctx: Pick<ToolCtx, "runMutation">,
  generation: Pick<GenerationState, "component" | "threadId" | "turn">,
  plan: ReplayPlan,
  openStep: number | undefined,
): Promise<RecordedOutputs> {
  const recorded: RecordedOutputs = new Map();
  const { component, threadId, turn } = generation;
  if (turn === undefined || openStep === undefined) return recorded;
  const openSteps = plan.steps.slice(plan.saved.length);
  const calls = openSteps.flatMap((step) => callsIn(step.content));
  const records = await Promise.all(
    calls.map((call) =>
      ctx.runMutation(component.generations.recordedOutput, {
        threadId,
        turn: turn.handle,
        generation: turn.generation,
        step: openStep,
        toolCallId: call.toolCallId,
      }),
    ),
  );
  for (const [i, call] of calls.entries()) {
    const record = records[i];
    if (record !== null) recorded.set(call.toolCallId, record);
  }
  return recorded;
}

/**
 * Stand-ins for the tools an earlier attempt's calls used that this call
 * lacks, or that lost their execute. A stand-in gives a call what it gave the
 * model, or what its mutation recorded, and refuses any other. `byStep[at]`
 * names the stand-ins step `at` uses. In any other step a removed tool is
 * left out of the tool set, and a kept tool without an execute is the app's
 * own, whose calls wait for the client's output. The AI SDK decides by tool,
 * not by call, whether a call runs or waits, so a kept tool without an
 * execute is stood in for only in a step where each of its calls is
 * answered without the client. Before the first step every stand-in is in
 * the tool set, for the calls a continuation approved.
 */
export function standInTools(
  ctx: Pick<ToolCtx, "runMutation">,
  generation: GenerationState,
  plan: ReplayPlan,
  tools: ToolSet,
  recorded: RecordedOutputs,
  approvedCalls: ToolCall[],
): { tools: ToolSet; byStep: Set<string>[] } {
  const byStep = plan.steps.map((step, at) => {
    const saved: SavedStep | undefined = plan.saved[at];
    return standInNames(
      callsIn(step.content),
      tools,
      saved !== undefined
        ? { kind: "saved", step: saved }
        : { kind: "open", recorded },
    );
  });
  const approved = standInNames(approvedCalls, tools, { kind: "approved" });
  const names = new Set([...approved, ...byStep.flatMap((step) => [...step])]);
  const standIns: ToolSet = {};
  for (const name of names) {
    const standIn = tool({
      inputSchema: jsonSchema({}),
      execute: async (_input: unknown, options) => {
        generation.ran.add(options.toolCallId);
        const replay = callReplay(generation.replay, options.toolCallId);
        const replayed = replayedExecution(replay);
        switch (replayed.kind) {
          case "return":
            return replayed.output;
          case "throw":
            throw replayed.error;
          case "run": {
            const record = await recordOf(ctx, generation, options);
            if (record === null) throw unavailable(name, replay);
            return record.output;
          }
        }
      },
      toModelOutput: (options) => {
        const replay = callReplay(generation.replay, options.toolCallId);
        if (replay.kind === "saved") return replay.output;
        // A removed tool's formatting is gone and a cut-off step saved none.
        const format = formatter(tools, name);
        if (format !== undefined) return format(options as never);
        return defaultModelOutput(options);
      },
    });
    // It runs nothing: it reads what a mutation recorded, so an approved
    // call's mutation claim passes to it.
    (standIn as { [MUTATION]?: true })[MUTATION] = true;
    standIns[name] = standIn;
  }
  return { tools: standIns, byStep };
}

/** Why a stand-in has no result for a call that never ran. */
function unavailable(name: string, replay: CallReplay): Error {
  switch (replay.kind) {
    case "awaitingOutput":
      return new Error(
        `The client's output for this call never came, and the tool ${name} is no longer available`,
      );
    case "none":
    case "saved":
    case "deleted":
    case "awaitingApproval":
    case "recorded":
    case "claimed":
      return new Error(`The tool ${name} is no longer available`);
  }
}

type ToolCall = { toolCallId: string; toolName: string };

/**
 * Whether a call's output is answered without the client: what it gave the
 * model, or what its mutation recorded, under its step or its claim.
 */
function answersWithoutClient(replay: CallReplay): boolean {
  switch (replay.kind) {
    case "saved":
    case "recorded":
    case "claimed":
      return true;
    case "deleted":
    case "awaitingApproval":
    case "awaitingOutput":
    case "none":
      return false;
  }
}

/**
 * The names among `calls`, made in `replay`'s step, that a stand-in answers:
 * each removed tool's, and each kept tool's without an execute whose calls
 * are all answered without the client. A tool with an execute replays its
 * own calls.
 */
function standInNames(
  calls: ToolCall[],
  tools: ToolSet,
  replay: StepReplay,
): Set<string> {
  const names = new Set<string>();
  for (const name of new Set(calls.map((call) => call.toolName))) {
    const current = Object.hasOwn(tools, name) ? tools[name] : undefined;
    const callsOfName = calls.filter((call) => call.toolName === name);
    const standsIn =
      current === undefined ||
      (current.execute === undefined &&
        callsOfName.every((call) =>
          answersWithoutClient(callReplay(replay, call.toolCallId)),
        ));
    if (standsIn) names.add(name);
  }
  return names;
}

type ApprovalArgs = Parameters<typeof resolveToolApproval<ToolSet, Context>>[0];

/**
 * The approval the AI SDK asks of every call, whatever the app configured:
 * `toolApproval`, an entry of it, or a tool's `needsApproval`. Only a call no
 * earlier attempt ran, one it left waiting for the client's output, or an
 * approved call the SDK checks again before running it, is decided as the
 * app configured it. A saved denial is
 * given again, so the SDK sends the model that denial instead of running the
 * call's execute, and a call that asked keeps asking, under its saved
 * approval id, whatever the app's configuration now says. A call to a tool
 * without an execute never asks: the client's output is its only result, and
 * approving it would run nothing, so a request for it could never be
 * answered. As `createTool` refuses `needsApproval` on such a tool, a
 * toolApproval that asks for one fails the step before it is saved.
 */
export function replayedToolApproval(
  generation: GenerationState,
  toolApproval: ApprovalArgs["toolApproval"],
) {
  return async (
    request: Omit<ApprovalArgs, "toolApproval">,
  ): Promise<ToolApprovalStatus> => {
    const replay = callReplay(generation.replay, request.toolCall.toolCallId);
    switch (replay.kind) {
      case "saved":
        if (replay.output.type === "execution-denied") {
          return omitUndefined({
            type: "denied",
            reason: replay.output.reason,
          });
        }
        return { type: "not-applicable" };
      case "deleted":
      case "recorded":
        return { type: "not-applicable" };
      case "awaitingApproval":
        return { type: "user-approval" };
      case "none":
      case "awaitingOutput":
      case "claimed": {
        const status = await resolveToolApproval({ ...request, toolApproval });
        const { toolCall, tools } = request;
        const tool =
          tools !== undefined && Object.hasOwn(tools, toolCall.toolName)
            ? tools[toolCall.toolName]
            : undefined;
        if (
          status.type === "user-approval" &&
          toolCall.providerExecuted !== true &&
          tool !== undefined &&
          tool.execute === undefined
        ) {
          throw new Error(
            `The tool ${toolCall.toolName} has no execute, so a call to it can't wait for approval, as toolApproval asked.` +
              " Ask the user in the client before calling addToolOutput.",
          );
        }
        return status;
      }
    }
  };
}
