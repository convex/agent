import type {
  JSONObject,
  JSONValue,
  LanguageModelV4Content,
} from "@ai-sdk/provider";
import type {
  Context,
  Experimental_SandboxSession,
  ToolResultOutput,
} from "@ai-sdk/provider-utils";
import type {
  FlexibleSchema,
  ModelMessage,
  Tool,
  ToolExecutionOptions,
  ToolSet,
} from "ai";
import { jsonSchema, tool } from "ai";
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
            ? def.mutationArgs(input, {
                userId: ctx.userId,
                threadId: ctx.threadId,
              })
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
    ctx: def.ctx,
    description: def.description,
    title: def.title,
    providerOptions: def.providerOptions,
    metadata: def.metadata,
    inputSchema,
    contextSchema: def.contextSchema,
    inputExamples: def.inputExamples,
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
    strict: def.strict,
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
    outputSchema: def.outputSchema,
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
  const approved = (options as { [APPROVED]?: Approved })[APPROVED];
  const turn = generation?.turn;
  const step = generation?.step;
  const keyed =
    generation &&
    (approved ? approved.keyed || turn : turn && step !== undefined);
  if (!keyed) return ctx.runMutation(ref, args as DefaultFunctionArgs);
  const { component, threadId } = generation!;
  return ctx.runMutation(component.generations.runMutation, {
    threadId,
    turn: turn?.handle,
    generation: turn?.generation,
    ...(approved
      ? {
          approvalId: approved.approvalId,
          generationId: approved.generationId,
        }
      : { step }),
    handle: await createFunctionHandle(ref),
    args,
    content: await recordedContent(ctx, generation!, options.toolCallId),
    toolCallId: options.toolCallId,
  });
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
  /**
   * A replayed step's call with no saved result that isn't waiting for
   * approval: its result was deleted, or a client's output never came.
   */
  | { kind: "unsaved" }
  /** A replayed step's call its saved rows left waiting for approval. */
  | { kind: "waiting" }
  /** The open step's call whose mutation committed: what it returned. */
  | { kind: "recorded"; output: unknown }
  /** A call no earlier attempt ran. */
  | { kind: "none" };

export function callReplay(
  generation: GenerationState,
  toolCallId: string,
): CallReplay {
  const { replay } = generation;
  switch (replay.kind) {
    case "saved": {
      const output = replay.step.outputs.get(toolCallId);
      if (output !== undefined) return { kind: "saved", output };
      if (replay.step.waiting.has(toolCallId)) return { kind: "waiting" };
      return { kind: "unsaved" };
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

/** An earlier attempt decided the call's approval: it isn't asked again. */
function approvalDecided(replay: CallReplay): boolean {
  switch (replay.kind) {
    case "saved":
    case "unsaved":
    case "recorded":
      return true;
    case "waiting":
    case "none":
      return false;
  }
}

type ReplayedExecution =
  | { kind: "run" }
  | { kind: "return"; output: unknown }
  | { kind: "throw"; error: unknown };

/** What a call's execute does on a retry: only a call that never ran runs. */
function replayedExecution(replay: CallReplay): ReplayedExecution {
  switch (replay.kind) {
    case "none":
      return { kind: "run" };
    case "recorded":
      return { kind: "return", output: replay.output };
    case "saved":
      return savedExecution(replay.output);
    case "unsaved":
      return {
        kind: "throw",
        error: new Error("The saved result of this call was deleted"),
      };
    case "waiting":
      return {
        kind: "throw",
        error: new Error(
          "A replayed step's call waiting for approval doesn't run",
        ),
      };
  }
}

/**
 * A saved result as the call's execute gives it back. An error rethrows its
 * recorded text, which the SDK sends as it is.
 */
function savedExecution(output: ToolResultOutput): ReplayedExecution {
  switch (output.type) {
    case "text":
    case "json":
    case "content":
      return { kind: "return", output: output.value };
    case "error-text":
    case "error-json":
      return { kind: "throw", error: output.value };
    case "execution-denied":
      // A denial has no value: toolApproval gives it again before execute.
      return { kind: "return", output: undefined };
  }
}

/**
 * The approval a retry gives a call: one an earlier attempt decided isn't
 * decided again, and a policy's saved denial is given again, so the SDK
 * doesn't run the call's execute and send the model its empty return.
 */
function replayedApproval(
  generation: GenerationState,
  toolCallId: string,
  decide: () => unknown,
) {
  const replay = callReplay(generation, toolCallId);
  if (replay.kind === "saved" && replay.output.type === "execution-denied") {
    return { type: "denied" as const, reason: replay.output.reason };
  }
  if (approvalDecided(replay)) return "not-applicable" as const;
  return decide();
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
      const out: Tool = { ...own };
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
                callReplay(generation, options.toolCallId),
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
                callReplay(generation, options.toolCallId),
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
      // A replayed call ran: what its needsApproval says now, after its own
      // effect, isn't asked.
      const needsApproval = tool.needsApproval;
      if (needsApproval) {
        out.needsApproval = (
          input: unknown,
          options: { toolCallId: string },
        ) => {
          if (approvalDecided(callReplay(generation, options.toolCallId))) {
            return false;
          }
          if (typeof needsApproval === "function") {
            return needsApproval.call(out, input, options as never);
          }
          return needsApproval;
        };
      }
      // Without toModelOutput, the SDK's default turns the value execute
      // returned for a replayed call back into the output it recorded.
      const toModelOutput = tool.toModelOutput;
      if (toModelOutput) {
        out.toModelOutput = (options: {
          toolCallId: string;
          input: unknown;
          output: unknown;
        }) => {
          const replay = callReplay(generation, options.toolCallId);
          if (replay.kind === "saved") return replay.output;
          return toModelOutput.call(out, options as never);
        };
      }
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

/** A result's model output when no tool formats it. */
function unformatted(output: unknown): ToolResultOutput {
  if (typeof output === "string") return { type: "text", value: output };
  return { type: "json", value: (output ?? null) as JSONValue };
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
  ctx: ToolCtx,
  generation: GenerationState,
  plan: ReplayPlan,
  openStep: number | undefined,
): Promise<RecordedOutputs> {
  const recorded: RecordedOutputs = new Map();
  const { component, threadId, turn } = generation;
  if (turn === undefined || openStep === undefined) return recorded;
  const openSteps = plan.steps.slice(plan.saved.length);
  for (const call of openSteps.flatMap((step) => callsIn(step.content))) {
    const record = await ctx.runQuery(component.generations.recordedOutput, {
      threadId,
      turn: turn.handle,
      generation: turn.generation,
      step: openStep,
      toolCallId: call.toolCallId,
    });
    if (record !== null) recorded.set(call.toolCallId, record);
  }
  return recorded;
}

/**
 * Stand-ins for the tools of an earlier attempt's calls that ran but that this
 * call's tools can't replay: ones it lacks, or that lost their execute. A
 * stand-in gives a call what it gave the model and refuses any other. The AI
 * SDK takes a tool by name, not by call, so `byStep[at]` names the stand-ins
 * step `at` uses: in any other step, a call to a tool without an execute
 * waits for the client's output.
 */
export function standInTools(
  generation: GenerationState,
  plan: ReplayPlan,
  tools: ToolSet,
  recorded: RecordedOutputs,
): { tools: ToolSet; byStep: Set<string>[] } {
  const byStep = plan.steps.map(() => new Set<string>());
  for (const [at, { content }] of plan.steps.entries()) {
    const saved: SavedStep | undefined = plan.saved[at];
    for (const call of callsIn(content)) {
      const current = Object.hasOwn(tools, call.toolName)
        ? tools[call.toolName]
        : undefined;
      // Its own tool's execute replays it.
      if (current?.execute !== undefined) continue;
      const hasResult =
        saved !== undefined
          ? saved.outputs.has(call.toolCallId)
          : recorded.has(call.toolCallId);
      // A kept tool without an execute leaves a call without a result
      // waiting for the client's output.
      if (current === undefined || hasResult) byStep[at].add(call.toolName);
    }
  }
  const names = new Set(byStep.flatMap((step) => [...step]));
  const standIns: ToolSet = {};
  for (const name of names) {
    standIns[name] = tool({
      inputSchema: jsonSchema({}),
      execute: async (_input: unknown, { toolCallId }) => {
        generation.ran.add(toolCallId);
        const replayed = replayedExecution(callReplay(generation, toolCallId));
        switch (replayed.kind) {
          case "return":
            return replayed.output;
          case "throw":
            throw replayed.error;
          case "run":
            throw new Error(`The tool ${name} is no longer available`);
        }
      },
      toModelOutput: (options) => {
        const replay = callReplay(generation, options.toolCallId);
        if (replay.kind === "saved") return replay.output;
        // A removed tool's formatting is gone and a cut-off step saved none.
        const format = formatter(tools, name);
        if (format !== undefined) return format(options as never);
        return unformatted(options.output);
      },
    });
  }
  return { tools: standIns, byStep };
}

type ToolApproval = (...args: any[]) => unknown;

/** The call's toolApproval, which decides only a call that never ran. */
export function replayedToolApproval(
  generation: GenerationState,
  toolApproval: ToolApproval | Record<string, unknown> | undefined,
) {
  if (toolApproval === undefined || toolApproval === null) return toolApproval;
  if (typeof toolApproval === "function") {
    return (options: { toolCall: { toolCallId: string } }) =>
      replayedApproval(generation, options.toolCall.toolCallId, () =>
        toolApproval(options),
      );
  }
  return Object.fromEntries(
    Object.entries(toolApproval).map(([name, status]) => {
      // An unset entry falls back to the tool's needsApproval, which skips a
      // call that ran itself.
      if (status === undefined || status === null) return [name, status];
      const decide = (input: unknown, options: { toolCallId: string }) =>
        typeof status === "function"
          ? (status as ToolApproval)(input, options)
          : status;
      return [
        name,
        (input: unknown, options: { toolCallId: string }) =>
          replayedApproval(generation, options.toolCallId, () =>
            decide(input, options),
          ),
      ];
    }),
  );
}
