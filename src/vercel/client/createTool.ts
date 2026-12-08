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
  GENERATION,
  recordable,
  MUTATION,
  type Approved,
  type GenerationState,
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
    mutation: await createFunctionHandle(ref),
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

/**
 * A replayed step's call gives the model what it gave it, errors included: an
 * error rethrows its recorded text, which the SDK sends as it is. A replayed
 * call whose saved result was deleted ran too: it doesn't run again. A crashed
 * step's unrecorded calls run again.
 */
function replayed(generation: GenerationState, toolCallId: string) {
  const known = generation.known.get(toolCallId);
  if (known?.type === "error-text" || known?.type === "error-json") {
    throw known.value;
  }
  if (!known && generation.replaying) {
    throw new Error("The saved result of this call was deleted");
  }
  return known && { output: "value" in known ? known.value : undefined };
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
              const known = replayed(generation, options.toolCallId);
              if (known) {
                yield known.output;
                return;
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
              try {
                const known = replayed(generation, options.toolCallId);
                if (known) return Promise.resolve(known.output);
              } catch (error) {
                return Promise.reject(error);
              }
              if (reruns) generation.executed = true;
              return execute.call(out, input, options);
            }
      ) as typeof execute;
      // A replayed call ran: what its needsApproval says now, after its own
      // effect, isn't asked.
      const needsApproval = tool.needsApproval;
      if (needsApproval) {
        out.needsApproval = (input: unknown, options: { toolCallId: string }) =>
          !alreadyRan(generation, options.toolCallId) &&
          (typeof needsApproval !== "function" ||
            needsApproval.call(out, input, options as never));
      }
      // Without toModelOutput, the SDK's default turns the value execute
      // returned for a replayed call back into the output it recorded.
      const toModelOutput = tool.toModelOutput;
      if (toModelOutput) {
        out.toModelOutput = (options: {
          toolCallId: string;
          input: unknown;
          output: unknown;
        }) =>
          generation.known.get(options.toolCallId) ??
          toModelOutput.call(out, options as never);
      }
      output[name] = out;
    }
  }
  return output;
}

/**
 * The running step's call ran: its step saved it, or its mutation recorded it.
 * So did a replayed step's call whose saved result was deleted, which
 * `replayed` gives an error instead of running. A replayed step's call that
 * its saved rows asked approval for hasn't run.
 */
function alreadyRan(generation: GenerationState, toolCallId: string) {
  return (
    (!!generation.replaying && !generation.asked?.has(toolCallId)) ||
    generation.known.has(toolCallId) ||
    recordedAt(generation, toolCallId) !== undefined
  );
}

/**
 * The denial a policy gave the call when its step first ran, saved as an
 * `execution-denied` result. A replay gives the same denial, so the SDK
 * doesn't run the call's execute and send the model its empty return.
 */
function deniedBefore(generation: GenerationState, toolCallId: string) {
  const known = generation.known.get(toolCallId);
  return known?.type === "execution-denied"
    ? { type: "denied" as const, reason: known.reason }
    : undefined;
}

function recordedAt(generation: GenerationState, toolCallId: string) {
  const { recorded, step } = generation;
  if (recorded?.step !== step) return undefined;
  return recorded?.outputs.get(toolCallId);
}

/**
 * The current tool's toModelOutput, for a tool that lost its execute. It is
 * bound to its tool: `createTool`'s toModelOutput reads the ctx from `this`.
 */
function formatter(tools: ToolSet, name: string) {
  if (!Object.hasOwn(tools, name)) return undefined;
  return tools[name].toModelOutput?.bind(tools[name]);
}

/** What the call's mutation returned in the open step, if it ran. */
async function recordedOutput(
  ctx: ToolCtx,
  generation: GenerationState,
  toolCallId: string,
  step = generation.step,
) {
  const { component, threadId, turn } = generation;
  if (!turn || step === undefined) return null;
  return ctx.runMutation(component.generations.recordedOutput, {
    threadId,
    turn: turn.handle,
    generation: turn.generation,
    step,
    toolCallId,
  });
}

/**
 * Tools for the calls an earlier attempt made that this call's tools can't
 * replay: to a tool it lacks, or to one that lost its execute, for a call
 * with a saved result or, in the open step, a recorded one. Each gives the
 * model what its call gave it, or what the open step's mutation recorded, and
 * never runs. `open` names the ones the open step replays.
 */
export async function replayOnlyTools(
  ctx: ToolCtx,
  generation: GenerationState,
  plan: {
    steps: { content: LanguageModelV4Content[] }[];
    known: Map<string, unknown>[];
  },
  tools: ToolSet,
  openStep: number | undefined,
): Promise<{ tools: ToolSet; open: Set<string> }> {
  const names = new Set<string>();
  const open = new Set<string>();
  const recorded = new Map<string, { output: unknown }>();
  for (const [at, { content }] of plan.steps.entries()) {
    const saved = plan.known[at];
    for (const part of content) {
      if (part.type !== "tool-call" || part.providerExecuted) continue;
      const current = Object.hasOwn(tools, part.toolName)
        ? tools[part.toolName]
        : undefined;
      if (saved) {
        if (current?.execute) continue;
        if (!current || saved.has(part.toolCallId)) names.add(part.toolName);
        continue;
      }
      const output = await recordedOutput(
        ctx,
        generation,
        part.toolCallId,
        openStep,
      );
      // A record is loaded whatever the tool is now, for `alreadyRan`: the
      // call committed, so no approval is asked. A kept mutation tool's own
      // execute replays the record through `generations.runMutation`. A tool
      // that was a mutation tool and now has a plain execute would run the
      // effect again, so its call goes to the replay-only tool.
      if (output) recorded.set(part.toolCallId, output);
      if (current?.execute && (!output || MUTATION in current)) continue;
      if (!current || output) {
        names.add(part.toolName);
        open.add(part.toolName);
      }
    }
  }
  if (openStep !== undefined) {
    generation.recorded = { step: openStep, outputs: recorded };
  }
  const replayOnly = Object.fromEntries(
    [...names].map((name) => [
      name,
      tool({
        inputSchema: jsonSchema({}),
        execute: async (input: unknown, options) => {
          const { toolCallId } = options;
          generation.ran.add(toolCallId);
          const known =
            replayed(generation, toolCallId) ??
            recordedAt(generation, toolCallId) ??
            (await recordedOutput(ctx, generation, toolCallId));
          if (known) return known.output;
          // The open step's other calls to a tool that still has an execute
          // never ran: they run now.
          const current = Object.hasOwn(tools, name) ? tools[name] : undefined;
          if (!current?.execute || generation.replaying) {
            throw new Error(`The tool ${name} is no longer available`);
          }
          return current.execute(input, options);
        },
        // A removed tool's formatting is gone and a cut-off step saved none.
        toModelOutput: (options) =>
          generation.known.get(options.toolCallId) ??
          formatter(tools, name)?.(options as never) ??
          (typeof options.output === "string"
            ? { type: "text", value: options.output }
            : { type: "json", value: (options.output ?? null) as JSONValue }),
      }),
    ]),
  );
  return { tools: replayOnly, open };
}

type ToolApproval = (...args: any[]) => unknown;

/** The call's toolApproval, which never decides a replayed call that ran. */
export function replayedToolApproval(
  generation: GenerationState,
  toolApproval: ToolApproval | Record<string, unknown> | undefined,
) {
  if (toolApproval === undefined || toolApproval === null) return toolApproval;
  if (typeof toolApproval === "function") {
    return (options: { toolCall: { toolCallId: string } }) =>
      deniedBefore(generation, options.toolCall.toolCallId) ??
      (alreadyRan(generation, options.toolCall.toolCallId)
        ? "not-applicable"
        : toolApproval(options));
  }
  // An unset entry falls back to the tool's needsApproval, which skips a
  // replayed call itself.
  return Object.fromEntries(
    Object.entries(toolApproval).map(([name, status]) => [
      name,
      status == null
        ? status
        : (input: unknown, options: { toolCallId: string }) =>
            deniedBefore(generation, options.toolCallId) ??
            (alreadyRan(generation, options.toolCallId)
              ? "not-applicable"
              : typeof status === "function"
                ? (status as ToolApproval)(input, options)
                : status),
    ]),
  );
}
