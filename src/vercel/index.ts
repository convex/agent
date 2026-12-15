import { omitUndefined } from "../shared.js";
/**
 * Internal AI SDK implementation for the Agent API.
 *
 * Consumers continue to import this API from `@convex-dev/agent`. A public
 * `@convex-dev/agent/vercel` entry point is intentionally deferred until its
 * provider-adapter API is defined.
 */

import type { JSONValue } from "@ai-sdk/provider";
import type { ToolCallApprovalDecision } from "../approvals.js";
import type {
  Context,
  FlexibleSchema,
  IdGenerator,
  InferSchema,
} from "@ai-sdk/provider-utils";
import type {
  AsyncIterableStream,
  EmbeddingModel,
  GenerateObjectResult,
  GenerateTextResult,
  InferGenerateOutput,
  LanguageModel,
  Instructions,
  ModelMessage,
  Output as AISDKOutput,
  PrepareStepFunction,
  StepResult,
  StopCondition,
  StreamTextResult,
  ToolChoice,
  ToolSet,
} from "ai";
import { generateObject, generateText, isStepCount, streamObject } from "ai";

const MIGRATION_URL = "node_modules/@convex-dev/agent/MIGRATION.md";
const warnedDeprecations = new Set<string>();
function warnDeprecation(key: string, message: string) {
  if (!warnedDeprecations.has(key)) {
    warnedDeprecations.add(key);
    console.warn(`[@convex-dev/agent] ${message}\n  See: ${MIGRATION_URL}`);
  }
}
import { assert, omit, pick } from "convex-helpers";
import {
  createFunctionHandle,
  type FunctionReference,
  internalActionGeneric,
  internalMutationGeneric,
  type GenericActionCtx,
  type GenericDataModel,
  type PaginationOptions,
  type PaginationResult,
  type WithoutSystemFields,
} from "convex/server";
import { convexToJson, v, type Value } from "convex/values";
import type { threadFieldsSupportingPatch } from "../component/threads.js";
import { type VectorDimension } from "../component/vector/tables.js";
import {
  toModelMessage,
  serializeMessage,
  serializeResponseMessages,
  serializeObjectResult,
} from "./mapping.js";
import { getModelName, getProviderName } from "../shared.js";
import {
  encodeToolJsonFields,
  encodeToolJsonInMessages,
  sendToolJson,
} from "../streaming/toolJson.js";
import {
  vMessageEmbeddings,
  vMessageWithMetadata,
  vSafeObjectArgs,
  vTextArgs,
  type Message,
  type MessageDoc,
  type MessageStatus,
  type MessageWithMetadata,
  type ProviderMetadata,
  type StreamArgs,
  type ThreadDoc,
} from "../validators.js";
import {
  listMessages,
  saveAgentMessages,
  type SaveMessageArgs,
  type SaveMessagesArgs,
} from "./client/messages.js";
import {
  embedMany,
  embedMessages,
  fetchContextMessages,
  generateAndSaveEmbeddings,
} from "./client/search.js";
import { runTurnJob, TURN } from "./client/durable.js";
import { startGeneration, startTurnGeneration } from "./client/start.js";
import { syncStreams, type StreamingOptions } from "./client/streaming.js";
import { createThread, getThreadMetadata } from "../client/threads.js";
import { runMutation } from "../client/run.js";
import type {
  ActionCtx,
  AgentComponent,
  Config,
  ContextOptions,
  GenerateObjectArgs,
  GenerationOutputMetadata,
  MaybeCustomCtx,
  ObjectMode,
  Options,
  RawRequestResponseHandler,
  MutationCtx,
  StorageOptions,
  StreamingTextArgs,
  StreamObjectArgs,
  SyncStreamsReturnValue,
  TextArgs,
  Thread,
  UsageHandler,
  QueryCtx,
  AgentPrompt,
  AgentCallSettings,
  AgentLanguageModel,
  WithoutModel,
} from "./client/types.js";
import { streamText } from "./client/streamText.js";
import type { ToolCtx } from "./client/createTool.js";
import { errorToString, hasSuccessfulToolCall } from "./client/utils.js";

export { isStepCount, stepCountIs } from "ai";
export { hasSuccessfulToolCall };
export {
  docsToModelMessages,
  toModelMessage,
  //** @deprecated use toModelMessage instead */
  toModelMessage as deserializeMessage,
  guessMimeType,
  serializeDataOrUrl,
  serializeMessage,
  toUIFilePart,
} from "./mapping.js";
// NOTE: these are also exported via @convex-dev/agent/validators
// a future version may put them all here or move these over there
export { extractText, isTool, sorted } from "../shared.js";
export {
  vAssistantMessage,
  vContent,
  vContextOptions,
  vMessage,
  vMessageDoc,
  vOnSaveMessagesArgs,
  vPaginationResult,
  vProviderMetadata,
  vSource,
  vStorageOptions,
  vStreamArgs,
  vSystemMessage,
  vThreadDoc,
  vToolMessage,
  vUsage,
  vUserMessage,
  type Message,
  type MessageDoc,
  type OnSaveMessagesArgs,
  type SourcePart,
  type ThreadDoc,
  type Usage,
} from "../validators.js";
export { createTool, type ToolCtx } from "./client/createTool.js";
export {
  definePlaygroundAPI,
  definePlaygroundActions,
  definePlaygroundQueries,
  type AgentsFn,
  type PlaygroundAPI,
  type PlaygroundAgentInfo,
} from "./client/definePlaygroundAPI.js";
export { getFile, storeFile } from "./client/files.js";
export {
  listMessages,
  listUIMessages,
  saveMessage,
  saveMessages,
  type SaveMessageArgs,
  type SaveMessagesArgs,
} from "./client/messages.js";
export { mockModel } from "./client/mockModel.js";
export {
  fetchContextMessages,
  filterOutOrphanedToolMessages,
  fetchContextWithPrompt,
  generateAndSaveEmbeddings,
  embedMessages,
  embedMany,
} from "./client/search.js";
export { startGeneration } from "./client/start.js";
export {
  DEFAULT_STREAMING_OPTIONS,
  DeltaStreamer,
  abortStream,
  compressUIMessageChunks,
  listStreams,
  syncStreams,
  vStreamMessagesReturnValue,
  vStreamUIMessagesReturnValue,
} from "./client/streaming.js";
export {
  createThread,
  getThreadMetadata,
  searchThreadTitles,
  updateThreadMetadata,
} from "../client/threads.js";
export type { ContextHandler } from "./client/types.js";
export { toUIMessages, fromUIMessages, type UIMessage } from "./UIMessages.js";
export { deriveUIMessagesFromDeltas } from "./deltas.js";
export type {
  AgentComponent,
  Config,
  ContextOptions,
  ProviderMetadata,
  RawRequestResponseHandler,
  StorageOptions,
  StreamArgs,
  SyncStreamsReturnValue,
  Thread,
  UsageHandler,
};

declare const generateActionBrand: unique symbol;
// Not exported: only Agent.generateAction makes a job of this return type.
type GenerateActionReturn = {
  readonly [generateActionBrand]: "generateAction";
};
// Not exported: the args the component schedules a turn's job with.
type GenerateActionArgs = {
  threadId: string;
  promptMessageId: string;
  turn: string;
  /** The user the turn runs as: its send's userId, else the thread's. */
  userId?: string;
};
// Not exported: the streamText args a turn's job takes.
type JobTextArgs<
  AgentTools extends ToolSet,
  TOOLS extends ToolSet | undefined,
> = Omit<
  StreamingTextArgs<AgentTools, TOOLS>,
  "prompt" | "messages" | "promptMessageId" | "abortSignal"
>;
// Not exported: the shape of generateAction's argument.
type GenerateActionSpec<
  CustomCtx,
  DataModel extends GenericDataModel,
  AgentTools extends ToolSet,
  TOOLS extends ToolSet | undefined,
> = MaybeCustomCtx<CustomCtx, DataModel, AgentTools> &
  JobTextArgs<AgentTools, TOOLS> & {
    /**
     * Whether a failed job runs again by itself, after 2 and then 10 seconds.
     * Default: true. Only a failure that ran no `execute` tool in the step it
     * cut off runs again, and never a `ConvexError` or an abort. Pass false
     * to leave every failure to `retryGeneration`.
     */
    retryFailures?: boolean;
    /**
     * Returns `streamText` args that need `ctx`, such as tools built for the
     * turn's user, over the others. It runs on each of the job's attempts,
     * and a retry answers the turn's saved tool calls with their recorded
     * results, by the names it returns, without running them again.
     * The Agent's `prepareStep(ctx, step)` can pick a step's model or
     * instructions instead.
     */
    prepareCall?: (
      ctx: GenericActionCtx<DataModel>,
      target: { threadId: string; promptMessageId: string; userId?: string },
    ) =>
      | JobTextArgs<AgentTools, TOOLS>
      | Promise<JobTextArgs<AgentTools, TOOLS>>;
  };
/**
 * A turn's job: only an action made with {@link Agent.generateAction}, which
 * is internal.
 */
export type GenerateAction = FunctionReference<
  "action",
  "internal",
  GenerateActionArgs,
  GenerateActionReturn
>;

function overDefined<T extends object>(
  base: T | undefined,
  over: T | undefined,
): T | undefined {
  if (over === undefined) return base;
  const defined = Object.fromEntries(
    Object.entries(over).filter(([, value]) => value !== undefined),
  );
  return { ...base, ...defined } as T;
}

/**
 * A call's options over the Agent's. A key the call leaves undefined keeps
 * the Agent's, and `contextOptions`, its `searchOptions` and `storageOptions`
 * merge field by field, so a call sets only what it names.
 */
function optionsOver<AgentOptions extends Options, Call extends Options>(
  agent: AgentOptions,
  call: Call | undefined,
): AgentOptions & Call {
  const merged = overDefined<Options>(agent, call) as AgentOptions & Call;
  const contextOptions = overDefined(
    agent.contextOptions,
    call?.contextOptions,
  );
  return omitUndefined({
    ...merged,
    contextOptions:
      contextOptions &&
      omitUndefined({
        ...contextOptions,
        searchOptions: overDefined(
          agent.contextOptions?.searchOptions,
          call?.contextOptions?.searchOptions,
        ),
      }),
    storageOptions: overDefined(agent.storageOptions, call?.storageOptions),
  });
}

/** An action's ctx with what its customCtx adds, if it has one. */
function withCustomCtx<Ctx extends object>(
  ctx: Ctx,
  customCtx: ((ctx: any, target: any, llmArgs: any) => object) | undefined,
  targetArgs: unknown,
  llmArgs: unknown,
) {
  return customCtx ? { ...ctx, ...customCtx(ctx, targetArgs, llmArgs) } : ctx;
}

const jobHandle = async (generate: GenerateAction | undefined) =>
  generate && (await createFunctionHandle(generate));

/** Configuration for an Agent, with a required language model. */
export interface AgentOptions<
  AgentTools extends ToolSet = ToolSet,
  CustomCtx extends object = object,
> extends Config {
  /**
   * The name for the agent. This will be attributed on each message
   * created by this agent.
   */
  name: string;
  /**
   * The LLM model to use for generating / streaming text and objects.
   * e.g.
   * import { openai } from "@ai-sdk/openai"
   * const myAgent = new Agent(components.agent, {
   *   languageModel: openai.chat("gpt-4o-mini"),
   */
  languageModel: NonNullable<Config["languageModel"]>;
  /**
   * The default system prompt to put in each request.
   * Override per-prompt by passing the "system" parameter.
   */
  instructions?: Instructions;
  /**
   * Tools that the agent can call out to and get responses from.
   * They can be AI SDK tools (import {tool} from "ai")
   * or tools that have Convex context
   * (import { createTool } from "@convex-dev/agent")
   */
  tools?: AgentTools;
  /**
   * When generating or streaming text with tools available, this
   * determines when to stop. Defaults to the AI SDK default.
   */
  stopWhen?:
    | StopCondition<NoInfer<AgentTools>>
    | Array<StopCondition<NoInfer<AgentTools>>>;
  /**
   * Called before each step of generateText and streamText, like the AI SDK's
   * `prepareStep`, with the ctx the agent's tools get. A `prepareStep` passed
   * to the call replaces it.
   */
  prepareStep?(
    ctx: ToolCtx & CustomCtx,
    step: Parameters<PrepareStepFunction<NoInfer<AgentTools>>>[0],
  ): ReturnType<PrepareStepFunction<NoInfer<AgentTools>>>;
}

export class Agent<
  /**
   * You can require that all `ctx` args to generateText & streamText
   * have a certain shape by passing a type here.
   * e.g.
   * ```ts
   * const myAgent = new Agent<{ orgId: string }>(...);
   * ```
   * This is useful if you want to share that type in `createTool`
   * e.g.
   * ```ts
   * type MyCtx = ToolCtx & { orgId: string };
   * const myTool = createTool({
   *   args: z.object({...}),
   *   description: "...",
   *   handler: async (ctx: MyCtx, args) => {
   *     // use ctx.orgId
   *   },
   * });
   */
  CustomCtx extends object = object,
  AgentTools extends ToolSet = any,
> {
  constructor(
    public component: AgentComponent,
    public options: AgentOptions<AgentTools, CustomCtx>,
  ) {
    if (this.options.textEmbeddingModel && !this.options.embeddingModel) {
      warnDeprecation(
        "textEmbeddingModel",
        "textEmbeddingModel is deprecated. Use embeddingModel instead.",
      );
    }
  }

  /**
   * Get the embedding model, prioritizing embeddingModel over textEmbeddingModel.
   * @private
   */
  private getEmbeddingModel(): EmbeddingModel | undefined {
    return this.options.embeddingModel ?? this.options.textEmbeddingModel;
  }

  private async onSaveMessagesHandle(): Promise<string | undefined> {
    return (
      this.options.onSaveMessages &&
      (await createFunctionHandle(this.options.onSaveMessages))
    );
  }

  /**
   * Start a new thread with the agent. This will have a fresh history, though if
   * you pass in a userId you can have it search across other threads for relevant
   * messages as context for the LLM calls.
   * @param ctx The context of the Convex function. From an action, you can thread
   *   with the agent. From a mutation, you can start a thread and save the threadId
   *   to pass to continueThread later.
   * @param args The thread metadata.
   * @returns The threadId of the new thread and the thread object.
   */
  async createThread(
    ctx: ActionCtx & CustomCtx,
    args?: {
      /**
       * The userId to associate with the thread. If not provided, the thread will be
       * anonymous.
       */
      userId?: string | null;
      /**
       * The title of the thread. Not currently used for anything.
       */
      title?: string;
      /**
       * The summary of the thread. Not currently used for anything.
       */
      summary?: string;
    },
  ): Promise<{ threadId: string; thread: Thread<AgentTools> }>;
  /**
   * Start a new thread with the agent. This will have a fresh history, though if
   * you pass in a userId you can have it search across other threads for relevant
   * messages as context for the LLM calls.
   * @param ctx The context of the Convex function. From a mutation, you can
   * start a thread and save the threadId to pass to continueThread later.
   * @param args The thread metadata.
   * @returns The threadId of the new thread.
   */
  async createThread(
    ctx: MutationCtx,
    args?: {
      /**
       * The userId to associate with the thread. If not provided, the thread will be
       * anonymous.
       */
      userId?: string | null;
      /**
       * The title of the thread. Not currently used for anything.
       */
      title?: string;
      /**
       * The summary of the thread. Not currently used for anything.
       */
      summary?: string;
    },
  ): Promise<{ threadId: string }>;
  async createThread(
    ctx: (ActionCtx & CustomCtx) | MutationCtx,
    args?: { userId: string | null; title?: string; summary?: string },
  ): Promise<{ threadId: string; thread?: Thread<AgentTools> }> {
    const threadId = await createThread(ctx, this.component, args);
    if (!("runAction" in ctx) || "workflowId" in ctx) {
      return { threadId };
    }
    const { thread } = await this.continueThread(
      ctx,
      omitUndefined({
        threadId,
        userId: args?.userId,
      }),
    );
    return { threadId, thread };
  }

  /**
   * Continues a thread using this agent. Note: threads can be continued
   * by different agents. This is a convenience around calling the various
   * generate and stream functions with explicit userId and threadId parameters.
   * @param ctx The ctx object passed to the action handler
   * @param { threadId, userId }: the thread and user to associate the messages with.
   * @returns Functions bound to the userId and threadId on a `{thread}` object.
   */
  async continueThread(
    ctx: ActionCtx & CustomCtx,
    args: {
      /**
       * The associated thread created by {@link createThread}
       */
      threadId: string;
      /**
       * If supplied, the userId can be used to search across other threads for
       * relevant messages from the same user as context for the LLM calls.
       */
      userId?: string | null;
    },
  ): Promise<{ thread: Thread<AgentTools> }> {
    return {
      thread: {
        threadId: args.threadId,
        getMetadata: this.getThreadMetadata.bind(this, ctx, {
          threadId: args.threadId,
        }),
        updateMetadata: (patch: Partial<WithoutSystemFields<ThreadDoc>>) =>
          runMutation(ctx, this.component.threads.updateThread, {
            threadId: args.threadId,
            patch,
          }),
        generateText: this.generateText.bind(this, ctx, args),
        streamText: this.streamText.bind(this, ctx, args),
        generateObject: this.generateObject.bind(this, ctx, args),
        streamObject: this.streamObject.bind(this, ctx, args),
      } as Thread<AgentTools>,
    };
  }

  async start<
    TOOLS extends ToolSet | undefined,
    T extends {
      _internal?: { generateId?: IdGenerator };
    },
    RUNTIME_CONTEXT extends Context = Context,
  >(
    ctx: ActionCtx & CustomCtx,
    /**
     * These are the arguments you'll pass to the LLM call such as
     * `generateText` or `streamText`. This function will look up the context
     * and provide functions to save the steps, abort the generation, and more.
     * The type of the arguments returned infers from the type of the arguments
     * you pass here.
     */
    args: T &
      AgentPrompt & {
        /**
         * The tools to use for the tool calls. This will override tools specified
         * in the Agent constructor or createThread / continueThread.
         */
        tools?: TOOLS;
        /**
         * The abort signal to be passed to the LLM call. If triggered, it will
         * mark the pending message as failed. If the generation is asynchronously
         * aborted, it will trigger this signal when detected.
         */
        abortSignal?: AbortSignal;
        runtimeContext?: RUNTIME_CONTEXT;
        stopWhen?:
          | StopCondition<
              TOOLS extends undefined ? AgentTools : TOOLS,
              RUNTIME_CONTEXT
            >
          | Array<
              StopCondition<
                TOOLS extends undefined ? AgentTools : TOOLS,
                RUNTIME_CONTEXT
              >
            >;
        /**
         * Called before each step, as the AI SDK's `prepareStep`, in place of
         * the Agent's. Pass it here rather than wrapping the one in the args
         * this returns.
         */
        prepareStep?: PrepareStepFunction<
          TOOLS extends undefined ? AgentTools : TOOLS,
          RUNTIME_CONTEXT
        >;
      },
    options?: Options & { userId?: string | null; threadId?: string },
    operation?:
      | "generateText"
      | "streamText"
      | "generateObject"
      | "streamObject",
  ): Promise<{
    args: WithoutModel<T> & {
      instructions?: Instructions;
      model: AgentLanguageModel;
      prompt?: never;
      messages: ModelMessage[];
      runtimeContext?: RUNTIME_CONTEXT;
      tools?: TOOLS extends undefined ? AgentTools : TOOLS;
    } & AgentCallSettings;
    order: number;
    stepOrder: number;
    userId: string | undefined;
    promptMessageId: string | undefined;
    updateModel: (model: LanguageModel | undefined) => void;
    save: <TOOLS extends ToolSet>(
      toSave:
        | {
            step: StepResult<TOOLS, RUNTIME_CONTEXT>;
            responseMessages?: ModelMessage[];
          }
        | { object: GenerateObjectResult<unknown> },
      createPendingMessage?: boolean,
    ) => Promise<void>;
    fail: (reason: string) => Promise<void>;
    getSavedMessages: () => MessageDoc[];
  }> {
    type Tools = TOOLS extends undefined ? AgentTools : TOOLS;
    return startGeneration<T, Tools, CustomCtx, RUNTIME_CONTEXT>(
      ctx,
      this.component,
      this.withDefaults<typeof args, Tools>(args),
      {
        ...optionsOver(this.options, options),
        agentName: this.options.name,
        agentForToolCtx: this,
      },
      operation,
    );
  }

  /** A call's args over the Agent's tools, instructions and stopWhen. */
  private withDefaults<A extends object, Tools>(
    args: A & {
      tools?: unknown;
      instructions?: Instructions;
      system?: Instructions;
      stopWhen?: unknown;
    },
  ) {
    return {
      ...args,
      tools: (args.tools ?? this.options.tools) as Tools,
      instructions:
        args.instructions ?? args.system ?? this.options.instructions,
      stopWhen: (args.stopWhen ?? this.options.stopWhen) as any,
    };
  }

  /**
   * This behaves like {@link generateText} from the "ai" package except that
   * it add context based on the userId and threadId and saves the input and
   * resulting messages to the thread, if specified.
   * Use {@link continueThread} to get a version of this function already scoped
   * to a thread (and optionally userId).
   * @param ctx The context passed from the action function calling this.
   * @param scope: The user and thread to associate the message with
   * @param generateTextArgs The arguments to the generateText function, along
   * with {@link AgentPrompt} options, such as promptMessageId.
   * @param options Extra controls for the {@link ContextOptions} and {@link StorageOptions}.
   * @returns The result of the generateText function.
   */
  async generateText<
    TOOLS extends ToolSet | undefined = undefined,
    OUTPUT extends AISDKOutput.Output<any, any, any> = AISDKOutput.Output<
      string,
      string
    >,
    RUNTIME_CONTEXT extends Context = Context,
  >(
    ctx: ActionCtx & CustomCtx,
    threadOpts: { userId?: string | null; threadId?: string },
    /**
     * The arguments to the generateText function, similar to the ai sdk's
     * {@link generateText} function, along with Agent prompt options.
     */
    generateTextArgs: TextArgs<AgentTools, TOOLS, OUTPUT, RUNTIME_CONTEXT>,
    options?: Options,
  ): Promise<
    GenerateTextResult<
      TOOLS extends undefined ? AgentTools : TOOLS,
      RUNTIME_CONTEXT,
      OUTPUT
    > &
      GenerationOutputMetadata
  > {
    type Tools = TOOLS extends undefined ? AgentTools : TOOLS;
    const { args, promptMessageId, order, ...call } = await startTurnGeneration<
      typeof generateTextArgs,
      Tools,
      CustomCtx,
      RUNTIME_CONTEXT
    >(
      ctx,
      this.component,
      this.withDefaults<typeof generateTextArgs, Tools>(generateTextArgs),
      {
        ...optionsOver(this.options, { ...threadOpts, ...options }),
        agentName: this.options.name,
        agentForToolCtx: this,
        endsFromHooks: true,
      },
      "generateText",
    );
    // startTurnGeneration built `args` for generateText, but types them as an
    // Omit of the generic TextArgs, whose optional fields TypeScript reads as
    // `| undefined`, so exactOptionalPropertyTypes can't check them: hence the
    // cast. `args` has no `prompt` key; taking it out drops its `prompt?: never`
    // from the type, which the cast would otherwise reject.
    const { prompt: _prompt, ...aiArgs } = args;
    try {
      const result = (await generateText<Tools, RUNTIME_CONTEXT, OUTPUT>({
        ...(aiArgs as Parameters<
          typeof generateText<Tools, RUNTIME_CONTEXT, OUTPUT>
        >[0]),
        prepareStep: async (options) => {
          await call.beforeStep(options);
          const result = await args.prepareStep?.(options);
          call.updateModel(result?.model ?? options.model);
          return result;
        },
        onStepEnd: async (step) => {
          await call.endStep(step);
          return (
            generateTextArgs.onStepEnd ?? generateTextArgs.onStepFinish
          )?.(step);
        },
        onEnd: async (event) => {
          await call.end();
          return (generateTextArgs.onEnd ?? generateTextArgs.onFinish)?.(event);
        },
      })) as GenerateTextResult<Tools, RUNTIME_CONTEXT, OUTPUT>;
      await call.end();
      const metadata: GenerationOutputMetadata = omitUndefined({
        promptMessageId,
        order,
        savedMessages: call.getSavedMessages(),
        messageId: promptMessageId,
      });
      return Object.assign(result, metadata);
    } catch (error) {
      await call.fail(errorToString(error), error);
      throw error;
    }
  }

  /**
   * This behaves like {@link streamText} from the "ai" package except that
   * it add context based on the userId and threadId and saves the input and
   * resulting messages to the thread, if specified.
   * Use {@link continueThread} to get a version of this function already scoped
   * to a thread (and optionally userId).
   */
  async streamText<
    TOOLS extends ToolSet | undefined = undefined,
    OUTPUT extends AISDKOutput.Output<any, any, any> = AISDKOutput.Output<
      string,
      string,
      never
    >,
    RUNTIME_CONTEXT extends Context = Context,
  >(
    ctx: ActionCtx & CustomCtx,
    threadOpts: { userId?: string | null; threadId?: string },
    /**
     * The arguments to the streamText function, similar to the ai sdk's
     * {@link streamText} function, along with Agent prompt options.
     */
    streamTextArgs: StreamingTextArgs<
      AgentTools,
      TOOLS,
      OUTPUT,
      RUNTIME_CONTEXT
    >,
    /**
     * The {@link ContextOptions} and {@link StorageOptions}
     * options to use for fetching contextual messages and saving input/output messages.
     */
    options?: Options & {
      /**
       * Whether to save incremental data (deltas) from streaming responses.
       * Defaults to false.
       * If false, it will not save any deltas to the database.
       * If true, it will save deltas with {@link DEFAULT_STREAMING_OPTIONS}.
       *
       * Regardless of this option, when streaming you are able to use this
       * `streamText` function as you would with the "ai" package's version:
       * iterating over the text, streaming it over HTTP, etc.
       */
      saveStreamDeltas?: boolean | StreamingOptions;
    },
  ): Promise<
    StreamTextResult<
      TOOLS extends undefined ? AgentTools : TOOLS,
      RUNTIME_CONTEXT,
      OUTPUT
    > &
      GenerationOutputMetadata
  > {
    type Tools = TOOLS extends undefined ? AgentTools : TOOLS;
    return streamText<AgentTools, TOOLS, OUTPUT, RUNTIME_CONTEXT>(
      ctx,
      this.component,
      {
        ...this.withDefaults<typeof streamTextArgs, Tools>(streamTextArgs),
        model: streamTextArgs.model ?? this.options.languageModel,
      },
      {
        ...optionsOver(this.options, { ...threadOpts, ...options }),
        agentName: this.options.name,
        agentForToolCtx: this,
      },
    );
  }

  /**
   * This behaves like {@link generateObject} from the "ai" package except that
   * it add context based on the userId and threadId and saves the input and
   * resulting messages to the thread, if specified.
   * Use {@link continueThread} to get a version of this function already scoped
   * to a thread (and optionally userId).
   * @deprecated Use {@link generateText} with `output`, such as
   * `Output.object({ schema })`, as the AI SDK deprecated `generateObject`.
   */
  async generateObject<
    SCHEMA extends FlexibleSchema<unknown> = FlexibleSchema<JSONValue>,
    OUTPUT extends ObjectMode = InferSchema<SCHEMA> extends string
      ? "enum"
      : "object",
    RESULT = OUTPUT extends "array"
      ? Array<InferSchema<SCHEMA>>
      : InferSchema<SCHEMA>,
  >(
    ctx: ActionCtx & CustomCtx,
    threadOpts: { userId?: string | null; threadId?: string },
    /**
     * The arguments to the generateObject function, similar to the ai sdk's
     * {@link generateObject} function, along with Agent prompt options.
     */
    generateObjectArgs: GenerateObjectArgs<SCHEMA, OUTPUT, RESULT>,
    /**
     * The {@link ContextOptions} and {@link StorageOptions}
     * options to use for fetching contextual messages and saving input/output messages.
     */
    options?: Options,
  ): Promise<GenerateObjectResult<RESULT> & GenerationOutputMetadata> {
    const { args, promptMessageId, order, fail, save, getSavedMessages } =
      await startTurnGeneration<
        typeof generateObjectArgs,
        AgentTools,
        CustomCtx
      >(
        ctx,
        this.component,
        this.withDefaults<typeof generateObjectArgs, AgentTools>(
          generateObjectArgs,
        ),
        {
          ...optionsOver(this.options, { ...threadOpts, ...options }),
          agentName: this.options.name,
          agentForToolCtx: this,
        },
        "generateObject",
      );

    try {
      // As in generateText above: `args` is typed as an Omit of the generic
      // GenerateObjectArgs, which exactOptionalPropertyTypes can't check
      // against generateObject's args, and has no `prompt` key to take out.
      const { prompt: _prompt, ...aiArgs } = args;
      const result = (await generateObject(
        aiArgs as Parameters<typeof generateObject<SCHEMA, OUTPUT, RESULT>>[0],
      )) as GenerateObjectResult<RESULT>;

      await save({ object: result });
      const metadata: GenerationOutputMetadata = omitUndefined({
        promptMessageId,
        order,
        savedMessages: getSavedMessages(),
        messageId: promptMessageId,
      });
      return Object.assign(result, metadata);
    } catch (error) {
      await fail(errorToString(error), error);
      throw error;
    }
  }

  /**
   * This behaves like `streamObject` from the "ai" package except that
   * it add context based on the userId and threadId and saves the input and
   * resulting messages to the thread, if specified.
   * Use {@link continueThread} to get a version of this function already scoped
   * to a thread (and optionally userId).
   * @deprecated Use {@link streamText} with `output`, such as
   * `Output.object({ schema })`, as the AI SDK deprecated `streamObject`.
   */
  async streamObject<
    SCHEMA extends FlexibleSchema<unknown> = FlexibleSchema<JSONValue>,
    OUTPUT extends ObjectMode = InferSchema<SCHEMA> extends string
      ? "enum"
      : "object",
    RESULT = OUTPUT extends "array"
      ? Array<InferSchema<SCHEMA>>
      : InferSchema<SCHEMA>,
  >(
    ctx: ActionCtx & CustomCtx,
    threadOpts: { userId?: string | null; threadId?: string },
    /**
     * The arguments to the streamObject function, similar to the ai sdk's
     * {@link streamObject} function, along with Agent prompt options.
     */
    streamObjectArgs: StreamObjectArgs<SCHEMA, OUTPUT, RESULT>,
    /**
     * The {@link ContextOptions} and {@link StorageOptions}
     * options to use for fetching contextual messages and saving input/output messages.
     */
    options?: Options,
  ): Promise<
    ReturnType<typeof streamObject<SCHEMA, OUTPUT, RESULT>> &
      GenerationOutputMetadata
  > {
    const { args, promptMessageId, order, fail, save, getSavedMessages } =
      await startTurnGeneration<typeof streamObjectArgs, AgentTools, CustomCtx>(
        ctx,
        this.component,
        this.withDefaults<typeof streamObjectArgs, AgentTools>(
          streamObjectArgs,
        ),
        {
          ...optionsOver(this.options, { ...threadOpts, ...options }),
          agentName: this.options.name,
          agentForToolCtx: this,
        },
        "streamObject",
      );

    const stream = streamObject<SCHEMA, OUTPUT, RESULT>({
      ...(args as any),
      onError: async (error) => {
        console.error(" streamObject onError", error);
        // TODO: content that we have so far
        // content: stream.fullStream.
        await fail(errorToString(error.error), error.error);
        return args.onError?.(error);
      },
      onFinish: async (result) => {
        let failure: unknown = result.error;
        try {
          await save({
            object: {
              object: result.object,
              finishReason: result.error ? "error" : "stop",
              usage: result.usage,
              warnings: result.warnings,
              request: await stream.request,
              response: result.response,
              providerMetadata: result.providerMetadata,
              toJsonResponse: stream.toTextStreamResponse,
              reasoning: undefined,
            },
          });
        } catch (error) {
          failure ??= error;
          throw error;
        } finally {
          // A schema failure arrives here, not in onError. Without storage
          // the save above still reports usage; with it, the save throws.
          // The AI SDK drops what onFinish throws, so a failed save is only
          // seen through the message it fails.
          if (failure !== undefined) {
            await fail(errorToString(failure), failure);
          }
        }
        return args.onFinish?.(result);
      },
    });
    // The AI SDK rejects these and errors its streams as the error arrives,
    // before onError's fail can end the reply: an action that returns then
    // would drop that ending.
    const failFirst = async (error: unknown): Promise<never> => {
      await fail(errorToString(error), error);
      throw error;
    };
    // A reader that stops rejects every promise the AI SDK would leave open.
    let stop!: (reason: unknown) => void;
    const stopped = new Promise<never>((_, reject) => {
      stop = reject;
    });
    stopped.catch(() => {});
    for (const key of [
      "object",
      "usage",
      "providerMetadata",
      "warnings",
      "request",
      "response",
      "finishReason",
    ] as const) {
      const ended = Promise.race([
        (stream[key] as Promise<unknown>).catch(failFirst),
        stopped,
      ]);
      ended.catch(() => {});
      Object.defineProperty(stream, key, { value: ended });
    }
    for (const key of [
      "partialObjectStream",
      "elementStream",
      "textStream",
      "fullStream",
    ] as const) {
      Object.defineProperty(stream, key, {
        get: () => {
          const source: AsyncIterableStream<unknown> = Reflect.get(
            Object.getPrototypeOf(stream),
            key,
            stream,
          );
          const reader = source.getReader();
          return Object.assign(
            new ReadableStream({
              async pull(controller) {
                let next;
                try {
                  next = await reader.read();
                } catch (error) {
                  await failFirst(error).catch((e) => controller.error(e));
                  return;
                }
                if (next.done) controller.close();
                else controller.enqueue(next.value);
              },
              // A reader that stops leaves nothing to end the reply.
              cancel: async (reason) => {
                const error = reason ?? new Error("The stream was cancelled");
                try {
                  await reader.cancel(reason);
                } finally {
                  try {
                    await fail(errorToString(error));
                  } finally {
                    stop(error);
                  }
                }
              },
            }),
            // The AI SDK's own iterator, for runtimes without a native one.
            { [Symbol.asyncIterator]: source[Symbol.asyncIterator] },
          );
        },
      });
    }
    const metadata: GenerationOutputMetadata = omitUndefined({
      promptMessageId,
      order,
      savedMessages: getSavedMessages(),
      messageId: promptMessageId,
    });
    return Object.assign(stream, metadata);
  }

  /**
   * Save a message to the thread.
   * @param ctx A ctx object from a mutation or action.
   * @param args The message and what to associate it with (user / thread)
   * You can pass extra metadata alongside the message, e.g. associated fileIds.
   * @returns The messageId of the saved message.
   */
  async saveMessage(
    ctx: MutationCtx | ActionCtx,
    args: SaveMessageArgs & {
      /**
       * If true, it will not generate embeddings for the message.
       * Useful if you're saving messages in a mutation where you can't run `fetch`.
       * You can generate them asynchronously by using the scheduler to run an
       * action later that calls `agent.generateAndSaveEmbeddings`.
       */
      skipEmbeddings?: boolean;
      /**
       * Generates the reply durably: this job, made with
       * {@link generateAction}, is scheduled in the same transaction as the
       * save, and a retry replays what its generation did.
       */
      generate?: GenerateAction;
    },
  ) {
    const { messages, repeated } = await this.saveMessages(
      ctx,
      omitUndefined({
        generate: args.generate,
        threadId: args.threadId,
        userId: args.userId,
        embeddings: args.embedding
          ? { model: args.embedding.model, vectors: [args.embedding.vector] }
          : undefined,
        messages:
          args.prompt !== undefined
            ? [{ role: "user", content: args.prompt }]
            : [args.message],
        metadata: args.metadata ? [args.metadata] : undefined,
        skipEmbeddings: args.skipEmbeddings,
        promptMessageId: args.promptMessageId,
        order: args.order,
        idempotencyKey: args.idempotencyKey,
        pendingMessageId: args.pendingMessageId,
      }),
    );
    const message = messages.at(-1)!;
    return { messageId: message._id, message, repeated };
  }

  /**
   * Runs the job of the thread's newest durable turn (or the prompt's) again
   * when it threw or crashed, up to four times. True when the turn's job runs
   * after the call: scheduled again, or still running. The step the crashed
   * attempt left open runs again: its recorded mutation calls replay, and its
   * execute tools run again.
   */
  async retryGeneration(
    ctx: MutationCtx,
    args: { threadId: string; promptMessageId?: string },
  ): Promise<boolean> {
    return ctx.runMutation(
      this.component.messages.retryGeneration,
      omitUndefined({
        threadId: args.threadId,
        promptMessageId: args.promptMessageId,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * Explicitly save messages associated with the thread (& user if provided)
   * If you have an embedding model set, it will also generate embeddings for
   * the messages.
   * @param ctx The ctx parameter to a mutation or action.
   * @param args The messages and context to save
   * @returns
   */
  async saveMessages(
    ctx: MutationCtx | ActionCtx,
    args: SaveMessagesArgs & {
      /**
       * Skip generating embeddings for the messages. Useful if you're
       * saving messages in a mutation where you can't run `fetch`.
       * You can generate them asynchronously by using the scheduler to run an
       * action later that calls `agent.generateAndSaveEmbeddings`.
       */
      skipEmbeddings?: boolean;
      /**
       * Generates the reply durably: this job, made with
       * {@link generateAction}, is scheduled in the same transaction as the
       * save, and a retry replays what its generation did.
       */
      generate?: GenerateAction;
    },
  ): Promise<{ messages: MessageDoc[]; repeated: boolean }> {
    let embeddings: { vectors: (number[] | null)[]; model: string } | undefined;
    const { skipEmbeddings, generate, ...rest } = args;
    if (args.embeddings) {
      embeddings = args.embeddings;
    } else if (!skipEmbeddings && this.getEmbeddingModel()) {
      if (!("runAction" in ctx)) {
        console.warn(
          "You're trying to save messages and generate embeddings, but you're in a mutation. " +
            "Pass `skipEmbeddings: true` to skip generating embeddings in the mutation and skip this warning. " +
            "They will be generated lazily when you generate or stream text / objects. " +
            "You can explicitly generate them asynchronously by using the scheduler to run an action later that calls `agent.generateAndSaveEmbeddings`.",
        );
      } else if ("workflowId" in ctx) {
        console.warn(
          "You're trying to save messages and generate embeddings, but you're in a workflow. " +
            "Pass `skipEmbeddings: true` to skip generating embeddings in the workflow and skip this warning. " +
            "They will be generated lazily when you generate or stream text / objects. " +
            "You can explicitly generate them asynchronously by using the scheduler to run an action later that calls `agent.generateAndSaveEmbeddings`.",
        );
      } else {
        // A repeat returns before it embeds: the save would discard them. A
        // keyed save of no messages goes on to the save, which refuses it.
        if (args.idempotencyKey !== undefined && args.messages.length > 0) {
          const saved = await ctx.runQuery(
            this.component.messages.getSavedMessages,
            omitUndefined({
              threadId: args.threadId,
              userId: args.userId ?? undefined,
              idempotencyKey: args.idempotencyKey,
              pendingMessageId: args.pendingMessageId,
            }),
          );
          if (saved) return { messages: saved, repeated: true };
        }
        embeddings = await this.generateEmbeddings(
          ctx,
          { userId: args.userId ?? undefined, threadId: args.threadId },
          args.messages,
        );
      }
    }
    const { messages, repeated } = await saveAgentMessages(
      ctx,
      this.component,
      omitUndefined({
        ...rest,
        generate: await jobHandle(generate),
        agentName: this.options.name,
        embeddings,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
    return { messages, repeated: !!repeated };
  }

  /**
   * List messages from a thread.
   * @param ctx A ctx object from a query, mutation, or action.
   * @param args.threadId The thread to list messages from.
   * @param args.paginationOpts Pagination options (e.g. via usePaginatedQuery).
   * @param args.excludeToolMessages Whether to exclude tool messages.
   *   False by default.
   * @param args.statuses What statuses to include. All by default.
   * @returns The MessageDoc's in a format compatible with usePaginatedQuery.
   */
  async listMessages(
    ctx: QueryCtx | MutationCtx | ActionCtx,
    args: {
      threadId: string;
      paginationOpts: PaginationOptions;
      excludeToolMessages?: boolean;
      statuses?: MessageStatus[];
    },
  ): Promise<PaginationResult<MessageDoc>> {
    return listMessages(ctx, this.component, args);
  }

  /**
   * A function that handles fetching stream deltas, used with the React hooks
   * `useThreadMessages` or `useStreamingThreadMessages`.
   * @param ctx A ctx object from a query, mutation, or action.
   * @param args.threadId The thread to sync streams for.
   * @param args.streamArgs The stream arguments with per-stream cursors.
   * @returns The deltas for each stream from their existing cursor.
   */
  async syncStreams(
    ctx: QueryCtx | MutationCtx | ActionCtx,
    args: {
      threadId: string;
      streamArgs: StreamArgs | undefined;
      // By default, only streaming ones. "streaming" also includes a stopped
      // stream awaiting its reply's fill, reported as "aborted".
      includeStatuses?: ("streaming" | "finished" | "aborted")[];
    },
  ): Promise<SyncStreamsReturnValue | undefined> {
    return syncStreams(ctx, this.component, args);
  }

  /**
   * Fetch the context messages for a thread.
   * @param ctx Either a query, mutation, or action ctx.
   *   If it is not an action context, you can't do text or
   *   vector search.
   * @param args The associated thread, user, message
   * @returns
   */
  async fetchContextMessages(
    ctx: QueryCtx | MutationCtx | ActionCtx,
    args: {
      userId: string | undefined;
      threadId: string | undefined;
      /**
       * If targetMessageId is not provided, this text will be used
       * for text and vector search
       */
      searchText?: string;
      /**
       * If provided, it will use this message for text/vector search (if enabled)
       * and will only fetch messages up to (and including) this message's "order"
       */
      targetMessageId?: string;
      /**
       * @deprecated use searchText and targetMessageId instead
       */
      messages?: (ModelMessage | Message)[];
      /**
       * @deprecated use targetMessageId instead
       */
      upToAndIncludingMessageId?: string;
      contextOptions: ContextOptions | undefined;
    },
  ): Promise<MessageDoc[]> {
    assert(args.userId || args.threadId, "Specify userId or threadId");
    const { contextOptions } = optionsOver(
      this.options,
      omitUndefined({
        contextOptions: args.contextOptions,
      }),
    );
    return fetchContextMessages(ctx, this.component, {
      ...args,
      contextOptions: contextOptions ?? {},
      getEmbedding: async (text) => {
        assert(
          "runAction" in ctx && "storage" in ctx,
          "ActionCtx is required for vector search",
        );
        const embeddingModel = this.getEmbeddingModel();
        assert(
          embeddingModel,
          "An embeddingModel (or textEmbeddingModel) is required to be set on the Agent that you're doing vector search with",
        );
        return {
          embedding: (
            await embedMany(ctx, {
              ...this.options,
              agentName: this.options.name,
              userId: args.userId,
              threadId: args.threadId,
              values: [text],
            })
          ).embeddings[0],
          embeddingModel: embeddingModel,
        };
      },
    });
  }

  /**
   * Get the metadata for a thread.
   * @param ctx A ctx object from a query, mutation, or action.
   * @param args.threadId The thread to get the metadata for.
   * @returns The metadata for the thread.
   */
  async getThreadMetadata(
    ctx: QueryCtx | MutationCtx | ActionCtx,
    args: { threadId: string },
  ): Promise<ThreadDoc> {
    return getThreadMetadata(ctx, this.component, args);
  }

  /**
   * Update the metadata for a thread.
   * @param ctx A ctx object from a mutation or action.
   * @param args.threadId The thread to update the metadata for.
   * @param args.patch The patch to apply to the thread.
   * @returns The updated thread metadata.
   */
  async updateThreadMetadata(
    ctx: MutationCtx | ActionCtx,
    args: {
      threadId: string;
      patch: Partial<
        Pick<ThreadDoc, (typeof threadFieldsSupportingPatch)[number]>
      >;
    },
  ): Promise<ThreadDoc> {
    const thread = await runMutation(
      ctx,
      this.component.threads.updateThread,
      args,
    );
    return thread;
  }

  /**
   * Get the embeddings for a set of messages.
   * @param messages The messages to get the embeddings for.
   * @returns The embeddings for the messages.
   */
  async generateEmbeddings(
    ctx: ActionCtx,
    args: { userId: string | undefined; threadId: string | undefined },
    messages: (ModelMessage | Message)[],
  ): Promise<
    | {
        vectors: (number[] | null)[];
        dimension: VectorDimension;
        model: string;
      }
    | undefined
  > {
    return embedMessages(
      ctx,
      { ...args, ...this.options, agentName: this.options.name },
      messages,
    );
  }

  /**
   * Generate embeddings for a set of messages, and save them to the database.
   * It will not generate or save embeddings for messages that already have an
   * embedding.
   * @param ctx The ctx parameter to an action.
   * @param args The messageIds to generate embeddings for.
   */
  async generateAndSaveEmbeddings(
    ctx: ActionCtx,
    args: { messageIds: string[] },
  ) {
    const messages = (
      await ctx.runQuery(this.component.messages.getMessagesByIds, {
        messageIds: args.messageIds,
      })
    ).filter((m): m is NonNullable<typeof m> => m !== null);
    if (messages.length !== args.messageIds.length) {
      throw new Error(
        "Some messages were not found: " +
          args.messageIds
            .filter((id) => !messages.some((m) => m?._id === id))
            .join(", "),
      );
    }
    if (messages.some((m) => !m.message)) {
      throw new Error(
        "Some messages don't have a message: " +
          messages
            .filter((m) => !m.message)
            .map((m) => m._id)
            .join(", "),
      );
    }
    const embeddingModel = this.getEmbeddingModel();
    if (!embeddingModel) {
      throw new Error(
        "No embeddings were generated for the messages. You must pass an embeddingModel (or textEmbeddingModel) to the agent constructor.",
      );
    }
    await generateAndSaveEmbeddings(
      ctx,
      this.component,
      {
        ...this.options,
        agentName: this.options.name,
        threadId: messages[0].threadId,
        userId: messages[0].userId,
        embeddingModel,
      },
      messages,
    );
  }

  /**
   * Approve a tool call that requires human approval.
   * Saves a `tool-approval-response` message to the thread.
   * Without `generate`, call `agent.streamText` or `agent.generateText`
   * with `promptMessageId` set to the returned `messageId` to continue
   * generation — the AI SDK will automatically execute the approved tool.
   * With `generate`, the generation continues on its own: don't also
   * continue it.
   *
   * The approval response is attached to the same generation order as the
   * original approval request, preserving tool_call/tool_result adjacency in
   * the continuation context even if newer thread messages exist.
   *
   * @param ctx A ctx object from a mutation.
   * @param args.threadId The thread containing the tool call.
   * @param args.approvalId The approval ID from the tool-approval-request part.
   * @param args.reason Optional reason for approval.
   * @param args.generate Continues durably with this job once every decision
   * of the step is in: a waiting turn continues, and a plain generation's
   * step starts a turn at its last decision, so pass it with that one.
   * @returns The messageId of the saved approval response message.
   */
  async approveToolCall(
    ctx: MutationCtx,
    args: {
      threadId: string;
      approvalId: string;
      reason?: string;
      generate?: GenerateAction;
    },
  ): Promise<{ messageId: string }> {
    return this.respondToToolCallApproval(ctx, { ...args, approved: true });
  }

  /**
   * Deny a tool call that requires human approval.
   * Saves a `tool-approval-response` message to the thread.
   * Without `generate`, call `agent.streamText` or `agent.generateText`
   * with `promptMessageId` set to the returned `messageId` to continue
   * generation — the AI SDK will automatically create an `execution-denied`
   * result and let the model respond accordingly.
   * With `generate`, the generation continues on its own: don't also
   * continue it.
   *
   * @param ctx A ctx object from a mutation.
   * @param args.threadId The thread containing the tool call.
   * @param args.approvalId The approval ID from the tool-approval-request part.
   * @param args.reason Optional reason for denial.
   * @param args.generate Continues durably with this job once every decision
   * of the step is in: a waiting turn continues, and a plain generation's
   * step starts a turn at its last decision, so pass it with that one.
   * @returns The messageId of the saved denial response message.
   */
  async denyToolCall(
    ctx: MutationCtx,
    args: {
      threadId: string;
      approvalId: string;
      reason?: string;
      generate?: GenerateAction;
    },
  ): Promise<{ messageId: string }> {
    return this.respondToToolCallApproval(ctx, { ...args, approved: false });
  }

  private respondToToolCallApproval(
    ctx: MutationCtx,
    {
      threadId,
      generate,
      ...decision
    }: {
      threadId: string;
      approvalId: string;
      approved: boolean;
      reason?: string;
      generate?: GenerateAction;
    },
  ): Promise<{ messageId: string }> {
    return this.respondToToolCallApprovals(
      ctx,
      omitUndefined({
        threadId,
        decisions: [decision],
        generate,
      }),
    );
  }

  /**
   * Save approval decisions from one assistant request message atomically.
   * Without `generate`, continue generation explicitly with the returned
   * messageId.
   */
  async respondToToolCallApprovals(
    ctx: MutationCtx,
    args: {
      threadId: string;
      decisions: ToolCallApprovalDecision[];
      /**
       * Continues durably once every decision the step asked for is in,
       * scheduling this action in the same transaction. A waiting turn
       * continues if any one decision of its step carried it; a plain
       * generation's step starts a turn at its last decision, so pass it
       * with that one.
       */
      generate?: GenerateAction;
    },
  ): Promise<{ messageId: string }> {
    return ctx.runMutation(
      this.component.messages.respondToToolCallApprovals,
      omitUndefined({
        threadId: args.threadId,
        agentName: this.options.name,
        decisions: args.decisions.map(({ reason, ...decision }) => ({
          ...decision,
          ...(reason !== undefined && { reason }),
        })),
        onSaveMessages: await this.onSaveMessagesHandle(),
        generate: await jobHandle(args.generate),
      }),
    );
  }

  /**
   * Save the output of a client-side tool call (a tool without `execute`).
   * Saves a `tool-result` message on the call's generation order, so it stays
   * next to its call even if newer thread messages exist. Once every client
   * call in the step has an output, continue generation with
   * `promptMessageId` set to the returned `messageId`, or pass `generate` with
   * the last output instead of continuing it yourself. Continuing earlier
   * leaves the calls without outputs out of the step, and rejects their
   * outputs afterwards.
   *
   * Rejects a tool that is not a client tool of the agent (or of `tools`, when
   * passed), a call to another tool, a call that is not found or awaits
   * approval, a call that was already handled, and a call whose step already
   * continued.
   *
   * @param ctx A ctx object from a mutation.
   * @param args.threadId The thread containing the tool call.
   * @param args.tool The name of the client tool that was called.
   * @param args.toolCallId The ID of the tool call to answer.
   * @param args.output The tool's output. Or pass `state: "output-error"` and
   * `errorText` to save an error result.
   * @param args.tools The tools the generation was given, when they were
   * passed to it instead of set on the agent. Like a generation's `tools`,
   * they replace the agent's tools.
   * @returns The messageId of the saved tool result message.
   */
  async addToolOutput(
    ctx: MutationCtx,
    {
      threadId,
      tool,
      toolCallId,
      tools,
      generate,
      ...result
    }: {
      threadId: string;
      tool: string;
      toolCallId: string;
      tools?: ToolSet;
      /** Starts a durable turn at this output: this action is its job. */
      generate?: GenerateAction;
    } & (
      | { state?: "output-available"; output: unknown; errorText?: never }
      | { state: "output-error"; errorText: string; output?: never }
    ),
  ): Promise<{ messageId: string }> {
    const toolSet: ToolSet | undefined = tools ?? this.options.tools;
    if (!toolSet || !Object.hasOwn(toolSet, tool)) {
      throw new Error(
        `Tool ${tool} is not in ${tools ? "the tools passed" : "the agent's tools"}`,
      );
    }
    if (toolSet[tool].execute) {
      throw new Error(`Tool ${tool} is not a client tool: it has execute`);
    }
    return ctx.runMutation(
      this.component.messages.respondToToolCallApprovals,
      omitUndefined({
        threadId,
        agentName: this.options.name,
        decisions: [],
        outputs: [
          {
            toolCallId,
            toolName: tool,
            output:
              result.state === "output-error"
                ? { type: "error-text", value: result.errorText }
                : typeof result.output === "string"
                  ? { type: "text", value: result.output }
                  : encodeToolJsonFields(
                      { type: "json" as const, value: result.output ?? null },
                      ["value"],
                      "providerOptions",
                    ),
          },
        ],
        onSaveMessages: await this.onSaveMessagesHandle(),
        generate: await jobHandle(generate),
      }),
    );
  }

  /**
   * Explicitly save a "step" created by the AI SDK. For multi-step generation
   * loops, each SDK 7 step already owns its response messages.
   * @param ctx The ctx argument to a mutation or action.
   * @param args The Step generated by the AI SDK.
   */
  async saveStep<TOOLS extends ToolSet>(
    ctx: ActionCtx,
    args: {
      userId?: string;
      threadId: string;
      /**
       * The message this step is in response to.
       */
      promptMessageId: string;
      /**
       * The step to save, possibly including multiple tool calls.
       */
      step: StepResult<TOOLS>;
      /** @deprecated SDK 7 response messages are step-local. */
      previousStep?: StepResult<TOOLS>;
      /**
       * The model used to generate the step.
       * Defaults to the chat model for the Agent.
       */
      model?: string;
      /**
       * The provider of the model used to generate the step.
       * Defaults to the chat provider for the Agent.
       */
      provider?: string;
    },
  ): Promise<{ messages: MessageDoc[] }> {
    const { messages } = await serializeResponseMessages(
      ctx,
      this.component,
      args.step,
      {
        provider: args.provider ?? getProviderName(this.options.languageModel),
        model: args.model ?? getModelName(this.options.languageModel),
      },
      args.step.response.messages.length > 0
        ? args.step.response.messages
        : [{ role: "assistant", content: [] }],
    );
    const embeddings = await this.generateEmbeddings(
      ctx,
      { userId: args.userId, threadId: args.threadId },
      messages.map((m) => m.message),
    );
    const onSaveMessages = await this.onSaveMessagesHandle();
    return sendToolJson(messages, encodeToolJsonInMessages, (messages) =>
      ctx.runMutation(
        this.component.messages.addMessages,
        omitUndefined({
          userId: args.userId,
          threadId: args.threadId,
          agentName: this.options.name,
          promptMessageId: args.promptMessageId,
          messages,
          embeddings,
          failPendingSteps: false,
          onSaveMessages,
        }),
      ),
    );
  }

  /**
   * Manually save the result of a generateObject call to the thread.
   * This happens automatically when using {@link generateObject} or {@link streamObject}
   * from the `thread` object created by {@link continueThread} or {@link createThread}.
   * @param ctx The context passed from the mutation or action function calling this.
   * @param args The arguments to the saveObject function.
   * @deprecated Use {@link generateText} or {@link streamText} with `output`,
   * which save their own messages.
   */
  async saveObject(
    ctx: ActionCtx,
    args: {
      userId: string | undefined;
      threadId: string;
      promptMessageId: string;
      model: string | undefined;
      provider: string | undefined;
      result: GenerateObjectResult<unknown>;
      metadata?: Omit<MessageWithMetadata, "message">;
    },
  ): Promise<{ messages: MessageDoc[] }> {
    const { messages } = await serializeObjectResult(
      ctx,
      this.component,
      args.result,
      {
        model:
          args.model ??
          args.metadata?.model ??
          getModelName(this.options.languageModel),
        provider:
          args.provider ??
          args.metadata?.provider ??
          getProviderName(this.options.languageModel),
      },
    );
    const embeddings = await this.generateEmbeddings(
      ctx,
      { userId: args.userId, threadId: args.threadId },
      messages.map((m) => m.message),
    );

    return ctx.runMutation(
      this.component.messages.addMessages,
      omitUndefined({
        userId: args.userId,
        threadId: args.threadId,
        promptMessageId: args.promptMessageId,
        failPendingSteps: false,
        messages,
        embeddings,
        agentName: this.options.name,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * Commit or rollback a message that was pending.
   * This is done automatically when saving messages by default.
   * If creating pending messages, you can call this when the full "transaction" is done.
   * @param ctx The ctx argument to your mutation or action.
   * @param args What message to save. Generally the parent message sent into
   *   the generateText call.
   */
  async finalizeMessage(
    ctx: MutationCtx | ActionCtx,
    args: {
      messageId: string;
      result: { status: "failed"; error: string } | { status: "success" };
    },
  ): Promise<void> {
    await runMutation(
      ctx,
      this.component.messages.finalizeMessage,
      omitUndefined({
        messageId: args.messageId,
        result: args.result,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * Update a message by its id. It throws for a pending message, as it always
   * sets a status: a pending reply is its generation's until it ends, so end
   * it with `finalizeMessage` first.
   * @param ctx The ctx argument to your mutation or action.
   * @param args The message fields to update.
   */
  async updateMessage(
    ctx: MutationCtx | ActionCtx,
    args: {
      /** The id of the message to update. */
      messageId: string;
      patch: {
        /** The message to replace the existing message. */
        message: ModelMessage | Message;
        /** The status to set on the message. */
        status: "success" | "error";
        /** The error message to set on the message. */
        error?: string;
        /**
         * These will override the fileIds in the message.
         * To remove all existing files, pass an empty array.
         * If passing in a new message, pass in the fileIds you explicitly want to keep
         * from the previous message, as the new files generated from the new message
         * will be added to the list.
         * If you pass undefined, it will not change the fileIds unless new
         * files are generated from the message. In that case, the new fileIds
         * will replace the old fileIds.
         */
        fileIds?: string[];
        /** The reasoning text to replace the existing one. Pass "" to clear it. */
        reasoning?: string;
        /**
         * The reasoning details to replace the existing ones.
         * Pass an empty array to clear them.
         */
        reasoningDetails?: MessageDoc["reasoningDetails"];
      };
    },
  ): Promise<void> {
    const { message, fileIds } = await serializeMessage(
      ctx,
      this.component,
      args.patch.message,
    );
    const onSaveMessages = await this.onSaveMessagesHandle();
    await sendToolJson([{ message }], encodeToolJsonInMessages, ([encoded]) =>
      runMutation(
        ctx,
        this.component.messages.updateMessage,
        omitUndefined({
          messageId: args.messageId,
          patch: omitUndefined({
            message: encoded.message,
            fileIds: args.patch.fileIds
              ? [...args.patch.fileIds, ...(fileIds ?? [])]
              : fileIds,
            status: args.patch.status === "success" ? "success" : "failed",
            error: args.patch.error,
            reasoning: args.patch.reasoning,
            reasoningDetails: args.patch.reasoningDetails,
          }),
          onSaveMessages,
        }),
      ),
    );
  }

  /**
   * Delete multiple messages by their ids, including their embeddings
   * and reduce the refcount of any files they reference.
   * @param ctx The ctx argument to your mutation or action.
   * @param args The ids of the messages to delete.
   */
  async deleteMessages(
    ctx: MutationCtx | ActionCtx,
    args: { messageIds: string[] },
  ): Promise<void> {
    await ctx.runMutation(
      this.component.messages.deleteByIds,
      omitUndefined({
        messageIds: args.messageIds,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * Delete a single message by its id, including its embedding
   * and reduce the refcount of any files it references.
   * @param ctx The ctx argument to your mutation or action.
   * @param args The id of the message to delete.
   */
  async deleteMessage(
    ctx: MutationCtx | ActionCtx,
    args: { messageId: string },
  ): Promise<void> {
    await ctx.runMutation(
      this.component.messages.deleteByIds,
      omitUndefined({
        messageIds: [args.messageId],
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * Delete a range of messages by their order and step order.
   * Each "order" is a set of associated messages in response to the message
   * at stepOrder 0.
   * The (startOrder, startStepOrder) is inclusive
   * and the (endOrder, endStepOrder) is exclusive.
   * To delete all messages at "order" 1, you can pass:
   * `{ startOrder: 1, endOrder: 2 }`
   * To delete a message at step (order=1, stepOrder=1), you can pass:
   * `{ startOrder: 1, startStepOrder: 1, endOrder: 1, endStepOrder: 2 }`
   * To delete all messages between (1, 1) up to and including (3, 5), you can pass:
   * `{ startOrder: 1, startStepOrder: 1, endOrder: 3, endStepOrder: 6 }`
   *
   * If it cannot do it in one transaction, it returns information you can use
   * to resume the deletion.
   * e.g.
   * ```ts
   * let isDone = false;
   * let lastOrder = args.startOrder;
   * let lastStepOrder = args.startStepOrder ?? 0;
   * while (!isDone) {
   *   // eslint-disable-next-line @typescript-eslint/no-explicit-any
   *   ({ isDone, lastOrder, lastStepOrder } = await agent.deleteMessageRange(
   *     ctx,
   *     {
   *       threadId: args.threadId,
   *       startOrder: lastOrder,
   *       startStepOrder: lastStepOrder,
   *       endOrder: args.endOrder,
   *       endStepOrder: args.endStepOrder,
   *     }
   *   ));
   * }
   * ```
   * @param ctx The ctx argument to your mutation or action.
   * @param args The range of messages to delete.
   */
  async deleteMessageRange(
    ctx: MutationCtx | ActionCtx,
    args: {
      threadId: string;
      startOrder: number;
      startStepOrder?: number;
      endOrder: number;
      endStepOrder?: number;
    },
  ): Promise<{ isDone: boolean; lastOrder?: number; lastStepOrder?: number }> {
    return ctx.runMutation(
      this.component.messages.deleteByOrder,
      omitUndefined({
        threadId: args.threadId,
        startOrder: args.startOrder,
        startStepOrder: args.startStepOrder,
        endOrder: args.endOrder,
        endStepOrder: args.endStepOrder,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * Delete a thread and all its messages and streams asynchronously (in batches)
   * This uses a mutation to that processes one page and recursively queues the
   * next page for deletion.
   * @param ctx The ctx argument to your mutation or action.
   * @param args The id of the thread to delete and optionally the page size to use for the delete.
   */
  async deleteThreadAsync(
    ctx: MutationCtx | ActionCtx,
    args: { threadId: string; pageSize?: number },
  ): Promise<void> {
    await ctx.runMutation(
      this.component.threads.deleteAllForThreadIdAsync,
      omitUndefined({
        threadId: args.threadId,
        limit: args.pageSize,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * Delete a thread and all its messages and streams synchronously.
   * This uses an action to iterate through all pages. If the action fails
   * partway, it will not automatically restart.
   * @param ctx The ctx argument to your action.
   * @param args The id of the thread to delete and optionally the page size to use for the delete.
   */
  async deleteThreadSync(
    ctx: ActionCtx,
    args: { threadId: string; pageSize?: number },
  ): Promise<void> {
    await ctx.runAction(
      this.component.threads.deleteAllForThreadIdSync,
      omitUndefined({
        threadId: args.threadId,
        limit: args.pageSize,
        onSaveMessages: await this.onSaveMessagesHandle(),
      }),
    );
  }

  /**
   * WORKFLOW UTILITIES
   */

  /**
   * @deprecated use {@link createThread} from within a Workflow directly
   * Create a mutation that creates a thread so you can call it from a Workflow.
   * e.g.
   * ```ts
   * // in convex/foo.ts
   * export const createThread = weatherAgent.createThreadMutation();
   *
   * const workflow = new WorkflowManager(components.workflow);
   * export const myWorkflow = workflow.define({
   *   args: {},
   *   handler: async (step) => {
   *     const { threadId } = await createThread(step, components.agent, { ... });
   *     // use the threadId to generate text, object, etc.
   *   },
   * });
   * ```
   * @returns A mutation that creates a thread.
   */
  createThreadMutation() {
    return internalMutationGeneric({
      args: {
        userId: v.optional(v.string()),
        title: v.optional(v.string()),
        summary: v.optional(v.string()),
      },
      handler: async (ctx, args): Promise<{ threadId: string }> => {
        const { threadId } = await this.createThread(ctx, args);
        return { threadId };
      },
    });
  }

  /**
   * Create an action out of this agent so you can call it from workflows or other actions
   * without a wrapping function.
   * @param spec Configuration for the agent acting as an action, including
   *   {@link ContextOptions}, {@link StorageOptions}, and {@link stopWhen}.
   */
  asTextAction<
    DataModel extends GenericDataModel,
    OUTPUT extends AISDKOutput.Output = never,
  >(
    spec: MaybeCustomCtx<CustomCtx, DataModel, AgentTools> & {
      /**
       * Whether to stream the text.
       * If false, it will generate the text in a single call. (default)
       * If true or {@link StreamingOptions}, it will stream the text from the LLM
       * and save the chunks to the database with the options you specify, or the
       * defaults if you pass true.
       */
      stream?: boolean | StreamingOptions;
      /**
       * When to stop generating text.
       * Defaults to the {@link Agent["options"].stopWhen} option.
       */
      stopWhen?: StopCondition<AgentTools> | Array<StopCondition<AgentTools>>;
      /**
       * Structured output, such as `Output.object({ schema })`, which the
       * action returns as `output`.
       */
      output?: OUTPUT;
    } & Options,
    overrides?: AgentCallSettings,
  ) {
    return internalActionGeneric({
      args: vTextArgs,
      handler: async (ctx_, args) => {
        const stream =
          args.stream === true ? spec?.stream || true : (spec?.stream ?? false);
        const {
          userId,
          threadId,
          prompt,
          messages,
          maxSteps,
          system,
          ...rest
        } = args;
        const targetArgs = omitUndefined<{
          userId?: string;
          threadId?: string;
        }>({ userId, threadId });
        const llmArgs = {
          stopWhen: spec?.stopWhen,
          output: spec?.output,
          ...overrides,
          ...omit(rest, ["storageOptions", "contextOptions", "stream"]),
          instructions: system,
          messages: messages?.map(toModelMessage),
          prompt: Array.isArray(prompt) ? prompt.map(toModelMessage) : prompt,
          toolChoice: args.toolChoice as ToolChoice<AgentTools>,
        } as any;
        if (maxSteps) {
          llmArgs.stopWhen = isStepCount(maxSteps);
        }
        const opts = omitUndefined<
          Options & { saveStreamDeltas?: boolean | StreamingOptions }
        >({
          ...pick(spec, ["contextOptions", "storageOptions"]),
          ...pick(args, ["contextOptions", "storageOptions"]),
          saveStreamDeltas: stream,
        });
        const ctx = withCustomCtx(
          ctx_,
          spec?.customCtx,
          targetArgs,
          llmArgs,
        ) as GenericActionCtx<GenericDataModel> & CustomCtx;
        const readOutput = async (output: () => unknown) =>
          (spec?.output
            ? convexToJson((await output()) as Value)
            : undefined) as [OUTPUT] extends [never]
            ? undefined
            : InferGenerateOutput<OUTPUT>;
        if (stream) {
          const result = await this.streamText<any>(
            ctx,
            targetArgs,
            llmArgs,
            opts,
          );
          await result.consumeStream();
          return {
            text: await result.text,
            output: await readOutput(() => result.output),
            promptMessageId: result.promptMessageId,
            order: result.order,
            finishReason: await result.finishReason,
            warnings: await result.warnings,
            savedMessageIds: result.savedMessages?.map((m) => m._id) ?? [],
          };
        } else {
          const res = await this.generateText<any>(
            ctx,
            targetArgs,
            llmArgs,
            opts,
          );
          return {
            text: res.text,
            output: await readOutput(() => res.output),
            promptMessageId: res.promptMessageId,
            order: res.order,
            finishReason: res.finishReason,
            warnings: res.warnings,
            savedMessageIds: res.savedMessages?.map((m) => m._id) ?? [],
          };
        }
      },
    });
  }
  /**
   * A turn's job, to pass as `generate`. It answers the turn's prompt with
   * `streamText`, saving deltas with the default streaming options, as the
   * turn's `userId`. The spec takes `streamText`'s args, such as `model`,
   * `tools` or `stopWhen`, over this Agent's config, and `prepareCall` returns
   * those that need `ctx`. The job records its own return, so a job that
   * crashed is one that never recorded it. An Agent with a custom ctx passes
   * `customCtx`, as with {@link asTextAction}. It throws for an Agent whose
   * `storageOptions.saveMessages` is `"none"`.
   */
  generateAction<
    Ctx extends object,
    DataModel extends GenericDataModel = GenericDataModel,
    TOOLS extends ToolSet | undefined = undefined,
  >(
    this: Agent<Ctx, AgentTools>,
    ...[spec]: Ctx extends Record<string, unknown>
      ? [spec: GenerateActionSpec<Ctx, DataModel, AgentTools, TOOLS>]
      : [spec?: GenerateActionSpec<Ctx, DataModel, AgentTools, TOOLS>]
  ) {
    if (this.options.storageOptions?.saveMessages === "none") {
      throw new Error(
        'A durable turn saves its prompt and reply, so it can\'t use saveMessages "none"',
      );
    }
    const {
      customCtx,
      retryFailures = true,
      prepareCall,
      ...streamTextArgs
    } = (spec ?? {}) as GenerateActionSpec<Ctx, DataModel, AgentTools, TOOLS>;
    return internalActionGeneric({
      args: {
        threadId: v.string(),
        promptMessageId: v.string(),
        turn: v.string(),
        userId: v.optional(v.string()),
      },
      handler: async (ctx_, args): Promise<GenerateActionReturn> => {
        const targetArgs = omitUndefined<{
          threadId: string;
          userId?: string;
        }>({ threadId: args.threadId, userId: args.userId });
        await runTurnJob(
          ctx_,
          this.component,
          args,
          retryFailures,
          async () => {
            const prepared = await prepareCall?.(
              ctx_ as unknown as GenericActionCtx<DataModel>,
              { ...targetArgs, promptMessageId: args.promptMessageId },
            );
            const llmArgs = {
              ...streamTextArgs,
              ...prepared,
              promptMessageId: args.promptMessageId,
              [TURN]: args.turn,
            } as unknown as StreamingTextArgs<AgentTools, TOOLS>;
            const ctx = withCustomCtx(
              ctx_,
              customCtx,
              targetArgs,
              llmArgs,
            ) as GenericActionCtx<GenericDataModel> & Ctx;
            const result = await this.streamText(ctx, targetArgs, llmArgs, {
              saveStreamDeltas: true,
            });
            await result.consumeStream();
          },
        );
        return null as unknown as GenerateActionReturn;
      },
    });
  }

  /**
   * Create an action that generates an object out of this agent so you can call
   * it from workflows or other actions without a wrapping function.
   * @param spec Configuration for the agent acting as an action, including
   * the normal parameters to {@link generateObject}, plus {@link ContextOptions}
   * and stopWhen.
   * @deprecated Use {@link asTextAction} with `output`.
   */
  asObjectAction<T, DataModel extends GenericDataModel>(
    objectArgs: GenerateObjectArgs<FlexibleSchema<T>> & Partial<AgentPrompt>,
    options?: Options & MaybeCustomCtx<CustomCtx, DataModel, AgentTools>,
  ) {
    return internalActionGeneric({
      args: vSafeObjectArgs,
      handler: async (ctx_, args) => {
        const { userId, threadId, callSettings, system, ...rest } = args;
        const {
          instructions: configuredInstructions,
          system: configuredSystem,
          ...configuredObjectArgs
        } = objectArgs;
        const overrides = pick(rest, ["contextOptions", "storageOptions"]);
        const targetArgs = omitUndefined<{
          userId?: string;
          threadId?: string;
        }>({ userId, threadId });
        const llmArgs = {
          ...configuredObjectArgs,
          ...callSettings,
          ...omit(rest, ["storageOptions", "contextOptions"]),
          instructions: system ?? configuredInstructions ?? configuredSystem,
          messages: args.messages?.map(toModelMessage),
          prompt: Array.isArray(args.prompt)
            ? args.prompt.map(toModelMessage)
            : args.prompt,
        } as GenerateObjectArgs<FlexibleSchema<T>>;
        const ctx = withCustomCtx(
          ctx_,
          options?.customCtx,
          targetArgs,
          llmArgs,
        ) as GenericActionCtx<GenericDataModel> & CustomCtx;
        const value = await this.generateObject(
          ctx,
          targetArgs,
          llmArgs,
          omitUndefined({
            ...this.options,
            ...options,
            ...overrides,
          }),
        );
        return {
          object: convexToJson(value.object as Value) as T,
          promptMessageId: value.promptMessageId,
          order: value.order,
          finishReason: value.finishReason,
          warnings: value.warnings,
          savedMessageIds: value.savedMessages?.map((m) => m._id) ?? [],
        };
      },
    });
  }

  /**
   * @deprecated Use {@link saveMessages} directly instead.
   */
  asSaveMessagesMutation() {
    return internalMutationGeneric({
      args: {
        threadId: v.string(),
        userId: v.optional(v.string()),
        promptMessageId: v.optional(v.string()),
        order: v.optional(v.union(v.number(), v.literal("next"))),
        messages: v.array(vMessageWithMetadata),
        failPendingSteps: v.optional(v.boolean()),
        embeddings: v.optional(vMessageEmbeddings),
      },
      handler: async (ctx, args) => {
        const { messages } = await this.saveMessages(ctx, {
          ...args,
          messages: args.messages.map((m) => toModelMessage(m.message)),
          metadata: args.messages.map(({ message: _, ...m }) => m),
          skipEmbeddings: true,
        });
        return {
          lastMessageId: messages.at(-1)!._id,
          messages: messages.map((m) => pick(m, ["_id", "order", "stepOrder"])),
        };
      },
    });
  }
}
