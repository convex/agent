import {
  isStepCount,
  type GenerateObjectResult,
  type IdGenerator,
  type Instructions,
  type LanguageModel,
  type ModelMessage,
  type PrepareStepFunction,
  type StepResult,
  type StopCondition,
  type ToolSet,
} from "ai";
import type { Context } from "@ai-sdk/provider-utils";
import {
  serializeResponseMessages,
  serializeObjectResult,
} from "../mapping.js";
import { embedMessages, fetchPromptContext } from "./search.js";
import type {
  ActionCtx,
  AgentCallSettings,
  AgentComponent,
  AgentLanguageModel,
  AgentPrompt,
  WithoutModel,
  Config,
  Options,
} from "./types.js";
import type { Message, MessageDoc } from "../../validators.js";
import {
  getModelName,
  getProviderName,
  type ModelOrMetadata,
} from "../../shared.js";
import { wrapTools, type ToolCtx } from "./createTool.js";
import type { Agent } from "../index.js";
import { assert, omit } from "convex-helpers";
import { saveInputMessages } from "./saveInputMessages.js";
import { approvalClaims } from "./approvalClaims.js";
import { errorToString } from "./utils.js";
import {
  GENERATION,
  replayPlan,
  failureOf,
  stepModels,
  type GenerationState,
  type TurnResume,
} from "./durable.js";
import {
  encodeToolJsonInMessages,
  sendToolJson,
} from "../../streaming/toolJson.js";
import {
  createFunctionHandle,
  type GenericActionCtx,
  type GenericDataModel,
} from "convex/server";

export function resolveUsageModel(
  toSave: { step: { model?: ModelOrMetadata } } | { object: unknown },
  activeModel: ModelOrMetadata,
): ModelOrMetadata {
  return "step" in toSave ? (toSave.step.model ?? activeModel) : activeModel;
}

type RawRequestResponseInclude = Record<string, boolean>;

/**
 * The raw handler promises request and, for non-streaming calls, response
 * bodies. Preserve explicit caller choices while opting in to those bodies.
 */
function rawRequestResponseInclude(
  args: {
    experimental_include?: RawRequestResponseInclude;
    include?: RawRequestResponseInclude;
  },
  enabled: boolean,
  operation:
    | "generateText"
    | "streamText"
    | "generateObject"
    | "streamObject"
    | undefined,
): RawRequestResponseInclude | undefined {
  if (!enabled) return undefined;

  const requested = {
    ...args.experimental_include,
    ...args.include,
  };
  return {
    ...requested,
    requestBody: requested.requestBody ?? true,
    ...(operation === "generateText" || operation === "generateObject"
      ? { responseBody: requested.responseBody ?? true }
      : {}),
  };
}

// A stream that fails to start stops the generation before the AI SDK starts
// it, so the generation's onAbort is called here, and as the AI SDK calls it,
// a throwing one doesn't change the failure.
async function abortBeforeStart(args: object, callId: string, reason: unknown) {
  const { onAbort } = args as {
    onAbort?: (event: {
      callId: string;
      steps: never[];
      reason?: unknown;
    }) => unknown;
  };
  await Promise.resolve()
    .then(() => onAbort?.({ callId, steps: [], reason }))
    .catch(() => {});
}

type Part = { type: string; toolCallId?: string };
const partsOf = (m: MessageDoc) =>
  Array.isArray(m.message?.content) ? (m.message.content as Part[]) : [];

/**
 * The saved rows a durable retry's replay emits again: its steps' model
 * output and the results of those steps' own calls. Results answering an
 * earlier request (approved calls) stay in the context.
 */
function reemitted(replay: TurnResume["replay"]) {
  const docs = replay.flatMap((r) => r.messages);
  const calls = new Set(
    docs
      .flatMap(partsOf)
      .filter((p) => p.type === "tool-call")
      .map((p) => p.toolCallId),
  );
  return new Set(
    docs
      .filter(
        (m) =>
          m.message?.role === "assistant" ||
          (m.message?.role === "tool" &&
            partsOf(m).every(
              (p) => p.type !== "tool-result" || calls.has(p.toolCallId),
            )),
      )
      .map((m) => m._id),
  );
}
export async function startGeneration<
  T,
  Tools extends ToolSet = ToolSet,
  CustomCtx extends object = object,
  RUNTIME_CONTEXT extends Context = Context,
>(
  ctx: ActionCtx & CustomCtx,
  component: AgentComponent,
  /**
   * These are the arguments you'll pass to the LLM call such as
   * `generateText` or `streamText`. This function will look up the context
   * and provide functions to save the steps, abort the generation, and more.
   * The type of the arguments returned infers from the type of the arguments
   * you pass here.
   */
  args: T & {
    /**
     * If provided, this message will be used as the "prompt" for the LLM call,
     * instead of the prompt or messages.
     * This is useful if you want to first save a user message, then use it as
     * the prompt for the LLM call in another call.
     */
    promptMessageId?: string;
    /**
     * The model to use for the LLM calls. This will override the model specified
     * in the Agent constructor.
     */
    model?: AgentPrompt["model"];
    /**
     * The tools to use for the tool calls. This will override tools specified
     * in the Agent constructor or createThread / continueThread.
     */
    tools?: Tools;
    /**
     * The single prompt message to use for the LLM call. This will be the
     * last message in the context. If it's a string, it will be a user role.
     */
    prompt?: string | (ModelMessage | Message)[];
    /**
     * If provided alongside prompt, the ordering will be:
     * 1. system prompt
     * 2. search context
     * 3. recent messages
     * 4. these messages
     * 5. prompt messages, including those already on the same `order` as
     *   the promptMessageId message, if provided.
     */
    messages?: (ModelMessage | Message)[];
    instructions?: Instructions;
    /** @deprecated Use instructions. */
    system?: Instructions;
    allowSystemInMessages?: boolean;
    /**
     * The abort signal to be passed to the LLM call. If triggered, the pending
     * message is marked as failed where the AI SDK stops for it. If the
     * generation is asynchronously aborted, it will trigger this signal when
     * detected.
     */
    abortSignal?: AbortSignal;
    runtimeContext?: RUNTIME_CONTEXT;
    stopWhen?:
      | StopCondition<Tools, RUNTIME_CONTEXT>
      | Array<StopCondition<Tools, RUNTIME_CONTEXT>>;
    _internal?: { generateId?: IdGenerator };
  },
  {
    threadId,
    endsFromHooks,
    ...opts
  }: Options &
    Config & {
      userId?: string | null;
      threadId?: string;
      agentName: string;
      agentForToolCtx?: Agent;
      /**
       * Set by generateText and streamText, which end the generation from the
       * AI SDK's hooks, after the steps it finishes.
       */
      endsFromHooks?: boolean;
      /** Starts the generation's stream with its first save. */
      createStream?: { format: "UIMessageChunk" | "TextStreamPart" };
    },
  _operation?:
    | "generateText"
    | "streamText"
    | "generateObject"
    | "streamObject",
): Promise<{
  args: WithoutModel<T> & {
    instructions?: Instructions;
    model: AgentLanguageModel;
    messages: ModelMessage[];
    prompt?: never;
    tools?: Tools;
    runtimeContext?: RUNTIME_CONTEXT;
  } & AgentCallSettings;
  order: number;
  stepOrder: number;
  userId: string | undefined;
  promptMessageId: string | undefined;
  updateModel: (model: ModelOrMetadata | undefined) => void;
  save: <TOOLS extends ToolSet>(
    toSave:
      | {
          step: StepResult<TOOLS, RUNTIME_CONTEXT>;
          responseMessages?: ModelMessage[];
        }
      | { object: GenerateObjectResult<unknown> },
    createPendingMessage?: boolean,
    finishStreamId?: string,
  ) => Promise<void>;
  fail: (reason: unknown) => Promise<void>;
  endStep: <TOOLS extends ToolSet>(
    step: StepResult<TOOLS, RUNTIME_CONTEXT>,
    error?: string,
  ) => Promise<void>;
  beforeStep: (options: {
    stepNumber: number;
    responseMessages: ModelMessage[];
  }) => Promise<void>;
  end: (options?: { finishStreamId?: string }) => Promise<void>;
  getSavedMessages: () => MessageDoc[];
  /** The stream the first save started. */
  streamId: string | undefined;
}> {
  const {
    replayedSteps: _,
    fail,
    ...call
  } = await startTurnGeneration<T, Tools, CustomCtx, RUNTIME_CONTEXT>(
    ctx,
    component,
    args,
    { threadId, endsFromHooks, ...opts },
    _operation,
  );
  return { ...call, fail: (reason) => fail(reason) };
}
export async function startTurnGeneration<
  T,
  Tools extends ToolSet = ToolSet,
  CustomCtx extends object = object,
  RUNTIME_CONTEXT extends Context = Context,
>(
  ...[
    ctx,
    component,
    args,
    { threadId, endsFromHooks, ...opts },
    _operation,
  ]: Parameters<typeof startGeneration<T, Tools, CustomCtx, RUNTIME_CONTEXT>>
): Promise<
  Omit<
    Awaited<
      ReturnType<typeof startGeneration<T, Tools, CustomCtx, RUNTIME_CONTEXT>>
    >,
    "fail"
  > & {
    /** Fails the generation, its cause classifying a turn's failure. */
    fail: (reason: unknown, cause?: unknown) => Promise<void>;
    /** Steps an earlier attempt completed, which this one replays unsaved. */
    replayedSteps: number;
  }
> {
  const saveMessages = opts.storageOptions?.saveMessages ?? "promptAndOutput";
  // Unless something reads it before the first save, the userId comes back on
  // the pending message that save creates.
  const userIdNeededFirst =
    saveMessages === "none" ||
    !!opts.contextHandler ||
    (!!opts.usageHandler && !!(opts.embeddingModel ?? opts.textEmbeddingModel));
  let userId = opts.userId ?? undefined;
  if (userId === undefined && threadId && userIdNeededFirst) {
    userId = (await ctx.runQuery(component.threads.getThread, { threadId }))
      ?.userId;
  }
  const onSaveMessages =
    opts.onSaveMessages && (await createFunctionHandle(opts.onSaveMessages));

  let { savedCalls, decisions, ...context } = await fetchPromptContext(
    ctx,
    component,
    {
      ...opts,
      userId,
      threadId,
      messages: args.messages,
      prompt: args.prompt,
      promptMessageId: args.promptMessageId,
    },
  );
  const allowSystemInMessages = args.allowSystemInMessages ?? true;
  if (
    !allowSystemInMessages &&
    context.messages.some((message) => message.role === "system")
  ) {
    throw new Error(
      "System messages in assembled message history require allowSystemInMessages: true. Use instructions for top-level system guidance.",
    );
  }

  const model = args.model ?? opts.languageModel;
  assert(model, "model is required");
  let activeModel: ModelOrMetadata = model;

  // The call's providerOptions over the Agent's, for the model and its stream.
  const providerOptions =
    "providerOptions" in args
      ? (args as Pick<Config, "providerOptions">).providerOptions
      : opts.providerOptions;
  let generationId: string = crypto.randomUUID();
  const turnHandle = (args as { turn?: string }).turn;
  if (turnHandle !== undefined && (!threadId || saveMessages === "none")) {
    throw new Error("A turn's generation saves its reply in the turn's thread");
  }
  const { promptMessageId, pendingMessage, savedMessages, streamId, resume } =
    threadId && saveMessages !== "none"
      ? await saveInputMessages(ctx, component, {
          ...opts,
          onSaveMessagesHandle: onSaveMessages,
          userId,
          threadId,
          prompt: args.prompt,
          messages: args.messages,
          promptMessageId: args.promptMessageId,
          storageOptions: { saveMessages },
          generationId,
          turn: turnHandle,
          createStream: opts.createStream && {
            ...opts.createStream,
            agentName: opts.agentName,
            model: getModelName(model),
            provider: getProviderName(model),
            providerOptions,
          },
        }).catch(async (error: unknown) => {
          if (opts.createStream)
            await abortBeforeStart(args, generationId, error);
          throw error;
        })
      : {
          promptMessageId: args.promptMessageId,
          pendingMessage: undefined,
          savedMessages: [] as MessageDoc[],
          streamId: undefined,
          resume: undefined,
        };
  // The generation holding a turn's handle replays what an earlier attempt of
  // it did, and records what its mutation tools commit.
  const turnResume = resume?.generationId !== undefined ? resume : undefined;
  let plan: ReturnType<typeof replayPlan> | undefined;
  // A step an earlier attempt saved replays: it is not saved or reported again.
  let replayedSteps = 0;
  let skipped = new Set<string>();
  if (turnResume) {
    generationId = turnResume.generationId;
    plan = replayPlan(turnResume);
    replayedSteps = turnResume.done ? Infinity : plan.saved;
    skipped = reemitted(turnResume.replay);
  }
  if (skipped.size > 0) {
    ({ savedCalls, decisions, ...context } = await fetchPromptContext(
      ctx,
      component,
      {
        ...opts,
        userId,
        threadId,
        messages: args.messages,
        prompt: args.prompt,
        promptMessageId: args.promptMessageId,
      },
      skipped,
    ));
  }
  const turnId = turnResume?.stepKey.split(":")[0];
  let turnStepKey = turnResume?.stepKey;

  userId ??= pendingMessage?.userId;

  const order = pendingMessage?.order ?? context.order;
  const stepOrder = pendingMessage?.stepOrder ?? context.stepOrder;
  let pendingMessageId = pendingMessage?._id;

  let initialResponseMessages: ModelMessage[] = [];
  let held:
    | {
        step: StepResult<ToolSet, RUNTIME_CONTEXT>;
        responseMessages: ModelMessage[];
        error?: string;
      }
    | undefined;
  // The last step save, the caller's too. The end waits for it, to know which
  // message is pending.
  let saving: Promise<unknown> = Promise.resolve();
  // A failed save fails the generation, wherever it ends.
  let saveFailure: { error: unknown; cause?: unknown } | undefined;
  // A step save that threw may have committed and made a new pending message.
  let unsureStepSave = false;
  const saveHeld = (createPendingMessage: boolean, finishStreamId?: string) => {
    const toSave = held;
    held = undefined;
    if (!toSave) return Promise.resolve();
    const saved = persist(toSave, createPendingMessage, {
      finishStreamId,
      error: toSave.error,
    })
      .then((stoppedBy) => {
        if (stoppedBy) throw new Error(stoppedBy);
      })
      .catch((error: unknown) => {
        saveFailure ??= { error, cause: error };
        unsureStepSave ||= createPendingMessage;
        throw error;
      });
    saving = saved;
    return saved;
  };
  const pendingMessageNow = async (): Promise<{
    messageId?: string;
    failedBy?: string;
    lost?: boolean;
  }> => {
    if (!pendingMessageId) return {};
    const [replaced] = await ctx.runQuery(component.messages.getMessagesByIds, {
      messageIds: [pendingMessageId],
      threadId,
    });
    // Something else failed it, like a retry: the generation fails with its
    // error, as a save into it would.
    if (replaced?.status === "failed") {
      return { failedBy: replaced.error ?? "The pending message failed" };
    }
    if (replaced?.status !== "success" || !unsureStepSave) {
      return { messageId: pendingMessageId };
    }
    // The lost save made a pending message of this generation (#498).
    return { lost: true };
  };
  // The generation ends once, where the AI SDK ends it: what it finished is
  // saved, and if it failed, so does what is still pending.
  let ending: Promise<void> | undefined;
  const settle = (
    failed?: { error: unknown; cause?: unknown },
    finishStreamId?: string,
  ) =>
    (ending ??= (async () => {
      await saving.catch(() => {});
      if (!failed && !saveFailure) {
        try {
          return await saveHeld(false, finishStreamId);
        } catch {
          // Failed below.
        }
      }
      const ended = (failed ?? saveFailure)!;
      const error = errorToString(ended.error);
      let failedBy: string | undefined;
      try {
        // A step that ended keeps its messages, ahead of the failed one.
        if (held) await saveHeld(held.error === undefined);
      } finally {
        const now = await pendingMessageNow();
        failedBy = now.failedBy;
        const { messageId, lost } = now;
        const result = { status: "failed" as const, error };
        // A turn's handle is on its open row, whichever row that is.
        if (lost || (plan && messageId)) {
          await ctx.runMutation(component.messages.finalizeGeneration, {
            threadId: threadId!,
            order: order!,
            generationId,
            result,
            onSaveMessages,
            failure: plan && failureOf(ended.cause),
          });
        } else if (messageId) {
          await ctx.runMutation(component.messages.finalizeMessage, {
            messageId,
            result,
            onSaveMessages,
          });
        }
      }
      if (saveFailure) throw saveFailure.error;
      if (failedBy !== undefined) throw new Error(failedBy);
    })());
  // Unless the AI SDK's hooks end the generation, an abort ends it here.
  const abortSignal = args.abortSignal;
  if (abortSignal && !endsFromHooks) {
    abortSignal.addEventListener(
      "abort",
      () => {
        const reason = abortSignal.reason ?? "abortSignal";
        settle({ error: reason, cause: reason }).catch(() => {});
      },
      { once: true },
    );
  }
  const keyOf = (stepNumber: number) =>
    plan && stepNumber < plan.saved
      ? `${turnId}:${turnResume!.replay![stepNumber].step}`
      : turnStepKey;
  // An approval continuation's approved calls run before its first step, as
  // calls of the step that requested them: a turn's are recorded.
  const requestStepKey = context.approvalRequestMessageId
    ? resume?.requestStepKey
    : undefined;
  // A plain generation is one without a handle: nothing replays, and only a
  // step key (an approval continuation's) records its calls.
  const generation: GenerationState = {
    component,
    threadId: threadId!,
    generationId: turnResume?.generationId,
    content: [],
    known: plan?.known[0] ?? new Map(),
    stepKey: requestStepKey ?? keyOf(0),
  };
  const toolCtx = {
    ...(ctx as GenericActionCtx<GenericDataModel> & CustomCtx),
    userId,
    threadId,
    promptMessageId,
    agent: opts.agentForToolCtx,
    [GENERATION]: generation,
  } satisfies ToolCtx;
  const forText =
    _operation !== "generateObject" && _operation !== "streamObject";
  const claims =
    threadId && decisions?.size && forText
      ? approvalClaims(ctx, component, {
          threadId,
          generationId,
          decisions,
          savedCalls,
          onSaveMessages,
          pendingMessageId: () => pendingMessageId,
          stepKey: () => generation.stepKey,
        })
      : undefined;
  const wrapped = wrapTools(toolCtx, generation, args.tools);
  const tools = (claims ? claims.tools(wrapped) : wrapped) as Tools;
  type PrepareStepArgs = Parameters<
    PrepareStepFunction<Tools, RUNTIME_CONTEXT>
  >[0];
  const agentPrepareStep = opts.agentForToolCtx?.options.prepareStep;
  const ownPrepareStep = (
    args as { prepareStep?: PrepareStepFunction<Tools, RUNTIME_CONTEXT> }
  ).prepareStep;
  const chosenPrepareStep =
    ownPrepareStep ??
    (agentPrepareStep && forText
      ? (step: PrepareStepArgs) => agentPrepareStep(toolCtx, step)
      : undefined);
  // A caller running the AI SDK itself (agent.start) answers the approved
  // calls through prepareStep too, before its first model call.
  // A turn's generation's steps replay or record, whichever model they chose;
  // a plain one's run the model they chose.
  const modelFor = plan
    ? stepModels(plan, generation, replayedSteps === Infinity)
    : (_: number, chosen: LanguageModel) => chosen;
  const prepareStep = async (step: PrepareStepArgs) => {
    if (claims && step.stepNumber === 0) {
      await claims.answer(step.responseMessages);
    }
    // Every caller's steps pass here, an agent.start job's too, which never
    // calls beforeStep.
    generation.stepKey = keyOf(step.stepNumber);
    generation.known = plan?.known[step.stepNumber] ?? new Map();
    const chosen = await chosenPrepareStep?.(step as never);
    return {
      ...chosen,
      model: modelFor(step.stepNumber, chosen?.model ?? model),
    };
  };
  const argsWithoutSystem = omit(
    args as typeof args & { system?: Instructions },
    ["system"],
  );
  const {
    promptMessageId: _promptMessageId,
    messages: _messages,
    prompt: _prompt,
    instructions: _instructions,
    onStepFinish: _onStepFinish,
    turn: _turn,
    ...aiCallArgs
  } = argsWithoutSystem as typeof argsWithoutSystem & {
    onStepFinish?: unknown;
    turn?: string;
  };
  const include = rawRequestResponseInclude(
    aiCallArgs as {
      experimental_include?: RawRequestResponseInclude;
      include?: RawRequestResponseInclude;
    },
    Boolean(opts.rawRequestResponseHandler),
    _operation,
  );
  const aiArgs = {
    ...opts.callSettings,
    providerOptions,
    ...aiCallArgs,
    model: modelFor(0, model),
    messages: context.messages,
    instructions: args.instructions ?? args.system,
    allowSystemInMessages,
    // A step that streamed an error is not continued past.
    stopWhen: [
      ...[args.stopWhen ?? isStepCount(opts.maxSteps ?? 1)].flat(),
      () => held?.error !== undefined,
    ],
    tools,
    ...(include ? { include } : {}),
    prepareStep,
  } as unknown as WithoutModel<T> & {
    model: AgentLanguageModel;
    messages: ModelMessage[];
    prompt?: never;
    tools?: Tools;
    _internal?: { generateId?: IdGenerator };
  } & AgentCallSettings;
  // NOTE: We intentionally do NOT override _internal.generateId here.
  // The AI SDK uses generateId() for many internal IDs (approval IDs,
  // tool execution IDs, message IDs, etc.) and they must be unique.
  // The pending message is linked via the explicit `pendingMessageId`
  // parameter passed to addMessages in the save closure.
  type ToSave<TOOLS extends ToolSet> =
    | {
        step: StepResult<TOOLS, RUNTIME_CONTEXT>;
        responseMessages?: ModelMessage[];
      }
    | { object: GenerateObjectResult<unknown> };
  const persist = async <TOOLS extends ToolSet>(
    toSave: ToSave<TOOLS>,
    createPendingMessage: boolean | undefined,
    { finishStreamId, error }: { finishStreamId?: string; error?: string },
  ): Promise<string | undefined> => {
    if (threadId && saveMessages !== "none") {
      let serialized;
      if ("object" in toSave) {
        serialized = await serializeObjectResult(
          ctx,
          component,
          toSave.object,
          activeModel,
        );
      } else {
        const newResponseMessages =
          toSave.responseMessages ?? toSave.step.response.messages;
        // Even an empty completed step needs a durable assistant result so
        // the pending message can be finalized at the storage boundary.
        const responseMessagesToSave: ModelMessage[] =
          newResponseMessages.length > 0
            ? newResponseMessages
            : [{ role: "assistant", content: [] }];
        serialized = await serializeResponseMessages(
          ctx,
          component,
          toSave.step,
          activeModel,
          responseMessagesToSave,
          { tools, savedCalls },
        );
      }
      if (error !== undefined) {
        for (const message of serialized.messages) {
          message.status = "failed";
          message.error = error;
        }
      }
      const embeddings = await embedMessages(
        ctx,
        { threadId, ...opts, userId },
        serialized.messages.map((m) => m.message),
      );
      if (createPendingMessage) {
        serialized.messages.push({
          message: { role: "assistant", content: [] },
          status: "pending",
        });
        embeddings?.vectors.push(null);
      }
      const saved = await sendToolJson(
        serialized.messages,
        encodeToolJsonInMessages,
        (messages) =>
          ctx.runMutation(component.messages.addMessages, {
            userId,
            threadId,
            agentName: opts.agentName,
            promptMessageId,
            abandonIfPromptMissing: true,
            pendingMessageId,
            messages,
            embeddings,
            failPendingSteps: false,
            finishStreamId,
            onSaveMessages,
            generationId,
          }),
      );
      const lastMessage = saved.messages.at(-1);
      const next = (saved as { resume?: { stepKey?: string } }).resume;
      if (next?.stepKey) turnStepKey = next.stepKey;
      if (createPendingMessage && lastMessage?.status === "pending") {
        pendingMessageId = lastMessage._id;
        savedMessages.push(...saved.messages.slice(0, -1));
      } else {
        pendingMessageId = undefined;
        savedMessages.push(...saved.messages);
      }
      // A retry or an abort elsewhere failed what this save replaced.
      if (lastMessage?.status === "failed" && error === undefined) {
        return (
          lastMessage.error ??
          "Aborting - the pending message was marked as failed"
        );
      }
      // The prompt message was deleted, so the save was abandoned (#300).
      if (!lastMessage && createPendingMessage) {
        return "The prompt message was deleted";
      }
    }
    return undefined;
  };
  const report = async <TOOLS extends ToolSet>(toSave: ToSave<TOOLS>) => {
    const output = "object" in toSave ? toSave.object : toSave.step;
    if (opts.rawRequestResponseHandler) {
      await opts.rawRequestResponseHandler(ctx, {
        userId,
        threadId,
        agentName: opts.agentName,
        request: output.request,
        response: output.response,
        promptMessageId,
      });
    }
    if (opts.usageHandler && output.usage) {
      const usageModel = resolveUsageModel(toSave, activeModel);
      await opts.usageHandler(ctx, {
        userId,
        threadId,
        agentName: opts.agentName,
        model: getModelName(usageModel),
        provider: getProviderName(usageModel),
        usage: output.usage,
        providerMetadata: output.providerMetadata,
        promptMessageId,
      });
    }
  };
  return {
    args: aiArgs,
    order: order ?? 0,
    stepOrder: stepOrder ?? 0,
    userId,
    promptMessageId,
    streamId,
    getSavedMessages: () => savedMessages,
    updateModel: (model: ModelOrMetadata | undefined) => {
      if (model) {
        activeModel = model;
      }
    },
    fail: (reason, cause = reason) => settle({ error: reason, cause }),
    endStep: async (step, error) => {
      if (step.stepNumber < replayedSteps) return;
      // A step that ends after the generation did is only reported.
      if (!ending) {
        held = {
          step,
          responseMessages: [
            ...initialResponseMessages,
            ...step.response.messages,
          ],
          error,
        };
      }
      initialResponseMessages = [];
      await report({ step });
    },
    beforeStep: async ({ stepNumber, responseMessages }) => {
      if (stepNumber === 0) {
        initialResponseMessages = claims
          ? await claims.answer(responseMessages)
          : [...responseMessages];
        return;
      }
      if (ending) {
        await ending;
        throw new Error("The generation has ended");
      }
      // A failed save rejects prepareStep, which fails the call through the
      // AI SDK.
      await saveHeld(true);
    },
    // Where the AI SDK finished: throws if a save failed.
    end: ({ finishStreamId } = {}) => settle(undefined, finishStreamId),
    save: async <TOOLS extends ToolSet>(
      toSave: ToSave<TOOLS>,
      createPendingMessage?: boolean,
      /**
       * If provided, finish this stream atomically with the message save.
       * This prevents UI flickering from separate mutations (issue #181).
       */
      finishStreamId?: string,
    ) => {
      if (("step" in toSave ? toSave.step.stepNumber : 0) < replayedSteps) {
        return;
      }
      // A caller whose own prepareStep replaced args.prepareStep never called
      // claims.answer, so its first save puts the approved calls' results in
      // their decision rows. answerRan does nothing once answer has run.
      if (claims && "step" in toSave) await claims.answerRan();
      saving = persist(toSave, createPendingMessage, { finishStreamId });
      await saving;
      await report(toSave);
    },
    replayedSteps,
  };
}
