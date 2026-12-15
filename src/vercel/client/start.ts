import { omitUndefined } from "../../shared.js";
import { loadStoredToolOutputs } from "../mapping.js";
import {
  asSchema,
  isStepCount,
  NoObjectGeneratedError,
  type GenerateObjectResult,
  type IdGenerator,
  type Instructions,
  type LanguageModel,
  type ModelMessage,
  type PrepareStepFunction,
  type StepResult,
  type StopCondition,
  type ToolApprovalConfiguration,
  type ToolCallRepairFunction,
  type ToolSet,
} from "ai";
import type { LanguageModelV4Content } from "@ai-sdk/provider";
import type {
  Context,
  ToolNeedsApprovalFunction,
} from "@ai-sdk/provider-utils";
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
  stepWaits,
  type ModelOrMetadata,
} from "../../shared.js";
import {
  callReplay,
  recordedOutputs,
  replayedExecution,
  replayedToolApproval,
  standInTools,
  wrapTools,
  type ToolCtx,
} from "./createTool.js";
import type { Agent } from "../index.js";
import { assert, omit } from "convex-helpers";
import { saveInputMessages } from "./saveInputMessages.js";
import { approvalClaims } from "./approvalClaims.js";
import { errorToString } from "./utils.js";
import {
  GENERATION,
  acceptedContent,
  modelInputsOf,
  MUTATION,
  recordingRepairs,
  replayPlan,
  failureOf,
  stepModels,
  TURN,
  type GenerationState,
  type RecordedOutputs,
  type Resume,
  type SavedStep,
  type StepReplay,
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
function reemitted(replay: Resume["replay"]) {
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
   *
   * Each optional field allows `undefined`, as `AgentPrompt` and the AI SDK's
   * own args do, so the args of `generateText` and `streamText` fit.
   */
  args: T & {
    /**
     * If provided, this message will be used as the "prompt" for the LLM call,
     * instead of the prompt or messages.
     * This is useful if you want to first save a user message, then use it as
     * the prompt for the LLM call in another call.
     */
    promptMessageId?: string | undefined;
    /**
     * The model to use for the LLM calls. This will override the model specified
     * in the Agent constructor.
     */
    model?: AgentPrompt["model"];
    /**
     * The tools to use for the tool calls. This will override tools specified
     * in the Agent constructor or createThread / continueThread.
     */
    tools?: Tools | undefined;
    /**
     * The single prompt message to use for the LLM call. This will be the
     * last message in the context. If it's a string, it will be a user role.
     */
    prompt?: string | (ModelMessage | Message)[] | undefined;
    /**
     * If provided alongside prompt, the ordering will be:
     * 1. system prompt
     * 2. search context
     * 3. recent messages
     * 4. these messages
     * 5. prompt messages, including those already on the same `order` as
     *   the promptMessageId message, if provided.
     */
    messages?: (ModelMessage | Message)[] | undefined;
    instructions?: Instructions | undefined;
    /** @deprecated Use instructions. */
    system?: Instructions | undefined;
    allowSystemInMessages?: boolean | undefined;
    /**
     * The abort signal to be passed to the LLM call. If triggered, the pending
     * message is marked as failed where the AI SDK stops for it. If the
     * generation is asynchronously aborted, it will trigger this signal when
     * detected.
     */
    abortSignal?: AbortSignal | undefined;
    runtimeContext?: RUNTIME_CONTEXT | undefined;
    stopWhen?:
      | StopCondition<Tools, RUNTIME_CONTEXT>
      | Array<StopCondition<Tools, RUNTIME_CONTEXT>>
      | undefined;
    _internal?: { generateId?: IdGenerator | undefined } | undefined;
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
    replayed: _,
    savedApproval: __,
    fail,
    ...call
  } = await startTurnGeneration<T, Tools, CustomCtx, RUNTIME_CONTEXT>(
    ctx,
    component,
    // The caller runs the AI SDK itself, and may run it more than once, so its
    // generation always runs.
    { ...args, regenerate: true },
    omitUndefined({ threadId, endsFromHooks, ...opts }),
    _operation,
  );
  return { ...call, fail: (reason) => fail(reason) };
}

type ReplyArgs = {
  prompt?: unknown;
  messages?: unknown[] | undefined;
  replyKey?: string;
  output?: unknown;
  schema?: unknown;
  enum?: unknown;
};

/** Whether the call asks something new at its promptMessageId. */
const isFollowUp = ({ prompt, messages }: ReplyArgs) =>
  prompt !== undefined || !!messages?.length;

/** What the call asks for beyond text: its output's format, or its object. */
async function outputOf({ output, schema, enum: values }: ReplyArgs) {
  if (typeof output === "object" && output !== null) {
    const format = await (output as { responseFormat?: unknown })
      .responseFormat;
    return (format as { type?: string } | undefined)?.type === "text"
      ? undefined
      : format;
  }
  if (output === undefined && schema === undefined && values === undefined) {
    return undefined;
  }
  return {
    output,
    schema:
      schema === undefined
        ? undefined
        : await asSchema(schema as Parameters<typeof asSchema>[0]).jsonSchema,
    enum: values,
  };
}

/**
 * Names a call's reply among those to its promptMessageId: the same call made
 * again has the same key. Another agent, a new `prompt` like "Make it shorter",
 * or another output format is another reply. `agentOnly` is set for the key
 * an agent's keyless rows from before replies had keys may be.
 */
async function replyKeyOf(
  args: ReplyArgs,
  agentName: string,
  operation: string | undefined,
) {
  const kind = !operation
    ? "start"
    : operation.endsWith("Object")
      ? "object"
      : "text";
  // JSON keeps an agent's name apart from what follows it.
  const key = `${kind}:agent:${JSON.stringify(agentName)}`;
  if (args.replyKey !== undefined) {
    return {
      key: `${key}:key:${JSON.stringify(args.replyKey)}`,
      agentOnly: false,
    };
  }
  const output = await outputOf(args);
  if (!isFollowUp(args) && output === undefined) {
    return { key, agentOnly: true };
  }
  const asked = [args.prompt, args.messages];
  if (output !== undefined) asked.push(output);
  // JSON.stringify writes every ArrayBuffer, such as an image's, as {}.
  const input = JSON.stringify(asked, (_, value) =>
    value instanceof ArrayBuffer ? new Uint8Array(value) : value,
  );
  const digest = await crypto.subtle.digest(
    "SHA-256",
    new TextEncoder().encode(input),
  );
  const hash = Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
  return { key: `${key}:${hash}`, agentOnly: false };
}

/**
 * The model text an object call's saved result came from. The result is saved
 * as its object, but the AI SDK reads an array or an enum from the envelope it
 * asked the model for, as its output strategies do.
 */
function objectModelText(saved: string, { output }: { output?: unknown }) {
  if (output === "array")
    return JSON.stringify({ elements: JSON.parse(saved) });
  if (output === "enum") return JSON.stringify({ result: JSON.parse(saved) });
  return saved;
}

export type SavedApproval = {
  approvalId: string;
  signature?: string;
};

/** The approval requests the replayed rows saved, by their toolCallId. */
function savedApprovals(replay: Resume["replay"]) {
  type Part = SavedApproval & { type: string; toolCallId: string };
  return new Map(
    replay
      .flatMap((r) => r.messages)
      .flatMap((doc) => partsOf(doc) as Part[])
      .filter((part) => part.type === "tool-approval-request")
      .map(({ toolCallId, approvalId, signature }): [string, SavedApproval] => [
        toolCallId,
        signature === undefined ? { approvalId } : { approvalId, signature },
      ]),
  );
}

/**
 * The tools, where a call that asked for approval asks again even if the
 * tool's needsApproval would now say no. Every other call asks as the tool
 * says.
 */
function toolsAskingAsBefore(
  tools: ToolSet,
  asked: (toolCallId: string) => boolean,
): ToolSet {
  return Object.fromEntries(
    Object.entries(tools).map(([name, tool]) => [
      name,
      { ...tool, needsApproval: needsApprovalAsBefore(tool, asked) },
    ]),
  );
}

function needsApprovalAsBefore(
  tool: ToolSet[string],
  asked: (toolCallId: string) => boolean,
): ToolNeedsApprovalFunction<unknown, unknown> {
  const own = tool.needsApproval;
  return async function (this: ToolSet[string], input, options) {
    if (asked(options.toolCallId)) return true;
    if (typeof own === "function") return await own.call(this, input, options);
    return own === true;
  };
}

type ToolApproval<RUNTIME_CONTEXT> = ToolApprovalConfiguration<
  ToolSet,
  RUNTIME_CONTEXT
>;

/**
 * The caller's toolApproval, where a call that asked for approval asks again
 * whatever the caller's policy would now say. Every other call gets the
 * caller's policy. A tool the policy doesn't name, or names as undefined,
 * asks as its needsApproval says, which toolsAskingAsBefore already makes ask
 * again for a call that asked.
 */
function toolApprovalAsBefore<RUNTIME_CONTEXT>(
  toolApproval: ToolApproval<RUNTIME_CONTEXT> | undefined,
  asked: (toolCallId: string) => boolean,
): ToolApproval<RUNTIME_CONTEXT> | undefined {
  if (toolApproval === undefined) return undefined;
  if (typeof toolApproval === "function") {
    return async (options) =>
      asked(options.toolCall.toolCallId)
        ? "user-approval"
        : await toolApproval(options);
  }
  return Object.fromEntries(
    Object.entries(toolApproval).map(([name, status]) => [
      name,
      status === undefined
        ? undefined
        : async (
            input: unknown,
            options: Parameters<
              Extract<typeof status, (...args: never[]) => unknown>
            >[1],
          ) => {
            if (asked(options.toolCallId)) return "user-approval" as const;
            if (typeof status === "function") {
              return await status(input, options);
            }
            return status;
          },
    ]),
  );
}

/**
 * A replayed generateText step made the step its earlier attempt saved, for
 * stopWhen, prepareStep and onStepEnd: its approval requests take their saved
 * ids, and a call whose saved output is an error is a tool-error again. That
 * call's execute returned the saved error, so the model, which reads the
 * step's response messages, gets the error as it was saved.
 */
function restoreSavedStep(
  step: { content: unknown[]; response: { messages: ModelMessage[] } },
  saved: SavedStep,
  savedApproval: (toolCallId: string) => SavedApproval | undefined,
) {
  type Part = {
    type: string;
    toolCallId?: string;
    toolCall?: { toolCallId: string };
  };
  const messageParts = step.response.messages.flatMap(
    ({ content }): unknown[] => (typeof content === "string" ? [] : content),
  );
  for (const part of [...step.content, ...messageParts] as Part[]) {
    if (part.type !== "tool-approval-request") continue;
    Object.assign(
      part,
      savedApproval(part.toolCallId ?? part.toolCall!.toolCallId),
    );
  }
  for (const [i, part] of step.content.entries()) {
    const {
      type,
      toolCallId,
      output: _,
      ...rest
    } = part as Part & {
      output: unknown;
    };
    if (type !== "tool-result") continue;
    const output = saved.outputs.get(toolCallId!);
    if (output?.type === "error-text" || output?.type === "error-json") {
      step.content[i] = {
        ...rest,
        type: "tool-error",
        toolCallId,
        error: output.value,
      };
    }
  }
}

type Failure = { error: unknown; cause?: unknown };

/**
 * A generation runs, holding the step that ended until the next step or its
 * end saves it, and ends once. Only `next` moves it. Outside `running`, a
 * step or a save is refused.
 */
type Lifecycle<Held> =
  | {
      kind: "running";
      held?: Held;
      /**
       * The saves in flight, the caller's too: the end waits for them, and
       * fails with the first that failed the generation.
       */
      saving: Promise<Failure | undefined>;
    }
  /** A step save failed: the generation fails where the AI SDK ends it. */
  | { kind: "failing"; failure: Failure; saving: Promise<Failure | undefined> }
  | { kind: "ending"; done: Promise<void> }
  /** The end saved the reply. `lastSaved` holds the rows of its last save. */
  | { kind: "answered"; done: Promise<void>; lastSaved: MessageDoc[] }
  | { kind: "failed"; done: Promise<void>; error: unknown };

type LifecycleEvent<Held> =
  | { type: "stepEnded"; held: Held }
  /** A save started: its outcome, a failure if it failed the generation. */
  | { type: "savingHeld"; saving: Promise<Failure | undefined> }
  | { type: "saving"; saving: Promise<Failure | undefined> }
  | { type: "saveFailed"; failure: Failure }
  | { type: "ending"; done: Promise<void> }
  | { type: "answered"; lastSaved: MessageDoc[] }
  | { type: "failed"; error: unknown };

function next<Held>(
  gen: Lifecycle<Held>,
  event: LifecycleEvent<Held>,
): Lifecycle<Held> {
  switch (event.type) {
    case "stepEnded":
      // A step that ends after the generation did is only reported.
      return gen.kind === "running" ? { ...gen, held: event.held } : gen;
    case "savingHeld":
    case "saving": {
      if (gen.kind !== "running") return gen;
      const saving = Promise.all([gen.saving, event.saving]).then(
        ([before, now]) => before ?? now,
      );
      return event.type === "savingHeld"
        ? { kind: "running", saving }
        : { ...gen, saving };
    }
    case "saveFailed":
      // The first failure is the one the end throws.
      return gen.kind === "running"
        ? { kind: "failing", failure: event.failure, saving: gen.saving }
        : gen;
    case "ending":
      return gen.kind === "running" || gen.kind === "failing"
        ? { kind: "ending", done: event.done }
        : gen;
    case "answered":
      return gen.kind === "ending"
        ? { kind: "answered", done: gen.done, lastSaved: event.lastSaved }
        : gen;
    case "failed":
      return gen.kind === "ending"
        ? { kind: "failed", done: gen.done, error: event.error }
        : gen;
  }
}

/**
 * The row the generation's saves left pending. A save that would replace it
 * and threw may have committed, leaving a pending row the generation can't
 * name: `unsure`.
 */
type Pending =
  | { kind: "none" }
  | { kind: "open"; messageId: string }
  | { kind: "unsure"; messageId: string };

/** What a generation's save opened before its model call. */
type Opened =
  | {
      kind: "generation";
      generationId: string;
      order: number;
      generation: number;
    }
  | { kind: "reply"; messageId: string }
  | { kind: "nothing" };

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
    /** Whether a step, by its stepNumber, replays one an earlier attempt saved. */
    replayed: (stepNumber: number) => boolean;
    /**
     * The saved approval request of a replayed step's call. The AI SDK gives
     * the replayed request a new id, which approveToolCall can't find.
     */
    savedApproval: (
      stepNumber: number,
      toolCallId: string,
    ) => SavedApproval | undefined;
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

  const allowSystemInMessages = args.allowSystemInMessages ?? true;
  const contextFor = async (
    promptMessageId: string | undefined,
    skipped?: Set<string>,
  ) => {
    const fetched = await fetchPromptContext(
      ctx,
      component,
      {
        ...opts,
        userId,
        threadId,
        messages: args.messages,
        prompt: args.prompt,
        promptMessageId,
      },
      skipped,
    );
    if (
      !allowSystemInMessages &&
      fetched.messages.some((message) => message.role === "system")
    ) {
      throw new Error(
        "System messages in assembled message history require allowSystemInMessages: true. Use instructions for top-level system guidance.",
      );
    }
    return fetched;
  };
  const turnHandle = (args as { [TURN]?: string })[TURN];
  // A turn's generation reads its context after its begin, which names the
  // turn's prompt and the steps that replay. A generation at a prompt reads it
  // after its save, which replaces the prompt's finished answer.
  const unprompted =
    turnHandle === undefined && !args.promptMessageId
      ? await contextFor(undefined)
      : undefined;

  const model = args.model ?? opts.languageModel;
  assert(model, "model is required");
  let activeModel: ModelOrMetadata = model;

  // The call's providerOptions over the Agent's, for the model and its stream.
  const providerOptions =
    "providerOptions" in args
      ? (args as Pick<Config, "providerOptions">).providerOptions
      : opts.providerOptions;
  let generationId: string = crypto.randomUUID();
  if (turnHandle !== undefined && (!threadId || saveMessages === "none")) {
    throw new Error("A turn's generation saves its reply in the turn's thread");
  }
  const { regenerate } = args as { regenerate?: boolean };
  const reply =
    args.promptMessageId && turnHandle === undefined
      ? await replyKeyOf(args, opts.agentName, _operation)
      : undefined;
  const replyKey = reply?.key;
  const { promptMessageId, pendingMessage, savedMessages, streamId, resume } =
    threadId && saveMessages !== "none"
      ? await saveInputMessages(
          ctx,
          component,
          omitUndefined({
            ...opts,
            onSaveMessagesHandle: onSaveMessages,
            userId,
            threadId,
            prompt: args.prompt,
            messages: args.messages,
            promptMessageId: args.promptMessageId,
            storageOptions: { saveMessages },
            generationId,
            replyKey,
            reuseReply: regenerate ? undefined : replyKey,
            replaceReply:
              regenerate && reply
                ? omitUndefined({
                    key: reply.key,
                    // A reply without a key can't be told from a follow-up's.
                    legacyAgentName: reply.agentOnly
                      ? opts.agentName
                      : undefined,
                  })
                : undefined,
            turn: turnHandle,
            createStream:
              opts.createStream &&
              omitUndefined({
                ...opts.createStream,
                // This client saves each tool result as a row of its own.
                toolResultRows: "perResult" as const,
                agentName: opts.agentName,
                model: getModelName(model),
                provider: getProviderName(model),
                providerOptions,
              }),
          }),
        ).catch(async (error: unknown) => {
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
  // What the save opened, which a failed read before the model call fails: a
  // generation its begin opened reports it as it does a model's, and a plain
  // reply its save made fails with it.
  const opened: Opened =
    resume !== undefined && resume.done !== true
      ? {
          kind: "generation",
          generationId: resume.generationId,
          order: resume.order,
          generation: resume.generation,
        }
      : turnHandle === undefined && pendingMessage !== undefined
        ? { kind: "reply", messageId: pendingMessage._id }
        : { kind: "nothing" };
  const failOpened = async (error: unknown): Promise<never> => {
    const result = { status: "failed" as const, error: errorToString(error) };
    switch (opened.kind) {
      case "generation":
        await ctx.runMutation(
          component.messages.finalizeGeneration,
          omitUndefined({
            threadId: threadId!,
            order: opened.order,
            generationId: opened.generationId,
            generation: opened.generation,
            result,
            onSaveMessages,
            failure: failureOf(error),
          }),
        );
        break;
      case "reply":
        await ctx.runMutation(
          component.messages.finalizeMessage,
          omitUndefined({
            messageId: opened.messageId,
            result,
            onSaveMessages,
          }),
        );
        break;
      case "nothing":
        break;
    }
    throw error;
  };
  if (resume) {
    // A replayed call gives the value in its row. A file that can't be read
    // fails the generation here, where it would otherwise stay open with no
    // attempt running.
    resume.replay = await Promise.all(
      resume.replay.map(async ({ step, messages }) => ({
        step,
        messages: await loadStoredToolOutputs(ctx, component, messages),
      })),
    ).catch(failOpened);
  }
  // The generation holding a turn's handle replays what an earlier attempt of
  // it did, and records what its mutation tools commit.
  let plan: ReturnType<typeof replayPlan> | undefined;
  if (resume) {
    generationId = resume.generationId;
    plan = replayPlan(resume);
    if (_operation?.endsWith("Object")) {
      plan.steps = plan.steps.map((step) => ({
        ...step,
        content: step.content.map((part) =>
          part.type === "text"
            ? { ...part, text: objectModelText(part.text, args as ReplyArgs) }
            : part,
        ),
      }));
    }
  }
  const turn =
    resume && turnHandle !== undefined
      ? { handle: resume.generationId, generation: resume.generation }
      : undefined;
  const openStep = resume?.steps?.[0]?.step;
  const read = async (): Promise<{
    prompt: Awaited<ReturnType<typeof contextFor>>;
    recorded: RecordedOutputs;
  }> => ({
    // A plain generation's finished reply stays in the context: with a
    // decided approval last instead, the AI SDK would run the approved call
    // again.
    prompt:
      resume !== undefined && resume.done !== true
        ? await contextFor(resume.promptMessageId, reemitted(resume.replay))
        : (unprompted ?? (await contextFor(args.promptMessageId))),
    recorded:
      plan !== undefined
        ? await recordedOutputs(
            ctx,
            omitUndefined({ component, threadId: threadId!, turn }),
            plan,
            openStep,
          )
        : new Map(),
  });
  const { prompt, recorded } = await read().catch(failOpened);
  const { savedCalls, decisions, ...context } = prompt;
  // The turn's step of each step of the generation's one AI SDK call, by its
  // stepNumber: the saved steps begin listed, replaying, then its open step,
  // then each the component opens with the save before it, in order.
  const [first] = resume?.steps ?? [];
  const queue = [
    ...(resume?.replay ?? []).map(({ step }) => ({ step, replayed: true })),
    ...(first ? [{ step: first.step, replayed: false }] : []),
  ];
  const steps: { step: number; replayed: boolean }[] = [];
  const approvals = savedApprovals(resume?.replay ?? []);
  const savedApproval = (stepNumber: number, toolCallId: string) =>
    steps[stepNumber]?.replayed ? approvals.get(toolCallId) : undefined;
  // The turn's step a save is for: only streamText answers a turn.
  const entryOf = (
    toSave: { step: { stepNumber: number } } | { object: unknown },
  ) => ("step" in toSave ? steps[toSave.step.stepNumber] : undefined);

  userId ??= pendingMessage?.userId;

  const order = pendingMessage?.order ?? resume?.order ?? context.order;
  const stepOrder = pendingMessage?.stepOrder ?? context.stepOrder;
  let pending: Pending = pendingMessage
    ? { kind: "open", messageId: pendingMessage._id }
    : { kind: "none" };
  let lastSaved: MessageDoc[] = [];

  let initialResponseMessages: ModelMessage[] = [];
  type Held = {
    step: StepResult<ToolSet, RUNTIME_CONTEXT>;
    responseMessages: ModelMessage[];
    error?: string;
    content: LanguageModelV4Content[];
  };
  let gen: Lifecycle<Held> = {
    kind: "running",
    saving: Promise.resolve(undefined),
  };
  const move = (event: LifecycleEvent<Held>) => {
    gen = next(gen, event);
  };
  // A step or save the generation no longer takes throws why it ended.
  const refuse = async (
    ended: Exclude<Lifecycle<Held>, { kind: "running" }>,
  ): Promise<never> => {
    if (ended.kind === "failing") throw ended.failure.error;
    await ended.done;
    if (gen.kind === "failed") throw gen.error;
    throw new Error("The generation has ended");
  };
  const saveHeld = async (
    held: Held | undefined,
    createPendingMessage: boolean,
    finishStreamId?: string,
  ) => {
    if (held === undefined) return;
    const stoppedBy = await persist(
      held,
      createPendingMessage,
      omitUndefined({
        finishStreamId,
        error: held.error,
        content: held.content,
      }),
    );
    if (stoppedBy !== undefined) throw new Error(stoppedBy);
  };
  const pendingMessageNow = async (): Promise<{
    messageId?: string;
    failedBy?: string;
    lost?: boolean;
  }> => {
    const now = pending;
    if (now.kind === "none") return {};
    const [replaced] = await ctx.runQuery(
      component.messages.getMessagesByIds,
      omitUndefined({
        messageIds: [now.messageId],
        threadId,
      }),
    );
    // Something else failed it, like a retry: the generation fails with its
    // error, as a save into it would.
    if (replaced?.status === "failed") {
      return { failedBy: replaced.error ?? "The pending message failed" };
    }
    // The lost save made a pending message of this generation (#498).
    if (now.kind === "unsure" && replaced?.status === "success") {
      return { lost: true };
    }
    return { messageId: now.messageId };
  };
  // The generation ends once, where the AI SDK ends it: what it finished is
  // saved, and if it failed, so does what is still pending.
  const settle = (failed?: Failure, finishStreamId?: string): Promise<void> => {
    if (gen.kind !== "running" && gen.kind !== "failing") return gen.done;
    const from = gen;
    const done = (async () => {
      // A save that failed the generation is what its end throws.
      const saved = await from.saving;
      let own = from.kind === "failing" ? from.failure : saved;
      // The held step is saved once: by the answer, or else by the failure.
      let unsaved = from.kind === "running" ? from.held : undefined;
      let ended: Failure;
      if (own !== undefined) {
        ended = failed ?? own;
      } else if (failed !== undefined) {
        ended = failed;
      } else {
        const held = unsaved;
        unsaved = undefined;
        try {
          await saveHeld(held, false, finishStreamId);
          move({ type: "answered", lastSaved });
          return;
        } catch (error) {
          own = ended = { error, cause: error };
        }
      }
      const error = errorToString(ended.error);
      let failedBy: string | undefined;
      try {
        // A step that ended keeps its messages, ahead of the failed one.
        await saveHeld(unsaved, unsaved?.error === undefined);
      } finally {
        move({ type: "failed", error: ended.error });
        const now = await pendingMessageNow();
        failedBy = now.failedBy;
        const { messageId, lost } = now;
        const result = { status: "failed" as const, error };
        // A turn's generation reports its failure, with or without an open
        // row: its handle is on that row, whichever row that is.
        if (lost || turn) {
          await ctx.runMutation(
            component.messages.finalizeGeneration,
            omitUndefined({
              threadId: threadId!,
              order: order!,
              generationId,
              generation: turn?.generation,
              result,
              onSaveMessages,
              failure:
                plan &&
                failureOf(
                  ended.cause,
                  omitUndefined({ executed: generation.executed }),
                ),
            }),
          );
        } else if (messageId) {
          await ctx.runMutation(
            component.messages.finalizeMessage,
            omitUndefined({
              messageId,
              result,
              onSaveMessages,
            }),
          );
        }
      }
      if (own !== undefined) throw own.error;
      if (failedBy !== undefined) throw new Error(failedBy);
    })();
    move({ type: "ending", done });
    return done;
  };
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
  // A refusal every retry would meet again ends the generation, and with it
  // the turn.
  const ends = async (error: unknown): Promise<never> => {
    await settle({ error, cause: error }).catch(() => {});
    throw error;
  };
  // A plain generation is one without a handle: nothing replays. An approval
  // continuation's approved calls run before its first step, recorded under
  // their claims when the step that requested them was a turn's.
  const generation: GenerationState = omitUndefined({
    component,
    threadId: threadId!,
    turn,
    content: [],
    repairs: new Map(),
    ran: new Set(),
    replay: { kind: "approved" },
  });
  // The SDK's verdict on each repair: a call it refused is invalid.
  const contentOf = (step: StepResult<ToolSet, RUNTIME_CONTEXT>) =>
    acceptedContent(generation, (toolCallId) =>
      step.content.some(
        (part) =>
          part.type === "tool-call" &&
          part.toolCallId === toolCallId &&
          !part.invalid,
      ),
    );
  // `omitUndefined` copies with `Object.entries`, which skips the `GENERATION`
  // symbol key, so only these four fields go through it. They replace the
  // custom ctx's fields of the same name even when undefined, as they did
  // when the literal set them to `undefined`.
  type ToolCtxIds = Pick<
    ToolCtx,
    "userId" | "threadId" | "promptMessageId" | "agent"
  >;
  const {
    userId: _ctxUserId,
    threadId: _ctxThreadId,
    promptMessageId: _ctxPromptMessageId,
    agent: _ctxAgent,
    ...actionCtx
  } = ctx as GenericActionCtx<GenericDataModel> & CustomCtx & ToolCtxIds;
  const toolCtx = {
    ...actionCtx,
    ...omitUndefined<ToolCtxIds>({
      userId,
      threadId,
      promptMessageId,
      agent: opts.agentForToolCtx,
    }),
    [GENERATION]: generation,
  } satisfies ToolCtx;
  const forText =
    _operation !== "generateObject" && _operation !== "streamObject";
  const claims =
    threadId && decisions?.size && forText
      ? approvalClaims(ctx, component, {
          threadId,
          generationId,
          initialMessages: context.messages,
          turn,
          decisions,
          savedCalls,
          onSaveMessages,
        })
      : undefined;
  const wrapped = wrapTools(toolCtx, generation, args.tools);
  // A replayed call waits for the decision it asked for, even if toolApproval
  // or needsApproval would now let execute run. Its approval is decided in the
  // step prepareStep opened last; a later step may reuse its id.
  const askedBefore = (toolCallId: string) =>
    savedApproval(steps.length - 1, toolCallId) !== undefined;
  const toolApproval = toolApprovalAsBefore(
    (args as { toolApproval?: ToolApproval<RUNTIME_CONTEXT> }).toolApproval,
    askedBefore,
  );
  const claimed = (toolSet: ToolSet) =>
    (claims ? claims.tools(toolSet) : toolSet) ?? {};
  const current = claimed(toolsAskingAsBefore(wrapped, askedBefore));
  const approvedCalls = context.messages.flatMap((message) =>
    message.role === "assistant" && typeof message.content !== "string"
      ? message.content.flatMap((part) =>
          part.type === "tool-call" && decisions?.has(part.toolCallId) === true
            ? [{ toolCallId: part.toolCallId, toolName: part.toolName }]
            : [],
        )
      : [],
  );
  const standIns = plan
    ? standInTools(toolCtx, generation, plan, current, recorded, approvedCalls)
    : { tools: {}, byStep: [] };
  const standInSet = claimed(standIns.tools);
  const tools = { ...current, ...standInSet } as Tools;
  // Called once its turn's step is known: a replayed step's calls give the
  // model what they gave it, and the open step's committed calls what their
  // mutations recorded.
  const stepReplay = (at: number): StepReplay => {
    if (plan !== undefined && steps[at]?.replayed === true) {
      return { kind: "saved", step: plan.saved[at] };
    }
    if (openStep !== undefined && generation.step === openStep) {
      return { kind: "open", recorded };
    }
    return { kind: "live" };
  };
  if (turn) {
    const runsExecute = (tool: ToolSet[string] | undefined) =>
      !!tool?.execute && !(MUTATION in tool);
    // repairToolCall may send a call to another tool.
    const repairs =
      "repairToolCall" in args || "experimental_repairToolCall" in args;
    let heldStep: number | undefined;
    generation.beforeCalls = async (calls) => {
      const { step } = generation;
      const reruns = calls
        .filter(
          (call) =>
            replayedExecution(callReplay(generation.replay, call.toolCallId))
              .kind === "run",
        )
        .some((call) =>
          repairs
            ? Object.values(wrapped).some(runsExecute)
            : runsExecute(wrapped[call.toolName]),
        );
      if (!reruns || step === undefined || heldStep === step) return;
      heldStep = step;
      await ctx.runMutation(component.generations.holdCrash, {
        threadId: generation.threadId,
        turn: turn.handle,
        step,
      });
    };
  }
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
    ? stepModels(plan, generation)
    : (_: number, chosen: LanguageModel) => chosen;
  const prepareStep = async (step: PrepareStepArgs) => {
    const at = step.stepNumber;
    generation.executed = false;
    // A refused AI SDK call's approved call results are its refusal: it saves
    // none, and fails here before it can take the generation's one call.
    if (claims && at === 0) {
      await claims.answer(step);
    }
    if (gen.kind !== "running") await refuse(gen);
    if (resume) {
      steps[at] ??=
        queue.shift() ??
        (await ends(new Error("The turn ended or was retried")));
      generation.step = steps[at].step;
    }
    generation.replay = stepReplay(at);
    // The AI SDK has no per-step tools: it reads this step's after
    // prepareStep, from the call's own tool set.
    for (const name of Object.keys(standInSet)) {
      if (standIns.byStep[at]?.has(name)) {
        (tools as ToolSet)[name] = standInSet[name];
      } else if (Object.hasOwn(current, name)) {
        (tools as ToolSet)[name] = current[name];
      } else {
        delete (tools as ToolSet)[name];
      }
    }
    const chosen = await chosenPrepareStep?.(step as never);
    // A plain step the app's prepareStep chose no model for keeps the AI SDK
    // call's, which may wrap args.model.
    const stepModel = chosen?.model ?? (plan ? model : undefined);
    return {
      ...chosen,
      // A replayed step's calls were made: their tools stay callable,
      // whatever tools the app's step settings name.
      ...(plan?.steps[at] && {
        activeTools: Object.keys(tools),
        toolChoice: "auto" as const,
      }),
      ...(stepModel !== undefined && { model: modelFor(at, stepModel) }),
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
    [TURN]: _turn,
    regenerate: _regenerate,
    replyKey: _replyKey,
    toolApproval: _toolApproval,
    ...aiCallArgs
  } = argsWithoutSystem as typeof argsWithoutSystem & {
    onStepFinish?: unknown;
    [TURN]?: string;
    regenerate?: boolean;
    replyKey?: string;
    toolApproval?: ToolApproval<RUNTIME_CONTEXT>;
  };
  const include = rawRequestResponseInclude(
    aiCallArgs as {
      experimental_include?: RawRequestResponseInclude;
      include?: RawRequestResponseInclude;
    },
    Boolean(opts.rawRequestResponseHandler),
    _operation,
  );
  const { repairToolCall, experimental_repairToolCall } = aiCallArgs as {
    repairToolCall?: ToolCallRepairFunction<Tools>;
    experimental_repairToolCall?: ToolCallRepairFunction<Tools>;
  };
  const repair = repairToolCall ?? experimental_repairToolCall;
  const aiArgs = {
    ...opts.callSettings,
    providerOptions,
    ...aiCallArgs,
    model: modelFor(0, model),
    messages: context.messages,
    instructions: args.instructions ?? args.system,
    allowSystemInMessages,
    // A step that streamed an error is not continued past, nor a turn's
    // replay with no step open after it: its last save answered the turn.
    stopWhen: [
      ...[args.stopWhen ?? isStepCount(opts.maxSteps ?? 1)].flat(),
      () => gen.kind === "running" && gen.held?.error !== undefined,
      () => !!steps.at(-1)?.replayed && queue.length === 0,
    ],
    tools,
    toolApproval: replayedToolApproval(
      generation,
      toolApproval as Parameters<typeof replayedToolApproval>[1],
    ),
    ...(include ? { include } : {}),
    ...(repair ? { repairToolCall: recordingRepairs(repair, generation) } : {}),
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
  const persistAs = async <TOOLS extends ToolSet>(
    number: number,
    toSave: ToSave<TOOLS>,
    createPendingMessage: boolean | undefined,
    {
      finishStreamId,
      error,
      content = [],
    }: {
      finishStreamId?: string;
      error?: string;
      content?: LanguageModelV4Content[];
    },
  ): Promise<string | undefined> => {
    if (threadId && saveMessages !== "none") {
      const step = turn && entryOf(toSave)?.step;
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
          omitUndefined({
            tools,
            savedCalls,
            modelInputs: modelInputsOf(content),
          }),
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
        (messages) => {
          const save = {
            userId,
            threadId,
            agentName: opts.agentName,
            promptMessageId,
            abandonIfPromptMissing: true,
            pendingMessageId:
              pending.kind === "none" ? undefined : pending.messageId,
            messages,
            embeddings,
            failPendingSteps: false,
            finishStreamId,
            onSaveMessages,
            generationId,
            replyKey,
          };
          // A turn's generation saves its open step under its handle and
          // number; a plain generation saves messages.
          return turn
            ? ctx.runMutation(
                component.generations.saveStep,
                omitUndefined({
                  ...save,
                  turn: turn.handle,
                  generation: turn.generation,
                  step,
                }),
              )
            : ctx.runMutation(
                component.messages.addMessages,
                omitUndefined({
                  ...save,
                  idempotencyKey: `${generationId}:${number}`,
                }),
              );
        },
      );
      const opened = (saved.resume as { step?: number } | undefined)?.step;
      if (opened !== undefined) queue.push({ step: opened, replayed: false });
      const lastMessage = saved.messages.at(-1);
      lastSaved = saved.messages.filter((m) => m.status === "success");
      if (createPendingMessage && lastMessage?.status === "pending") {
        pending = { kind: "open", messageId: lastMessage._id };
        savedMessages.push(...saved.messages.slice(0, -1));
      } else {
        pending = { kind: "none" };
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
  // A generation's saves run one at a time, in the order they are made, so
  // each names the pending message the one before it left. A plain save the
  // caller makes again after its reply was lost gets what it committed, named
  // by the number its step or object got when first saved. A turn's step save
  // is never made again: the component refuses a step that is no longer open,
  // so one that throws, even after it committed, fails the generation, and a
  // retry of the turn replays what it committed.
  let saves: Promise<unknown> = Promise.resolve();
  const numbers = new WeakMap<object, number>();
  let numbered = 0;
  const persist = <TOOLS extends ToolSet>(
    toSave: ToSave<TOOLS>,
    createPendingMessage: boolean | undefined,
    options: Parameters<typeof persistAs>[3],
  ): Promise<string | undefined> => {
    const what = "step" in toSave ? toSave.step : toSave.object;
    if (!numbers.has(what)) numbers.set(what, numbered++);
    const number = numbers.get(what)!;
    const saved = saves
      .then(() => persistAs(number, toSave, createPendingMessage, options))
      .catch((error: unknown) => {
        if (createPendingMessage && pending.kind !== "none") {
          pending = { kind: "unsure", messageId: pending.messageId };
        }
        throw error;
      });
    saves = saved.catch(() => {});
    return saved;
  };
  const report = async <TOOLS extends ToolSet>(toSave: ToSave<TOOLS>) => {
    const output = "object" in toSave ? toSave.object : toSave.step;
    if (opts.rawRequestResponseHandler) {
      await opts.rawRequestResponseHandler(
        ctx,
        omitUndefined({
          userId,
          threadId,
          agentName: opts.agentName,
          request: output.request,
          response: output.response,
          promptMessageId,
        }),
      );
    }
    if (opts.usageHandler && output.usage) {
      const usageModel = resolveUsageModel(toSave, activeModel);
      await opts.usageHandler(
        ctx,
        omitUndefined({
          userId,
          threadId,
          agentName: opts.agentName,
          model: getModelName(usageModel),
          provider: getProviderName(usageModel),
          usage: output.usage,
          providerMetadata: output.providerMetadata,
          promptMessageId,
        }),
      );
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
    fail: async (reason, cause = reason) => {
      // The AI SDK checks a call's output after its end saved the reply. The
      // reply it rejects fails, so a call made again asks the model again.
      // A step that ended on tool calls has no output yet: streamText's output
      // rejects, but the calls stay for an approval or a client's output.
      if (gen.kind === "answered" && NoObjectGeneratedError.isInstance(cause)) {
        const { lastSaved } = gen;
        if (stepWaits(lastSaved).kind === "answered") {
          for (const message of lastSaved) {
            await ctx.runMutation(
              component.messages.updateMessage,
              omitUndefined({
                messageId: message._id,
                patch: { status: "failed", error: errorToString(cause) },
                onSaveMessages,
              }),
            );
          }
        }
      }
      return settle({ error: reason, cause });
    },
    endStep: async (step, error) => {
      const replay = stepReplay(step.stepNumber);
      if (replay.kind === "saved") {
        restoreSavedStep(step, replay.step, (id) =>
          savedApproval(step.stepNumber, id),
        );
        return;
      }
      move({
        type: "stepEnded",
        held: omitUndefined({
          step,
          responseMessages: [
            ...initialResponseMessages,
            ...step.response.messages,
          ],
          error,
          content: contentOf(step),
        }),
      });
      initialResponseMessages = [];
      await report({ step });
    },
    beforeStep: async (step) => {
      const { stepNumber, responseMessages } = step;
      if (stepNumber === 0) {
        initialResponseMessages = claims
          ? await claims.answer(step)
          : [...responseMessages];
        return;
      }
      if (gen.kind !== "running") return refuse(gen);
      const saving = saveHeld(gen.held, true).then(
        () => undefined,
        (error: unknown) => ({ error, cause: error }),
      );
      move({ type: "savingHeld", saving });
      // A failed save rejects prepareStep, which fails the call through the
      // AI SDK.
      const failure = await saving;
      if (failure !== undefined) {
        move({ type: "saveFailed", failure });
        throw failure.error;
      }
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
      if (resume?.done || entryOf(toSave)?.replayed) return;
      // An output made after the generation ended is only reported.
      if (gen.kind !== "running") {
        await report(toSave);
        return refuse(gen);
      }
      // The approved calls' results a job's own prepareStep kept from answer
      // are saved with its step. A caller may save a plain step again, but
      // not those results, nor a turn's step.
      let persisting = false;
      const content =
        "step" in toSave ? contentOf(toSave.step) : generation.content;
      const saved = (async () => {
        if (claims && "step" in toSave) await claims.answerRan();
        persisting = true;
        return persist(
          toSave,
          createPendingMessage,
          omitUndefined({
            finishStreamId,
            content,
          }),
        );
      })();
      // Stopped elsewhere, or its prompt deleted, the generation fails, as
      // it does when a turn's step or the approved calls' results don't save.
      const saving = saved.then(
        (stoppedBy) => {
          if (stoppedBy === undefined) return undefined;
          const error = new Error(stoppedBy);
          return { error, cause: error };
        },
        (error: unknown) =>
          "step" in toSave && (turn !== undefined || !persisting)
            ? { error, cause: error }
            : undefined,
      );
      move({ type: "saving", saving });
      const failure = await saving;
      if (failure !== undefined) await settle().catch(() => {});
      // A stopped output is still reported.
      const stoppedBy = await saved;
      await report(toSave);
      if (stoppedBy !== undefined) throw failure!.error;
    },
    replayed: (stepNumber) => !!steps[stepNumber]?.replayed,
    savedApproval,
  };
}
