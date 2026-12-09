import type {
  LanguageModelV4,
  LanguageModelV4Content,
  LanguageModelV4File,
  LanguageModelV4FinishReason,
  LanguageModelV4StreamPart,
  LanguageModelV4ToolCall,
  LanguageModelV4ToolResult,
  LanguageModelV4Usage,
  SharedV4ProviderMetadata,
  SharedV4Warning,
} from "@ai-sdk/provider";
import { APICallError } from "@ai-sdk/provider";
import {
  convertUint8ArrayToBase64,
  isAbortError,
  type ToolResultOutput,
} from "@ai-sdk/provider-utils";
import type {
  LanguageModel,
  ModelMessage,
  ToolCallRepairFunction,
  ToolSet,
} from "ai";
import { RetryError } from "ai";
import { resolveLanguageModel } from "ai/internal";
import { ConvexError } from "convex/values";
import type { MessageDoc, Usage } from "../../validators.js";
import { loadInputSchemaInput } from "../../streaming/toolJson.js";
import { docsToModelMessages } from "../mapping.js";
import {
  bytesToStore,
  inlineBudget,
  storeBytes,
  type MaterializedFileRef,
} from "../fileMaterialization.js";
import type { ActionCtx, AgentComponent } from "./types.js";
import { errorToString } from "./utils.js";

/**
 * What a turn's begin hands its generation (component-internal): its id, the
 * saved steps, which replay, and the one open step it runs first, with the
 * model content its recorded calls had read.
 */
export type Resume = {
  generationId: string;
  generation: number;
  /** None for a plain generation, which replays a finished reply. */
  turnId?: string;
  promptMessageId: string;
  order: number;
  /** A plain generation's reply is finished: it replays, and saves nothing. */
  done?: boolean;
  replay: { step: number; messages: MessageDoc[] }[];
  steps?: { step: number; calls: { content?: LanguageModelV4Content[] }[] }[];
};

/**
 * On the default job's streamText args: the turn handle its generation
 * answers the turn with.
 */
export const TURN = Symbol("turn");

/**
 * A turn generation's failure: a retry may answer it, unless it is a model's
 * non-retryable error, which is the turn's answer. It runs again by itself
 * (transient) unless it is a ConvexError, an app's or this component's
 * refusal, an abort (a timeout is not one), such as the app's stop, or the
 * step it cut off started an `execute` tool, which would run again.
 */
export function failureOf(
  error: unknown,
  step?: { executed?: boolean },
): "transient" | "retryable" | "final" {
  const cause = RetryError.isInstance(error) ? error.lastError : error;
  if (APICallError.isInstance(cause) && !cause.isRetryable) return "final";
  return cause instanceof ConvexError ||
    (isAbortError(cause) && cause.name !== "TimeoutError") ||
    step?.executed
    ? "retryable"
    : "transient";
}

/**
 * Runs a turn's job and records its return, so a job that crashed is one
 * that never recorded it. A job whose failures wait for retryGeneration
 * records its own failure as retryable.
 */
export async function runTurnJob(
  ctx: ActionCtx,
  component: AgentComponent,
  { threadId, turn }: { threadId: string; turn: string },
  retryFailures: boolean,
  run: () => Promise<void>,
) {
  let error: string | undefined;
  let failure: "transient" | "retryable" | "final" | undefined = retryFailures
    ? undefined
    : "retryable";
  try {
    if (!retryFailures) {
      await ctx.runMutation(component.generations.holdCrash, {
        threadId,
        turn,
      });
    }
    await run();
  } catch (e) {
    error = errorToString(e);
    failure ??= failureOf(e);
    throw e;
  } finally {
    const returned = ctx.runMutation(component.generations.returned, {
      threadId,
      turn,
      error,
      failure,
    });
    if (error === undefined) {
      await returned;
    } else {
      // The job's error is its own. Unrecorded, the job reads as crashed,
      // which a retry runs again.
      await returned.catch((e: unknown) =>
        console.error(
          "[@convex-dev/agent] A generateAction's error wasn't recorded:",
          e,
        ),
      );
    }
  }
}

/** On a tool ctx: the generation its calls belong to. */
export const GENERATION = Symbol("generation");
/** On a tool: it is a mutation tool, whose calls' mutations are recorded. */
export const MUTATION = Symbol("mutation");
/**
 * On an approved call's options: the claim it runs under, whose request step
 * records its mutations.
 */
export const APPROVED = Symbol("approved");
export type Approved = {
  approvalId: string;
  generationId: string;
  /** Its claim holds its request's step: a plain request's holds none. */
  keyed: boolean;
};

export type GenerationState = {
  component: AgentComponent;
  threadId: string;
  /** The turn's handle and the generation's id: none for a plain one. */
  turn?: { handle: string; generation: number };
  /** The turn's step the calls starting now belong to, which records them. */
  step?: number;
  /** The content the model has produced in the current step so far. */
  content: LanguageModelV4Content[];
  /** The current step's repaired calls, by the model's call they repair. */
  repairs: Map<string, LanguageModelV4ToolCall>;
  /** The current step's calls the SDK ran: it runs only a call it accepted. */
  ran: Set<string>;
  /** The current step started an `execute` tool, which a rerun runs again. */
  executed?: boolean;
  /**
   * Called with a step's tool calls before they run, so a crash after an
   * `execute` tool started waits for retryGeneration.
   */
  beforeCalls?: (
    calls: { toolCallId: string; toolName: string }[],
  ) => Promise<void>;
  /**
   * What the running step has from an earlier attempt, set as each step
   * starts. A later step may reuse an earlier step's call id.
   */
  replay: StepReplay;
};

/** A step an earlier attempt saved, as its rows give its calls. */
export type SavedStep = {
  /** What each call gave the model, by call. */
  outputs: Map<string, ToolResultOutput>;
  /**
   * The calls its rows asked approval for and left unanswered: they never
   * ran. A policy's answer is saved in the step's own rows; a user's is saved
   * after the step, in other rows.
   */
  awaitingApproval: Set<string>;
  /**
   * The calls it left waiting for the client's output, which asked nothing:
   * they never ran.
   */
  awaitingOutput: Set<string>;
};

/** What the open step's mutations returned for its committed calls, by call. */
export type RecordedOutputs = Map<string, { output: unknown }>;

/** What the running step has from an earlier attempt of its generation. */
export type StepReplay =
  /**
   * Before the first step: the calls running are a continuation's approved
   * calls, each under its claim, which records its mutation.
   */
  | { kind: "approved" }
  /** A step no earlier attempt reached: its calls run. */
  | { kind: "live" }
  /** A step an earlier attempt saved: none of its calls runs again. */
  | { kind: "saved"; step: SavedStep }
  /**
   * The step an earlier attempt left open: a call whose mutation committed
   * returns what it recorded, and any other call runs.
   */
  | { kind: "open"; recorded: RecordedOutputs };

type Step = {
  content: LanguageModelV4Content[];
  finishReason: LanguageModelV4FinishReason;
  usage: LanguageModelV4Usage;
  providerMetadata?: SharedV4ProviderMetadata;
  warnings?: SharedV4Warning[];
};

const noUsage: LanguageModelV4Usage = {
  inputTokens: {
    total: undefined,
    noCache: undefined,
    cacheRead: undefined,
    cacheWrite: undefined,
  },
  outputTokens: { total: undefined, text: undefined, reasoning: undefined },
};

function usageOf(u: Usage | undefined): LanguageModelV4Usage {
  if (!u) return noUsage;
  return {
    inputTokens: {
      total: u.promptTokens,
      noCache: u.nonCachedInputTokens,
      cacheRead: u.cachedInputTokens,
      cacheWrite: u.cacheWriteInputTokens,
    },
    outputTokens: {
      total: u.completionTokens,
      text: u.textOutputTokens,
      reasoning: u.reasoningTokens,
    },
    raw: u.raw as LanguageModelV4Usage["raw"],
  };
}

const finishOf = (content: LanguageModelV4Content[], unified?: string) => ({
  unified: (unified ??
    (content.some((c) => c.type === "tool-call")
      ? "tool-calls"
      : "stop")) as LanguageModelV4FinishReason["unified"],
  raw: undefined,
});

/** A saved file's data as the model returned it: its bytes or its URL. */
function fileDataOf(data: unknown): LanguageModelV4File["data"] | undefined {
  if (data instanceof URL) return { type: "url", url: data };
  if (typeof data === "string" || data instanceof Uint8Array) {
    return { type: "data", data };
  }
  if (data instanceof ArrayBuffer) {
    return { type: "data", data: new Uint8Array(data) };
  }
  const tagged = data as { type?: string };
  return tagged.type === "data" || tagged.type === "url"
    ? (tagged as LanguageModelV4File["data"])
    : undefined;
}

/**
 * Each call's input as the AI SDK accepted it, before its tool's schema ran,
 * parsed as the AI SDK parses it.
 */
export function modelInputsOf(content: LanguageModelV4Content[]) {
  const inputs = new Map<string, { toolName: string; input: unknown }>();
  for (const part of content) {
    if (part.type !== "tool-call") continue;
    const text = part.input.trim();
    try {
      const input = text === "" ? {} : JSON.parse(text);
      inputs.set(part.toolCallId, { toolName: part.toolName, input });
    } catch {
      // The AI SDK keeps input that isn't JSON as the model sent it.
    }
  }
  return inputs;
}

/** A saved step's model output, as the model returned it. */
function contentOf(
  messages: ModelMessage[],
  modelInputs: Map<string, unknown>,
): LanguageModelV4Content[] {
  return messages.flatMap((m): LanguageModelV4Content[] => {
    if (m.role !== "assistant") return [];
    if (typeof m.content === "string") {
      return m.content ? [{ type: "text", text: m.content }] : [];
    }
    return m.content.flatMap((p): LanguageModelV4Content[] => {
      const meta = {
        providerMetadata: (p as { providerOptions?: SharedV4ProviderMetadata })
          .providerOptions,
      };
      if (p.type === "text") return [{ type: "text", text: p.text, ...meta }];
      if (p.type === "reasoning") {
        return [{ type: "reasoning", text: p.text, ...meta }];
      }
      if (p.type === "file" || p.type === "reasoning-file") {
        const data = fileDataOf(p.data);
        return data
          ? [{ type: p.type, mediaType: p.mediaType, data, ...meta }]
          : [];
      }
      if (p.type === "tool-call") {
        return [
          {
            type: "tool-call",
            toolCallId: p.toolCallId,
            toolName: p.toolName,
            input: JSON.stringify(
              modelInputs.has(p.toolCallId)
                ? modelInputs.get(p.toolCallId)
                : (p.input ?? {}),
            ),
            providerExecuted: p.providerExecuted,
            ...meta,
          },
        ];
      }
      // A provider-executed tool's result is the model's output, not a call's.
      if (p.type === "tool-result") {
        const { output } = p;
        return [
          {
            type: "tool-result",
            toolCallId: p.toolCallId,
            toolName: p.toolName,
            result: ("value" in output
              ? output.value
              : output) as LanguageModelV4ToolResult["result"],
            ...(output.type === "error-text" || output.type === "error-json"
              ? { isError: true }
              : {}),
            ...meta,
          },
        ];
      }
      return [];
    });
  });
}

/** A saved step, with the usage, finish and metadata its row kept. */
function stepOf(docs: MessageDoc[]): Step {
  const modelInputs = new Map<string, unknown>();
  for (const doc of docs) {
    if (!Array.isArray(doc.message?.content)) continue;
    for (const part of doc.message.content) {
      if (part.type !== "tool-call") continue;
      const { inputSchemaInput } = loadInputSchemaInput(part.providerOptions);
      if (inputSchemaInput !== undefined) {
        modelInputs.set(part.toolCallId, inputSchemaInput);
      }
    }
  }
  const content = [
    ...contentOf(docsToModelMessages(docs), modelInputs),
    ...docs.flatMap((d) =>
      (d.sources ?? []).map(
        ({ providerOptions: _, ...source }) =>
          ({ ...source, type: "source" }) as LanguageModelV4Content,
      ),
    ),
  ];
  const assistant = docs.find((d) => d.message?.role === "assistant");
  return {
    content,
    finishReason: finishOf(content, assistant?.finishReason),
    usage: usageOf(assistant?.usage),
    providerMetadata: assistant?.providerMetadata,
    // A turn's rows are saved by serializeWarnings: the AI SDK's own types.
    warnings: assistant?.warnings as SharedV4Warning[] | undefined,
  };
}

function outputsOf(messages: ModelMessage[]) {
  const out = new Map<string, ToolResultOutput>();
  for (const m of messages) {
    if (m.role !== "tool") continue;
    for (const p of m.content) {
      if (p.type === "tool-result") out.set(p.toolCallId, p.output);
    }
  }
  return out;
}

/** An open step's replay of what its mutation tools recorded, if any. */
export function recordedStep(
  content: LanguageModelV4Content[] | null | undefined,
): Step | undefined {
  return content?.length
    ? { content, finishReason: finishOf(content), usage: noUsage }
    : undefined;
}

// A step's calls each record its content: each of its files is stored once.
const storedFiles = new WeakMap<object, Promise<MaterializedFileRef>>();

/**
 * A step's content as a record's args carry it: a generated file's URL as a
 * string, and its bytes as base64, or past what a message keeps inline, in
 * file storage as its saved message keeps them. A stored file's part names
 * its file, which the record owns.
 */
export function recordable(
  ctx: ActionCtx,
  component: AgentComponent,
  content: LanguageModelV4Content[],
) {
  // Each part decides before the first await, in order: a step's content only
  // grows, so a part's call decides it as its earlier calls did.
  const budget = inlineBudget();
  return Promise.all(
    content.map(async (part) => {
      if (part.type !== "file" && part.type !== "reasoning-file") return part;
      const { data } = part;
      if (data.type === "url") {
        return { ...part, data: { type: "url", url: data.url.href } };
      }
      let stored = storedFiles.get(part);
      const bytes = stored ? undefined : bytesToStore(ctx, data.data, budget);
      if (bytes) {
        stored = storeBytes(ctx, component, bytes, part.mediaType);
        storedFiles.set(part, stored);
        stored.catch(() => storedFiles.delete(part));
      }
      const file = await stored;
      return file
        ? { ...part, data: { type: "url", url: file.url }, fileId: file.fileId }
        : {
            ...part,
            data: {
              type: "data",
              data:
                typeof data.data === "string"
                  ? data.data
                  : convertUint8ArrayToBase64(data.data),
            },
          };
    }),
  );
}

/** A recorded step's content as the model returned it. */
function restored(content: LanguageModelV4Content[]) {
  return content.map((part) =>
    (part.type === "file" || part.type === "reasoning-file") &&
    part.data.type === "url"
      ? { ...part, data: { ...part.data, url: new URL(part.data.url) } }
      : part,
  );
}

/**
 * The steps a turn's generation already has: complete ones from their saved
 * rows, and the crashed one from what its mutation tools recorded. Each
 * replays without a model call, at its own step index. `steps` lists the
 * saved steps first, each at the index of its `saved` entry.
 */
export function replayPlan(resume: Resume) {
  const steps: Step[] = [];
  const saved: SavedStep[] = [];
  for (const [at, { messages }] of resume.replay.entries()) {
    steps.push(stepOf(messages));
    // The AI SDK starts a step only once each of the last one's calls has its
    // output, so only the generation's last step can have a call waiting for
    // the client. In any other step, a call without a result ran and its
    // result was deleted.
    const isLast =
      at === resume.replay.length - 1 && resume.steps?.[0] === undefined;
    saved.push(savedStep(docsToModelMessages(messages), isLast));
  }
  const recorded = recordedStep(
    restored(
      (resume.steps?.[0]?.calls ?? [])
        .map((c) => c.content ?? [])
        .sort((a, b) => b.length - a.length)[0] ?? [],
    ),
  );
  if (recorded) steps.push(recorded);
  return { steps, saved };
}

function savedStep(messages: ModelMessage[], isLast: boolean): SavedStep {
  const parts = messages.flatMap((message) =>
    typeof message.content === "string" ? [] : [...message.content],
  );
  const outputs = outputsOf(messages);
  const answered = new Set<string>();
  const asked = new Set<string>();
  for (const part of parts) {
    if (part.type === "tool-approval-response") answered.add(part.approvalId);
    if (part.type === "tool-approval-request") asked.add(part.toolCallId);
  }
  const awaitingApproval = new Set<string>();
  for (const part of parts) {
    if (
      part.type === "tool-approval-request" &&
      !answered.has(part.approvalId)
    ) {
      awaitingApproval.add(part.toolCallId);
    }
  }
  const awaitingOutput = new Set<string>();
  if (isLast) {
    for (const part of parts) {
      if (
        part.type === "tool-call" &&
        part.providerExecuted !== true &&
        !outputs.has(part.toolCallId) &&
        !asked.has(part.toolCallId)
      ) {
        awaitingOutput.add(part.toolCallId);
      }
    }
  }
  return { outputs, awaitingApproval, awaitingOutput };
}

function partsOf(step: Step): LanguageModelV4StreamPart[] {
  const parts: LanguageModelV4StreamPart[] = [
    { type: "stream-start", warnings: step.warnings ?? [] },
  ];
  step.content.forEach((c, i) => {
    const id = `r${i}`;
    if (c.type === "text" || c.type === "reasoning") {
      const meta = { providerMetadata: c.providerMetadata };
      parts.push(
        { type: `${c.type}-start`, id, ...meta },
        { type: `${c.type}-delta`, id, delta: c.text },
        { type: `${c.type}-end`, id, ...meta },
      );
    } else {
      parts.push(c as LanguageModelV4StreamPart);
    }
  });
  const { content: _, warnings: __, ...end } = step;
  parts.push({ type: "finish", ...end });
  return parts;
}

/** The calls the app's tools run: the provider runs its own. */
export const callsIn = (content: LanguageModelV4Content[]) =>
  content.flatMap((part) =>
    part.type === "tool-call" && !part.providerExecuted ? [part] : [],
  );

function replayed(
  model: LanguageModelV4,
  step: Step,
  state: GenerationState,
): LanguageModelV4 {
  const wrapped = Object.create(model) as LanguageModelV4;
  wrapped.doGenerate = async () => {
    state.content = step.content;
    await state.beforeCalls?.(callsIn(step.content));
    return { ...step, warnings: step.warnings ?? [] };
  };
  wrapped.doStream = async () => {
    state.content = step.content;
    await state.beforeCalls?.(callsIn(step.content));
    const parts = partsOf(step);
    return {
      stream: new ReadableStream({
        start(c) {
          parts.forEach((p) => c.enqueue(p));
          c.close();
        },
      }),
    };
  };
  return wrapped;
}

/** The content a step's records keep: what a replay of the step returns. */
const kept = (part: { type: string }) =>
  [
    "text",
    "reasoning",
    "file",
    "reasoning-file",
    "tool-call",
    "tool-result",
    "source",
  ].includes(part.type);

/** A real step's model, recording its content for the step's records. */
function recording(
  model: LanguageModelV4,
  state: GenerationState,
): LanguageModelV4 {
  const wrapped = Object.create(model) as LanguageModelV4;
  wrapped.doGenerate = async (options) => {
    state.content = [];
    state.repairs = new Map();
    state.ran = new Set();
    const result = await model.doGenerate(options);
    state.content = result.content.filter(kept);
    await state.beforeCalls?.(callsIn(result.content));
    return result;
  };
  wrapped.doStream = async (options) => {
    state.content = [];
    state.repairs = new Map();
    state.ran = new Set();
    const result = await model.doStream(options);
    const open = new Map<
      string,
      Extract<LanguageModelV4Content, { type: "text" | "reasoning" }>
    >();
    return {
      ...result,
      stream: result.stream.pipeThrough(
        new TransformStream<
          LanguageModelV4StreamPart,
          LanguageModelV4StreamPart
        >({
          async transform(part, controller) {
            if (part.type === "text-start" || part.type === "reasoning-start") {
              open.set(part.id, {
                type: part.type === "text-start" ? "text" : "reasoning",
                text: "",
                providerMetadata: part.providerMetadata,
              });
            } else if (
              part.type === "text-delta" ||
              part.type === "reasoning-delta"
            ) {
              // As the AI SDK merges them: a delta's metadata replaces what
              // came before (Anthropic's signature_delta).
              const o = open.get(part.id)!;
              o.text += part.delta;
              if (part.providerMetadata != null) {
                o.providerMetadata = part.providerMetadata;
              }
            } else if (
              part.type === "text-end" ||
              part.type === "reasoning-end"
            ) {
              const o = open.get(part.id)!;
              state.content.push({
                ...o,
                providerMetadata: part.providerMetadata ?? o.providerMetadata,
              });
            } else if (kept(part)) {
              state.content.push(part as LanguageModelV4Content);
            }
            if (part.type === "tool-call") {
              await state.beforeCalls?.(callsIn([part]));
            }
            controller.enqueue(part);
          },
        }),
      ),
    };
  };
  return wrapped;
}

/** The app's repair, remembering each call it repairs. */
export function recordingRepairs<TOOLS extends ToolSet>(
  repair: ToolCallRepairFunction<TOOLS>,
  state: GenerationState,
): ToolCallRepairFunction<TOOLS> {
  return async (options) => {
    const repaired = await repair(options);
    if (repaired) state.repairs.set(options.toolCall.toolCallId, repaired);
    return repaired;
  };
}

/**
 * The step's content with each repaired call the AI SDK accepted in place of
 * the model's: a replay returns that call, and never repairs it again. A
 * repair the SDK refused leaves the model's call, as its invalid call kept it.
 */
export function acceptedContent(
  state: GenerationState,
  accepted: (toolCallId: string) => boolean,
): LanguageModelV4Content[] {
  return state.content.map((part) => {
    const repaired =
      part.type === "tool-call"
        ? state.repairs.get(part.toolCallId)
        : undefined;
    return repaired && accepted(repaired.toolCallId) ? repaired : part;
  });
}

/**
 * The model for step `stepNumber` of a turn's generation, whichever model the
 * step chose: a replayed step returns what it returned, a real one records.
 * One step index for every model, so a `prepareStep` model switch replays the
 * same steps.
 */
export function stepModels(
  plan: ReturnType<typeof replayPlan>,
  state: GenerationState,
): (stepNumber: number, chosen: LanguageModel) => LanguageModel {
  return (stepNumber: number, chosen: LanguageModel): LanguageModelV4 => {
    const model = resolveLanguageModel(chosen);
    const step = plan.steps[stepNumber];
    if (step) return replayed(model, step, state);
    return recording(model, state);
  };
}
