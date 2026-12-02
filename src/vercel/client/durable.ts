import type {
  LanguageModelV4,
  LanguageModelV4Content,
  LanguageModelV4FinishReason,
  LanguageModelV4StreamPart,
  LanguageModelV4ToolResult,
  LanguageModelV4Usage,
  SharedV4ProviderMetadata,
} from "@ai-sdk/provider";
import { APICallError } from "@ai-sdk/provider";
import type { ToolResultOutput } from "@ai-sdk/provider-utils";
import type { LanguageModel, ModelMessage } from "ai";
import { resolveLanguageModel } from "ai/internal";
import type { MessageDoc, Usage } from "../../validators.js";
import { docsToModelMessages } from "../mapping.js";
import type { AgentComponent } from "./types.js";

/** What a turn's begin hands its generation (component-internal). */
/**
 * What a save hands a generation: a turn's state for the generation holding
 * its handle, or the step a decision's request belongs to.
 */
export type Resume =
  | TurnResume
  | { generationId?: undefined; requestStepKey: string };

export type TurnResume = {
  generationId: string;
  step: number;
  stepKey: string;
  /** A continuation's: the step whose approved calls it runs first. */
  requestStepKey?: string;
  done?: boolean;
  replay?: { step: number; messages: MessageDoc[] }[];
  /** Rows other turns wrote at the turn's order, which it doesn't read. */
  hidden?: string[];
  calls?: {
    toolCallId: string;
    toolName: string;
    input: unknown;
    output: unknown;
    content?: LanguageModelV4Content[];
  }[];
};

/**
 * A turn generation's failure: a retry may answer it, unless it is a model's
 * non-retryable error, which is the turn's answer.
 */
export function failureOf(error: unknown): "retryable" | "final" {
  const cause =
    error instanceof Error && "lastError" in error
      ? (error as { lastError: unknown }).lastError
      : error;
  return APICallError.isInstance(cause) && !cause.isRetryable
    ? "final"
    : "retryable";
}

/** On a tool ctx: the key of the step its calls belong to. */
export const STEP_KEY = Symbol("stepKey");

/**
 * On a plain generation's tool ctx: the turn whose request step's approved
 * calls it runs, which are recorded like the turn's.
 */
export const TURN_STEP = Symbol("turnStep");

/** On a tool ctx: the turn's generation its tools belong to. */
export const GENERATION = Symbol("generation");

export type GenerationState = {
  component: AgentComponent;
  threadId: string;
  /** The turn's handle. */
  generationId: string;
  /** The content the model has produced in the current step so far. */
  content: LanguageModelV4Content[];
  /**
   * What the replayed steps' calls gave the model, by step index, then by
   * call: a real later step may reuse a replayed call's id.
   */
  known: Map<string, ToolResultOutput>[];
  /** The step index stepModels last handed a model for: the running step. */
  step: number;
};

type Step = {
  content: LanguageModelV4Content[];
  finishReason: LanguageModelV4FinishReason;
  usage: LanguageModelV4Usage;
  providerMetadata?: SharedV4ProviderMetadata;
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
    ...(u.raw ? { raw: u.raw as LanguageModelV4Usage["raw"] } : {}),
  };
}

const finishOf = (content: LanguageModelV4Content[], unified?: string) => ({
  unified: (unified ??
    (content.some((c) => c.type === "tool-call")
      ? "tool-calls"
      : "stop")) as LanguageModelV4FinishReason["unified"],
  raw: undefined,
});

/** A saved step's model output, as the model returned it. */
function contentOf(messages: ModelMessage[]): LanguageModelV4Content[] {
  return messages.flatMap((m): LanguageModelV4Content[] => {
    if (m.role !== "assistant") return [];
    if (typeof m.content === "string") {
      return m.content ? [{ type: "text", text: m.content }] : [];
    }
    return m.content.flatMap((p): LanguageModelV4Content[] => {
      const options = "providerOptions" in p ? p.providerOptions : undefined;
      const meta = options
        ? { providerMetadata: options as SharedV4ProviderMetadata }
        : {};
      if (p.type === "text") return [{ type: "text", text: p.text, ...meta }];
      if (p.type === "reasoning") {
        return [{ type: "reasoning", text: p.text, ...meta }];
      }
      if (p.type === "tool-call") {
        return [
          {
            type: "tool-call",
            toolCallId: p.toolCallId,
            toolName: p.toolName,
            input: JSON.stringify(p.input ?? {}),
            ...(p.providerExecuted ? { providerExecuted: true } : {}),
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
  const content = [
    ...contentOf(docsToModelMessages(docs)),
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
    ...(assistant?.providerMetadata
      ? { providerMetadata: assistant.providerMetadata }
      : {}),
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

/**
 * The steps a turn's generation already has: complete ones from their saved
 * rows, and the crashed one from what its mutation tools recorded. Each
 * replays without a model call, at its own step index.
 */
export function replayPlan(resume: TurnResume) {
  const steps: Step[] = [];
  const known: Map<string, ToolResultOutput>[] = [];
  for (const { messages } of resume.replay ?? []) {
    steps.push(stepOf(messages));
    known.push(outputsOf(docsToModelMessages(messages)));
  }
  const saved = steps.length;
  const recorded = (resume.calls ?? [])
    .map((c) => c.content ?? [])
    .sort((a, b) => b.length - a.length)[0];
  if (recorded?.length) {
    steps.push({
      content: recorded,
      finishReason: finishOf(recorded),
      usage: noUsage,
    });
  }
  return { steps, saved, known };
}

function partsOf(step: Step): LanguageModelV4StreamPart[] {
  const parts: LanguageModelV4StreamPart[] = [
    { type: "stream-start", warnings: [] },
  ];
  step.content.forEach((c, i) => {
    const id = `r${i}`;
    if (c.type === "text" || c.type === "reasoning") {
      const meta = c.providerMetadata
        ? { providerMetadata: c.providerMetadata }
        : {};
      parts.push(
        { type: `${c.type}-start`, id, ...meta },
        { type: `${c.type}-delta`, id, delta: c.text },
        { type: `${c.type}-end`, id, ...meta },
      );
    } else {
      parts.push(c as LanguageModelV4StreamPart);
    }
  });
  parts.push({
    type: "finish",
    finishReason: step.finishReason,
    usage: step.usage,
    ...(step.providerMetadata
      ? { providerMetadata: step.providerMetadata }
      : {}),
  });
  return parts;
}

function replayed(
  model: LanguageModelV4,
  step: Step,
  state: GenerationState,
): LanguageModelV4 {
  const wrapped = Object.create(model) as LanguageModelV4;
  wrapped.doGenerate = async () => {
    state.content = step.content;
    return {
      content: step.content,
      finishReason: step.finishReason,
      usage: step.usage,
      ...(step.providerMetadata
        ? { providerMetadata: step.providerMetadata }
        : {}),
      warnings: [],
    };
  };
  wrapped.doStream = async () => {
    state.content = step.content;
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

/** A real step's model, recording its content for the step's records. */
function recording(
  model: LanguageModelV4,
  state: GenerationState,
): LanguageModelV4 {
  const wrapped = Object.create(model) as LanguageModelV4;
  wrapped.doGenerate = async (options) => {
    state.content = [];
    const result = await model.doGenerate(options);
    state.content = result.content;
    return result;
  };
  wrapped.doStream = async (options) => {
    state.content = [];
    const result = await model.doStream(options);
    const open = new Map<
      string,
      { text: string; providerMetadata?: SharedV4ProviderMetadata }
    >();
    return {
      ...result,
      stream: result.stream.pipeThrough(
        new TransformStream<
          LanguageModelV4StreamPart,
          LanguageModelV4StreamPart
        >({
          transform(part, controller) {
            if (part.type === "text-start" || part.type === "reasoning-start") {
              open.set(part.id, {
                text: "",
                providerMetadata: part.providerMetadata,
              });
            } else if (
              part.type === "text-delta" ||
              part.type === "reasoning-delta"
            ) {
              // As the AI SDK merges them: a delta's metadata replaces what
              // came before (Anthropic's signature_delta).
              const o = open.get(part.id);
              if (o) {
                o.text += part.delta;
                if (part.providerMetadata != null) {
                  o.providerMetadata = part.providerMetadata;
                }
              }
            } else if (
              part.type === "text-end" ||
              part.type === "reasoning-end"
            ) {
              const o = open.get(part.id);
              const providerMetadata =
                part.providerMetadata ?? o?.providerMetadata;
              state.content.push({
                type: part.type === "text-end" ? "text" : "reasoning",
                text: o?.text ?? "",
                ...(providerMetadata ? { providerMetadata } : {}),
              });
            } else if (
              part.type === "tool-call" ||
              part.type === "tool-result" ||
              part.type === "source"
            ) {
              state.content.push(part);
            }
            controller.enqueue(part);
          },
        }),
      ),
    };
  };
  return wrapped;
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
  replayOnly: boolean,
) {
  return (stepNumber: number, chosen: LanguageModel): LanguageModelV4 => {
    const model = resolveLanguageModel(chosen);
    // wrapTools' execute and toModelOutput read state.step to look up only
    // this step's replayed results.
    state.step = stepNumber;
    const step = plan.steps[stepNumber];
    if (step) return replayed(model, step, state);
    if (replayOnly) {
      return replayed(
        model,
        { content: [], finishReason: finishOf([]), usage: noUsage },
        state,
      );
    }
    return recording(model, state);
  };
}
