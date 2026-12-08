import {
  smoothStream,
  type AsyncIterableStream,
  type ChunkDetector,
  type StreamTextTransform,
  type ToolSet,
  type UIMessageChunk,
} from "ai";
import type { PaginationResult } from "convex/server";
import { v, type VObject } from "convex/values";
import { errorToString } from "../../errors.js";
import { convexValueSize } from "../../streaming/valueSize.js";
import { inlineBudget } from "../fileMaterialization.js";
import { storeLargeStreamOutputs } from "../mapping.js";
import {
  encodeToolJsonChunks,
  sendToolJson,
} from "../../streaming/toolJson.js";
import {
  vMessageDoc,
  vMessageStatus,
  vPaginationResult,
  vStreamDelta,
  vStreamMessage,
  type ProviderOptions,
  type StreamArgs,
  type StreamDelta,
  type StreamMessage,
} from "../../validators.js";
import type {
  ActionCtx,
  AgentComponent,
  MutationCtx,
  QueryCtx,
  SyncStreamsReturnValue,
} from "./types.js";
import type { UIMessage } from "../UIMessages.js";

const vSyncStreamsReturnValue = v.optional(
  v.union(
    v.object({ kind: v.literal("list"), messages: v.array(vStreamMessage) }),
    v.object({ kind: v.literal("deltas"), deltas: v.array(vStreamDelta) }),
  ),
);

/** The `returns` of a query for `useThreadMessages`, from `listMessages`. */
export const vStreamMessagesReturnValue = v.object({
  ...vPaginationResult(vMessageDoc).fields,
  streams: vSyncStreamsReturnValue,
});

// `parts` and `metadata` depend on the app's tools, data parts and metadata,
// so they aren't checked. vStreamUIMessagesReturnValue is still typed with
// UIMessage, so `useUIMessages` keeps their types for queries that declare it.
const vUIMessage = v.object({
  id: v.string(),
  role: v.union(v.literal("system"), v.literal("user"), v.literal("assistant")),
  parts: v.array(v.any()),
  metadata: v.optional(v.any()),
  key: v.string(),
  order: v.number(),
  stepOrder: v.number(),
  status: v.union(v.literal("streaming"), vMessageStatus),
  agentName: v.optional(v.string()),
  userId: v.optional(v.string()),
  text: v.string(),
  _creationTime: v.number(),
});

const vStreamUIMessagesFields = {
  ...vPaginationResult(vUIMessage).fields,
  streams: vSyncStreamsReturnValue,
};

/**
 * The `returns` of a query for `useUIMessages`, from `listUIMessages` and
 * optionally `syncStreams`.
 */
export const vStreamUIMessagesReturnValue = v.object(
  vStreamUIMessagesFields,
) as unknown as VObject<
  PaginationResult<UIMessage> & { streams?: SyncStreamsReturnValue },
  typeof vStreamUIMessagesFields
>;

/**
 * A function that handles fetching stream deltas, used with the React hooks
 * `useThreadMessages` or `useStreamingThreadMessages`.
 * @param ctx A ctx object from a query, mutation, or action.
 * @param component The agent component, usually `components.agent`.
 * @param args.threadId The thread to sync streams for.
 * @param args.streamArgs The stream arguments with per-stream cursors.
 * @returns The deltas for each stream from their existing cursor.
 */
export async function syncStreams(
  ctx: QueryCtx | MutationCtx | ActionCtx,
  component: AgentComponent,
  {
    threadId,
    streamArgs,
    includeStatuses,
  }: {
    threadId: string;
    streamArgs?: StreamArgs | undefined;
    // By default, only streaming messages are included.
    includeStatuses?: ("streaming" | "finished" | "aborted")[];
  },
): Promise<SyncStreamsReturnValue | undefined> {
  if (!streamArgs) return undefined;
  if (streamArgs.kind === "list") {
    return {
      kind: "list",
      messages: await listStreams(ctx, component, {
        threadId,
        startOrder: streamArgs.startOrder,
        includeStatuses,
      }),
    };
  } else {
    return {
      kind: "deltas",
      deltas: await ctx.runQuery(component.streams.listDeltas, {
        threadId,
        cursors: streamArgs.cursors,
      }),
    };
  }
}

export async function abortStream(
  ctx: MutationCtx | ActionCtx,
  component: AgentComponent,
  args: { reason: string } & (
    | { streamId: string }
    | { threadId: string; order: number }
  ),
): Promise<boolean> {
  if ("streamId" in args) {
    return await ctx.runMutation(component.streams.abort, {
      reason: args.reason,
      streamId: args.streamId,
    });
  } else {
    return await ctx.runMutation(component.streams.abortByOrder, {
      reason: args.reason,
      threadId: args.threadId,
      order: args.order,
    });
  }
}

/**
 * List the streaming messages for a thread.
 * @param ctx A ctx object from a query, mutation, or action.
 * @param component The agent component, usually `components.agent`.
 * @param args.threadId The thread to list streams for.
 * @param args.startOrder The order of the messages in the thread to start listing from.
 * @param args.includeStatuses The statuses to include in the list.
 * @returns The streams for the thread.
 */
export async function listStreams(
  ctx: QueryCtx | MutationCtx | ActionCtx,
  component: AgentComponent,
  {
    threadId,
    startOrder,
    includeStatuses,
  }: {
    threadId: string;
    startOrder?: number;
    includeStatuses?: ("streaming" | "finished" | "aborted")[];
  },
): Promise<StreamMessage[]> {
  return ctx.runQuery(component.streams.list, {
    threadId,
    startOrder,
    statuses: includeStatuses,
  });
}

export type StreamingOptions = {
  /**
   * Whether source parts emitted by the model are included in the persisted
   * delta stream. Defaults to false.
   */
  sendSources?: boolean;
  /**
   * The minimum granularity of deltas to save.
   * Note: this is not a guarantee that every delta will be exactly one line.
   * E.g. if "line" is specified, it won't save any deltas until it encounters
   * a newline character.
   * Defaults to a regex that chunks by punctuation followed by whitespace.
   */
  chunking?: "word" | "line" | RegExp | ChunkDetector;
  /**
   * The minimum number of milliseconds to wait between saving deltas.
   * Defaults to 250.
   */
  throttleMs?: number;
  /**
   * If set to true, this will return immediately, as it would if you weren't
   * saving the deltas. Otherwise, the call will "consume" the stream with
   * .consumeStream(), which waits for the stream to finish before returning.
   *
   * When saving deltas, you're often not interactin with the stream otherwise.
   */
  returnImmediately?: boolean;
};
export const DEFAULT_STREAMING_OPTIONS = {
  sendSources: false,
  // This chunks by sentences / clauses. Punctuation followed by whitespace.
  chunking: /[\p{P}\s]/u,
  throttleMs: 250,
  returnImmediately: false,
} satisfies StreamingOptions;

// A stream times out 10 minutes after its timeout was last rescheduled, which a
// write or heartbeat does at most every 2.5 minutes. A heartbeat 5 quiet
// minutes after the last write lands within 7.5 minutes of that, and its
// retries within 9.25.
const KEEPALIVE_MS = 5 * 60 * 1000;
const KEEPALIVE_RETRY_MS = [15 * 1000, 30 * 1000, 60 * 1000];

/**
 *
 * @param options The options passed to `agent.streamText` to decide whether to
 * save deltas while streaming.
 * @param existing The transforms passed to `agent.streamText` to merge with.
 * @returns The merged transforms to pass to the underlying `streamText` call.
 */
export function mergeTransforms<TOOLS extends ToolSet>(
  options: { chunking?: StreamingOptions["chunking"] } | boolean | undefined,
  existing:
    | StreamTextTransform<TOOLS>
    | Array<StreamTextTransform<TOOLS>>
    | undefined,
): Array<StreamTextTransform<TOOLS>> {
  const transforms = Array.isArray(existing)
    ? [...existing]
    : existing
      ? [existing]
      : [];
  if (options) {
    const chunking =
      typeof options === "boolean"
        ? DEFAULT_STREAMING_OPTIONS.chunking
        : options.chunking;
    transforms.push(smoothStream({ delayInMs: null, chunking }));
  }
  return transforms;
}

// Streamers whose stream something else aborted, so their deltas were refused.
const endedElsewhere = new WeakSet<object>();

/** Something else, like a stop, ended the stream and refused its deltas. */
export function abortedElsewhere(streamer: DeltaStreamer<any>): boolean {
  return endedElsewhere.has(streamer);
}

/**
 * DeltaStreamer can be used to save a stream of "parts" by writing
 * batches of them in "deltas" to the database so clients can subscribe
 * (using the syncStreams utility and client hooks) and re-hydrate the stream.
 * You can optionally compress the parts, e.g. concatenating text deltas, to
 * optimize the data in transit.
 */
export class DeltaStreamer<T> {
  streamId: string | undefined;
  public readonly config: {
    throttleMs: number;
    onAsyncAbort: (reason: string) => Promise<void>;
    compress: ((parts: T[]) => T[]) | null;
    materialize:
      | ((parts: T[]) => Promise<{
          parts: T[];
          fileRefs: Array<{ url: string; fileId: string }>;
        }>)
      | null;
  };
  #nextParts: T[] = [];
  // Parts `#createDelta` already ran through `config.materialize` and
  // `storeLargeStreamOutputs` and could not fit in its delta. They go out
  // first in the next delta as they are: running them through again would
  // count them against `#assistantInline` twice, and would store the empty
  // value of a result that is already in file storage over its reference.
  #readyParts: T[] = [];
  // Whether any part waits for a delta, in either queue.
  get #hasPendingParts() {
    return this.#nextParts.length > 0 || this.#readyParts.length > 0;
  }
  // What the open step's assistant message keeps inline of the results of
  // tools its provider ran. `storeLargeStreamOutputs` in mapping.ts counts
  // them here and refills it at each `start-step`.
  #assistantInline = inlineBudget();
  #latestWrite: number = 0;
  #ongoingWrite: Promise<void> | undefined;
  #flushTimer: ReturnType<typeof setTimeout> | undefined;
  #keepAliveTimer: ReturnType<typeof setTimeout> | undefined;
  #keepAliveStopped: boolean;
  #abortPromise: Promise<void> | undefined;
  #cursor: number = 0;
  public abortController: AbortController;
  /**
   * When true, external code finishes the stream row (atomically with the
   * message save, issue #181) and `consumeStream` must not.
   */
  #finishHandledExternally: boolean;
  /**
   * Set only where the row is finished before the source is drained. An
   * optimization, not a race guard: `addDelta` already returns false for a
   * non-streaming row.
   */
  #stoppedAccepting: boolean = false;
  #stepEnds = 0;
  #sourceDone = false;
  #progress: (() => void) | undefined;

  constructor(
    public readonly component: AgentComponent,
    public readonly ctx: MutationCtx | ActionCtx,
    config: {
      throttleMs: number | undefined;
      onAsyncAbort: (reason: string) => Promise<void>;
      abortSignal: AbortSignal | undefined;
      compress: ((parts: T[]) => T[]) | null;
      /** Defaults to false, meaning `consumeStream` finishes the stream. */
      finishHandledExternally?: boolean;
      materialize?: (parts: T[]) => Promise<{
        parts: T[];
        fileRefs: Array<{ url: string; fileId: string }>;
      }>;
      /** A stream already started, e.g. by the save of its pending message. */
      streamId?: string;
    },
    public readonly metadata: {
      threadId: string;
      userId?: string;
      order: number;
      stepOrder: number;
      agentName?: string;
      model?: string;
      provider?: string;
      providerOptions?: ProviderOptions;
      format: "UIMessageChunk" | undefined;
    },
  ) {
    this.config = {
      throttleMs: config.throttleMs ?? DEFAULT_STREAMING_OPTIONS.throttleMs,
      onAsyncAbort: config.onAsyncAbort,
      compress: config.compress,
      materialize: config.materialize ?? null,
    };
    this.#finishHandledExternally = config.finishHandledExternally ?? false;
    this.streamId = config.streamId;
    // Mutations can't use timers, and end long before a stream times out.
    this.#keepAliveStopped = !("runAction" in ctx);
    this.#keepAlive();
    this.#nextParts = [];
    this.#readyParts = [];
    this.abortController = new AbortController();
    this.abortController.signal.addEventListener("abort", () =>
      this.#progress?.(),
    );
    if (config.abortSignal) {
      const signal = config.abortSignal;
      const abortFromSignal = () => {
        const reason = signal.reason
          ? errorToString(signal.reason)
          : "abortSignal";
        void this.#abort(reason).catch(() => {
          // Best-effort cleanup — the stream timeout is the fallback.
        });
      };
      if (config.abortSignal.aborted) {
        abortFromSignal();
      } else {
        config.abortSignal.addEventListener("abort", abortFromSignal, {
          once: true,
        });
      }
    }
  }

  // Avoid race conditions by only creating once
  #creatingStreamIdPromise: Promise<string> | undefined;
  public async getStreamId() {
    if (this.abortController.signal.aborted) {
      await this.#abortPromise;
      throw new Error("Cannot create a stream after it has been aborted");
    }
    if (!this.streamId) {
      if (!this.#creatingStreamIdPromise) {
        this.#creatingStreamIdPromise = this.ctx.runMutation(
          this.component.streams.create,
          // This client's step saves put each tool result in a row of its
          // own (`oneResultPerMessage` in ../mapping.ts), which recovery in
          // component/streams.ts has to match.
          { ...this.metadata, toolResultRows: "perResult" },
        );
      }
      this.streamId = await this.#creatingStreamIdPromise;
      this.#keepAlive();
    }
    return this.streamId;
  }

  public async addParts(parts: T[]) {
    if (this.abortController.signal.aborted) {
      return;
    }
    if (this.#stoppedAccepting) {
      return;
    }
    // Buffer before awaiting: a part parked in stream creation would be
    // invisible to #flushPendingParts.
    this.#nextParts.push(...parts);
    const streamId = await this.getOrCreateStreamId({
      ifAborted: "returnUndefined",
    });
    if (!streamId) return;
    if (this.#stoppedAccepting || this.abortController.signal.aborted) {
      return;
    }
    if (
      !this.#ongoingWrite &&
      Date.now() - this.#latestWrite >= this.config.throttleMs
    ) {
      this.#startWrite();
    } else {
      this.#scheduleFlush();
    }
  }

  // The throttle is only reconsidered when the next part arrives, so a pause in
  // the stream would otherwise hold whatever is buffered until it resumes.
  #scheduleFlush() {
    if (this.#flushTimer) {
      return;
    }
    const wait = Math.max(
      0,
      this.config.throttleMs - (Date.now() - this.#latestWrite),
    );
    this.#flushTimer = setTimeout(() => {
      this.#flushTimer = undefined;
      if (
        this.#ongoingWrite ||
        !this.#hasPendingParts ||
        this.#stoppedAccepting ||
        this.abortController.signal.aborted
      ) {
        return;
      }
      // A write can start and land while this wake is armed, which moves the
      // deadline out from under it. Re-arm against the current one rather
      // than publishing early.
      if (Date.now() - this.#latestWrite < this.config.throttleMs) {
        this.#scheduleFlush();
        return;
      }
      this.#startWrite();
    }, wait);
  }

  #cancelScheduledFlush() {
    if (this.#flushTimer) {
      clearTimeout(this.#flushTimer);
      this.#flushTimer = undefined;
    }
  }

  #keepAlive(failures = 0) {
    const streamId = this.streamId;
    if (this.#keepAliveStopped || !streamId) return;
    clearTimeout(this.#keepAliveTimer);
    this.#keepAliveTimer = setTimeout(
      () => {
        this.ctx
          .runMutation(this.component.streams.heartbeat, { streamId })
          .then(
            () => this.#keepAlive(),
            () => this.#keepAlive(failures + 1),
          );
      },
      KEEPALIVE_RETRY_MS[failures - 1] ?? KEEPALIVE_MS,
    );
  }

  #stopKeepAlive() {
    this.#keepAliveStopped = true;
    if (this.#keepAliveTimer) clearTimeout(this.#keepAliveTimer);
  }

  public async consumeStream(stream: AsyncIterableStream<T>) {
    // An error part fails the stream, as it fails toUIMessageStream's outcome.
    // It is read here rather than in the AI SDK's onError, which runs before
    // the parts ahead of the error have reached this reader.
    let failure: string | undefined;
    try {
      for await (const chunk of stream) {
        await this.addParts([chunk]);
        const part = chunk as {
          type?: string;
          errorText?: string;
          error?: unknown;
        };
        if (part.type === "finish-step") {
          this.#stepEnds++;
          this.#progress?.();
        }
        if (part.type === "error" && this.metadata.format) {
          failure ??= part.errorText ?? errorToString(part.error);
        }
      }
    } catch (error) {
      // A provider can throw while responding to an abort. Join the durable
      // abort transition here, outside the active delta writer, before
      // preserving the provider error for the caller.
      await this.#abort(errorToString(error)).catch(() => {});
      throw error;
    } finally {
      this.#sourceDone = true;
      this.#progress?.();
    }
    this.#stopKeepAlive();
    // Abort cleanup owns the terminal component transition, so consumeStream
    // must wait for it instead of also trying to finish the stream.
    if (this.#endsInAbort()) {
      await this.#waitForAbortCleanup();
      return;
    }
    // EOF is the only point where every part has actually been handed over:
    // parts sit in the AI SDK's transform and tee pipeline until the iterator
    // yields them, so no earlier callback can observe them.
    try {
      await this.#flushPendingParts();
    } catch (error) {
      if (this.#endsInAbort()) {
        await this.#waitForAbortCleanup();
      }
      throw error;
    }
    if (this.#endsInAbort()) {
      await this.#waitForAbortCleanup();
      return;
    }
    if (!this.#finishHandledExternally) {
      if (failure === undefined) await this.finish();
      else await this.fail(failure);
    }
  }

  /**
   * Waits until `stepEnds` step ends have come through the source, writes
   * every part before them, and stops taking parts, for the caller to finish
   * the stream with its message save (issue #181). Resolves undefined if the
   * stream was aborted or never created.
   *
   * @deprecated Call {@link flushAndStopAccepting}, then finish the stream
   * with `streamId`.
   */
  public async handOver(stepEnds: number): Promise<string | undefined> {
    const signal = this.abortController.signal;
    while (this.#stepEnds < stepEnds && !this.#sourceDone && !signal.aborted) {
      await new Promise<void>((resolve) => (this.#progress = resolve));
    }
    this.#progress = undefined;
    this.#finishHandledExternally = true;
    await this.flushAndStopAccepting();
    // A stream aborted elsewhere is still named, so the save that hands it
    // over ends its reply as that abort left it.
    if (this.#endsInAbort() && !abortedElsewhere(this)) return undefined;
    await this.#creatingStreamIdPromise?.catch(() => {});
    return this.streamId;
  }

  /**
   * Drain everything currently buffered or in flight, so that after this
   * resolves no delta write is outstanding and no part waits for a delta.
   */
  async #flushPendingParts(): Promise<void> {
    while (!this.abortController.signal.aborted) {
      const inFlight = this.#ongoingWrite;
      await inFlight;
      // #sendDelta reassigns #ongoingWrite from its own tail, so a write can
      // still be live even though the buffer it drained is now empty.
      if (this.#ongoingWrite !== inFlight) {
        continue;
      }
      if (!this.#hasPendingParts) {
        break;
      }
      this.#startWrite();
    }
  }

  /**
   * For the `returnImmediately` path, where nothing awaits consumption and the
   * save has to happen inline (issue #265).
   *
   * Inherent window: parts still inside the AI SDK pipeline at this instant
   * never reach addParts, so they are never persisted as deltas (the
   * stream-level `finish` chunk among them). The message saved alongside this
   * transition is complete, and is authoritative once the stream is finished.
   *
   * Narrower race left open: a part admitted after the loop's last emptiness
   * check is buffered but not drained here, and the write it triggers at EOF
   * lands on a row the caller has since finished. `#sendDelta` tolerates that
   * refusal rather than aborting. Closing it means refusing admission for the
   * duration of the drain, which drops more of the tail than it saves.
   */
  public async flushAndStopAccepting(): Promise<void> {
    this.#stopKeepAlive();
    this.#cancelScheduledFlush();
    await this.#flushPendingParts();
    this.#stoppedAccepting = true;
  }

  /**
   * Get the stream ID, waiting for it to be created if necessary.
   * Useful for passing to addMessages for atomic finish.
   */
  public async getOrCreateStreamId(): Promise<string>;
  public async getOrCreateStreamId(options: {
    ifAborted: "returnUndefined";
  }): Promise<string | undefined>;
  public async getOrCreateStreamId(options?: {
    ifAborted?: "returnUndefined";
  }): Promise<string | undefined> {
    if (options?.ifAborted !== "returnUndefined") {
      return this.getStreamId();
    }
    if (this.abortController.signal.aborted) {
      await this.#abortPromise;
      return undefined;
    }
    const streamId = await this.getStreamId();
    if (this.abortController.signal.aborted) {
      await this.#abortPromise;
      return undefined;
    }
    return streamId;
  }

  // Writes run in the background and are only awaited later, if at all.
  // Observing each one when it starts keeps a failure from surfacing as an
  // unhandled rejection; whoever awaits #ongoingWrite still gets the error.
  #startWrite() {
    this.#ongoingWrite = this.#sendDelta();
    this.#ongoingWrite.catch(() => {});
  }

  async #sendDelta() {
    this.#cancelScheduledFlush();
    if (this.abortController.signal.aborted) {
      return;
    }
    let success: boolean;
    try {
      await this.getStreamId();
      const delta = await this.#createDelta();
      if (!delta) {
        return;
      }
      this.#latestWrite = Date.now();
      success = await sendToolJson(
        delta,
        (sent) => {
          if (this.metadata.format !== "UIMessageChunk") return sent;
          const parts = encodeToolJsonChunks(sent.parts as UIMessageChunk[]);
          return parts === sent.parts ? sent : { ...sent, parts };
        },
        (sent) => this.ctx.runMutation(this.component.streams.addDelta, sent),
      );
    } catch (e) {
      await this.#abortDelta(errorToString(e));
      return;
    }
    if (!success) {
      // A #sendDelta racing the inline save on the returnImmediately path
      // will get `success === false` because the stream row is already
      // "finished". That's a benign late-write miss, not a failure —
      // don't convert it into an abort. An abort writing its held parts
      // stops accepting too, but there a refusal means the row ended elsewhere.
      if (this.#stoppedAccepting && !this.#abortPromise) {
        return;
      }
      endedElsewhere.add(this);
      await this.#abortDelta(await this.#abortReason());
      return;
    }
    this.#keepAlive();
    // Now that we've sent the delta, check if we need to send another one.
    if (
      this.#hasPendingParts &&
      Date.now() - this.#latestWrite >= this.config.throttleMs
    ) {
      // We send again immediately with the accumulated deltas.
      this.#startWrite();
    } else {
      this.#ongoingWrite = undefined;
      // Whatever is still buffered has just lost its owner: this write is
      // over and no arrival is guaranteed to follow. Hand it to the timer.
      if (this.#hasPendingParts) {
        this.#scheduleFlush();
      }
    }
  }

  /** A stream aborted out of band ends the generation with that abort's reason. */
  async #abortReason() {
    const listed = await this.ctx
      .runQuery(this.component.streams.list, {
        threadId: this.metadata.threadId,
        startOrder: this.metadata.order,
        statuses: ["aborted"],
      })
      .catch(() => []);
    return (
      listed.find((s) => s.streamId === this.streamId)?.abortReason ??
      "async abort"
    );
  }

  async #createDelta(): Promise<
    | (StreamDelta & { fileRefs?: Array<{ url: string; fileId: string }> })
    | undefined
  > {
    if (!this.#hasPendingParts) {
      return undefined;
    }
    const start = this.#cursor;
    const pendingParts = this.#nextParts;
    this.#nextParts = [];
    const files = this.config.materialize
      ? await this.config.materialize(pendingParts)
      : { parts: pendingParts, fileRefs: [] };
    // `streams.addDelta` saves a delta as one document of at most 1 MiB, so a
    // tool result too large for it goes to file storage first.
    const outputs = await storeLargeStreamOutputs(
      this.ctx,
      this.component,
      files.parts,
      this.#assistantInline,
    );
    const materialized = {
      parts: outputs.parts,
      fileRefs: [...files.fileRefs, ...outputs.fileRefs],
    };
    // The delta takes parts until their size passes MAX_DELTA_BYTES, and the
    // rest wait in #readyParts for the next write.
    const ready = [...this.#readyParts, ...materialized.parts];
    let taken = 0;
    for (let bytes = 0; taken < ready.length; taken++) {
      bytes += convexValueSize(ready[taken]);
      if (taken > 0 && bytes > MAX_DELTA_BYTES) break;
    }
    this.#readyParts = ready.slice(taken);
    const end = start + taken;
    this.#cursor = end;
    const sent = ready.slice(0, taken);
    const parts = this.config.compress ? this.config.compress(sent) : sent;
    if (!this.streamId) {
      throw new Error("Creating a delta before the stream is created");
    }
    return {
      streamId: this.streamId,
      start,
      end,
      parts,
      ...(materialized.fileRefs.length > 0
        ? { fileRefs: materialized.fileRefs }
        : {}),
    };
  }

  public async finish() {
    this.#stopKeepAlive();
    this.#cancelScheduledFlush();
    if (this.#creatingStreamIdPromise) {
      this.streamId ??= await this.#creatingStreamIdPromise.catch(
        () => undefined,
      );
    }
    if (!this.streamId) {
      return;
    }
    try {
      await this.#flushPendingParts();
    } catch (error) {
      if (this.#endsInAbort()) {
        await this.#waitForAbortCleanup();
      }
      throw error;
    }
    if (this.#endsInAbort()) {
      await this.#waitForAbortCleanup();
      return;
    }
    await this.ctx.runMutation(this.component.streams.finish, {
      streamId: this.streamId,
    });
  }

  public async fail(reason: string) {
    await this.#abort(reason);
  }

  async #abortDelta(reason: string) {
    // Nothing is written after a failed write, even by an abort draining the
    // parts it holds: the failed range would be a gap in the stream.
    this.abortController.abort();
    let callbackFailure: { error: unknown } | undefined;
    try {
      await this.config.onAsyncAbort(reason);
    } catch (error) {
      callbackFailure = { error };
    }
    if (!this.#abortPromise) {
      try {
        await this.#abort(reason, false);
      } catch {
        // The stream timeout is the bounded cleanup fallback.
      }
    }
    if (callbackFailure) throw callbackFailure.error;
  }

  // The stream ends in an abort once one begins or a write fails. An abort
  // holding parts signals only after writing them, so the signal can't tell.
  #endsInAbort() {
    return (
      this.abortController.signal.aborted || this.#abortPromise !== undefined
    );
  }

  // Parts held for the next delta are written before the stream ends, unless
  // a failed write is what ends it.
  #abort(reason: string, waitForOngoingWrite = true): Promise<void> {
    if (!this.#abortPromise) {
      this.#stopKeepAlive();
      this.#cancelScheduledFlush();
      // A write in flight can leave parts in #readyParts: `#createDelta`
      // keeps the ones past a delta's size there. So the abort holds for it
      // as it does for parts already waiting, and writes them before it
      // signals.
      const held =
        waitForOngoingWrite &&
        (this.#hasPendingParts || this.#ongoingWrite !== undefined);
      if (held) this.#stoppedAccepting = true;
      else this.abortController.abort();
      this.#abortPromise = this.#abortCreatedStream(
        reason,
        waitForOngoingWrite,
        held,
      );
    }
    return this.#abortPromise;
  }

  async #waitForAbortCleanup() {
    let writeFailure: { error: unknown } | undefined;
    try {
      await this.#ongoingWrite;
    } catch (error) {
      writeFailure = { error };
    }
    try {
      await this.#abortPromise;
    } catch (error) {
      writeFailure ??= { error };
    }
    if (writeFailure) throw writeFailure.error;
  }

  async #abortCreatedStream(
    reason: string,
    waitForOngoingWrite: boolean,
    held: boolean,
  ) {
    let writeFailure: { error: unknown } | undefined;
    if (held) {
      try {
        await this.#flushPendingParts();
      } catch (error) {
        writeFailure = { error };
      }
      this.abortController.abort();
    }
    if (this.#creatingStreamIdPromise) {
      this.streamId ??= await this.#creatingStreamIdPromise;
    }
    if (!this.streamId) return;
    if (waitForOngoingWrite && !held) {
      try {
        await this.#ongoingWrite;
      } catch (error) {
        writeFailure = { error };
      }
    }
    let abortFailure: { error: unknown } | undefined;
    try {
      await this.ctx.runMutation(this.component.streams.fail, {
        streamId: this.streamId,
        reason,
      });
    } catch (error) {
      abortFailure = { error };
    }
    if (writeFailure) throw writeFailure.error;
    if (abortFailure) throw abortFailure.error;
  }
}

/**
 * The most bytes of parts one stream delta carries, as `convexValueSize`
 * counts them, which is how Convex sizes the delta's document. The part that
 * would pass this starts the next delta. A delta is over this only when its
 * first part alone is, and `storeLargeStreamOutputs` keeps a tool result's
 * part to the 512 KiB of `inlineBudget`, so a delta stays under 1 MiB.
 */
const MAX_DELTA_BYTES = 512 * 1024;

/**
 * Compressing parts when streaming to save bandwidth in deltas.
 */

export function compressUIMessageChunks(
  parts: UIMessageChunk[],
): UIMessageChunk[] {
  const compressed: UIMessageChunk[] = [];
  for (const part of parts) {
    const last = compressed.at(-1);
    if (part.type === "text-delta" || part.type === "reasoning-delta") {
      if (last?.type === part.type && part.id === last.id) {
        last.delta += part.delta;
      } else {
        compressed.push(part);
      }
    } else if (part.type === "tool-input-delta") {
      if (last?.type === part.type && part.toolCallId === last.toolCallId) {
        last.inputTextDelta += part.inputTextDelta;
      } else {
        compressed.push(part);
      }
    } else {
      compressed.push(part);
    }
  }
  return compressed;
}
