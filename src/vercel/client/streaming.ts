import { omitUndefined } from "../../shared.js";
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
import { MAX_STREAMED_STEP_RESULT_BYTES } from "../../streaming/valueSize.js";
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
    // By default, only streaming ones. "streaming" also includes a stopped
    // stream awaiting its reply's fill, reported as "aborted".
    includeStatuses?: ("streaming" | "finished" | "aborted")[];
  },
): Promise<SyncStreamsReturnValue | undefined> {
  if (!streamArgs) return undefined;
  if (streamArgs.kind === "list") {
    return {
      kind: "list",
      messages: await listStreams(
        ctx,
        component,
        omitUndefined({
          threadId,
          startOrder: streamArgs.startOrder,
          includeStatuses,
        }),
      ),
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
  return ctx.runQuery(
    component.streams.list,
    omitUndefined({
      threadId,
      startOrder,
      statuses: includeStatuses,
    }),
  );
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
    transforms.push(smoothStream(omitUndefined({ delayInMs: null, chunking })));
  }
  return transforms;
}

// The stream's row. A creation in flight is shared, so the row is created once.
type Row =
  | { kind: "none" }
  | { kind: "creating"; id: Promise<string> }
  | { kind: "created"; id: string };

// Only DeltaStreamer's #step changes the state. A `done` starts in a
// microtask, once the state that holds it is installed.
type StreamState =
  // Takes parts. `endedBy` says whether consumeStream ends the row at the end
  // of its source or leaves it to the caller's save (issue #181).
  | { kind: "open"; row: Row; endedBy: "streamer" | "caller" }
  // Still takes parts while the caller writes those it holds, before it ends
  // the row. No heartbeat: the row ends with the caller's save.
  | { kind: "handingOver"; row: Row }
  // Takes no more parts. The caller ends the row.
  | { kind: "handedOver"; row: Row }
  | { kind: "finishing"; row: Row; done: Promise<void> }
  | { kind: "finished"; row: Row }
  // Failed, still writing the parts it took before the failure.
  | { kind: "draining"; row: Row; done: Promise<void> }
  // Failed and writes nothing more. `elsewhere`: something else, like a stop,
  // ended the row and refused a delta.
  | { kind: "failed"; row: Row; elsewhere: boolean; done: Promise<void> };

type StreamEvent =
  | { type: "create" }
  | { type: "created"; id: string }
  | { type: "handOver" }
  | { type: "drain" }
  | { type: "stopAccepting" }
  | { type: "finish" }
  | { type: "finished" }
  | { type: "finishFailed" }
  | { type: "fail"; reason: string }
  | { type: "writeFailed"; reason: string; elsewhere: boolean }
  | { type: "drained" };

let endedElsewhere: (streamer: DeltaStreamer<any>) => boolean;

/** Something else, like a stop, ended the stream and refused its deltas. */
export function abortedElsewhere(streamer: DeltaStreamer<any>): boolean {
  return endedElsewhere(streamer);
}

/**
 * DeltaStreamer can be used to save a stream of "parts" by writing
 * batches of them in "deltas" to the database so clients can subscribe
 * (using the syncStreams utility and client hooks) and re-hydrate the stream.
 * You can optionally compress the parts, e.g. concatenating text deltas, to
 * optimize the data in transit.
 */
export class DeltaStreamer<T> {
  // Lets the module's abortedElsewhere read the private state.
  static {
    endedElsewhere = (streamer) =>
      streamer.#state.kind === "failed" && streamer.#state.elsewhere;
  }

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
  /** Aborted once the stream has failed and writes nothing more. */
  public abortController: AbortController;
  #state: StreamState;
  // Mutations can't use timers, and end long before a stream times out.
  readonly #heartbeats: boolean;
  #nextParts: T[] = [];
  // What the open step keeps inline of its tool results across its deltas.
  #stepResults = { bytes: MAX_STREAMED_STEP_RESULT_BYTES };
  #latestWrite: number = 0;
  #ongoingWrite: Promise<void> | undefined;
  #flushTimer: ReturnType<typeof setTimeout> | undefined;
  #keepAliveTimer: ReturnType<typeof setTimeout> | undefined;
  #cursor: number = 0;
  // How far consumeStream has read its source, for handOver.
  #stepEnds = 0;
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
    this.abortController = new AbortController();
    this.#heartbeats = "runAction" in ctx;
    this.#state = {
      kind: "open",
      row:
        config.streamId === undefined
          ? { kind: "none" }
          : { kind: "created", id: config.streamId },
      endedBy: config.finishHandledExternally === true ? "caller" : "streamer",
    };
    this.#keepAlive();
    if (config.abortSignal) {
      const signal = config.abortSignal;
      const abortFromSignal = () => {
        const reason = signal.reason
          ? errorToString(signal.reason)
          : "abortSignal";
        void this.fail(reason).catch(() => {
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

  #step(event: StreamEvent): void {
    const s = this.#state;
    let next: StreamState = s;
    switch (event.type) {
      case "create":
        if (
          s.row.kind === "none" &&
          (s.kind === "open" ||
            s.kind === "handingOver" ||
            s.kind === "handedOver")
        ) {
          const id = this.ctx
            .runMutation(
              this.component.streams.create,
              omitUndefined({
                ...this.metadata,
                toolResultRows: "perResult",
              }),
            )
            .then((id) => {
              this.#step({ type: "created", id });
              return id;
            });
          next = { ...s, row: { kind: "creating", id } };
        }
        break;
      case "created":
        if (s.row.kind === "creating") {
          next = { ...s, row: { kind: "created", id: event.id } };
        }
        break;
      case "handOver":
        if (s.kind === "open") next = { ...s, endedBy: "caller" };
        break;
      case "drain":
        if (s.kind === "open") next = { kind: "handingOver", row: s.row };
        break;
      case "stopAccepting":
        if (s.kind === "open" || s.kind === "handingOver") {
          next = { kind: "handedOver", row: s.row };
        }
        break;
      case "finish":
        if (
          s.kind === "open" ||
          s.kind === "handingOver" ||
          s.kind === "handedOver"
        ) {
          next =
            s.row.kind === "none"
              ? { kind: "finished", row: s.row }
              : {
                  kind: "finishing",
                  row: s.row,
                  done: Promise.resolve().then(() => this.#finishRow()),
                };
        }
        break;
      case "finished":
        if (s.kind === "finishing") next = { kind: "finished", row: s.row };
        break;
      case "finishFailed":
        // The row may still be streaming, so a later finish or fail retries.
        if (s.kind === "finishing") next = { kind: "handedOver", row: s.row };
        break;
      case "fail":
        if (
          s.kind === "open" ||
          s.kind === "handingOver" ||
          s.kind === "handedOver" ||
          s.kind === "finishing"
        ) {
          const done = Promise.resolve().then(() =>
            this.#failRow(event.reason, true),
          );
          // Parts held for the next delta are written before the row fails.
          next =
            this.#nextParts.length > 0
              ? { kind: "draining", row: s.row, done }
              : { kind: "failed", row: s.row, elsewhere: false, done };
        }
        break;
      case "writeFailed":
        // Nothing is written after a failed write, even by a failure draining
        // the parts it holds: the failed range would be a gap in the stream.
        if (s.kind === "draining") {
          next = { ...s, kind: "failed", elsewhere: event.elsewhere };
        } else if (s.kind === "failed") {
          next = { ...s, elsewhere: s.elsewhere || event.elsewhere };
        } else if (s.kind !== "finished") {
          next = {
            kind: "failed",
            row: s.row,
            elsewhere: event.elsewhere,
            done: Promise.resolve().then(() =>
              this.#failRow(event.reason, false),
            ),
          };
        }
        break;
      case "drained":
        if (s.kind === "draining") {
          next = { ...s, kind: "failed", elsewhere: false };
        }
        break;
    }
    if (next === s) return;
    this.#state = next;
    if (s.kind === "open" && next.kind !== "open") {
      if (this.#keepAliveTimer) clearTimeout(this.#keepAliveTimer);
      this.#cancelScheduledFlush();
      this.#progress?.();
    }
    if (next.kind === "failed") this.abortController.abort();
    if (event.type === "created") this.#keepAlive();
  }

  /** The stream's ID, once its row is created. */
  get streamId(): string | undefined {
    const row = this.#state.row;
    return row.kind === "created" ? row.id : undefined;
  }

  public async getStreamId(): Promise<string> {
    const s = this.#state;
    if (s.kind === "failed") {
      await s.done;
      throw new Error("Cannot create a stream after it has been aborted");
    }
    this.#step({ type: "create" });
    const row = this.#state.row;
    if (row.kind === "none") {
      throw new Error("Cannot create a stream after it has finished");
    }
    return row.kind === "created" ? row.id : await row.id;
  }

  public async addParts(parts: T[]) {
    const s = this.#state;
    if (s.kind !== "open" && s.kind !== "handingOver") {
      return;
    }
    // Buffer before awaiting: a part parked in stream creation would be
    // invisible to #flushPendingParts.
    this.#nextParts.push(...parts);
    const streamId = await this.getOrCreateStreamId({
      ifAborted: "returnUndefined",
    });
    const after = this.#state;
    if (
      streamId === undefined ||
      (after.kind !== "open" && after.kind !== "handingOver")
    ) {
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
        this.#nextParts.length === 0 ||
        this.#state.kind !== "open"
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
    const s = this.#state;
    if (!this.#heartbeats || s.kind !== "open" || s.row.kind !== "created") {
      return;
    }
    const streamId = s.row.id;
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
      await this.fail(errorToString(error)).catch(() => {});
      throw error;
    }
    // EOF is the only point where every part has actually been handed over:
    // parts sit in the AI SDK's transform and tee pipeline until the iterator
    // yields them, so no earlier callback can observe them.
    try {
      await this.#flushPendingParts();
    } catch (error) {
      await this.#waitForFailure();
      throw error;
    }
    const s = this.#state;
    if (s.kind === "open" && s.endedBy === "caller") {
      this.#step({ type: "stopAccepting" });
    } else if (s.kind === "open" && failure !== undefined) {
      await this.fail(failure);
    } else if (s.kind === "open" || s.kind === "finishing") {
      await this.finish();
    } else {
      // A failure or the caller ends the row, so consumeStream waits for a
      // failure instead of also trying to finish the stream.
      await this.#waitForFailure();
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
    this.#step({ type: "handOver" });
    while (this.#stepEnds < stepEnds && this.#state.kind === "open") {
      await new Promise<void>((resolve) => (this.#progress = resolve));
    }
    this.#progress = undefined;
    await this.flushAndStopAccepting();
    const s = this.#state;
    // A stream aborted elsewhere is still named, so the save that hands it
    // over ends its reply as that abort left it.
    if (s.kind === "draining" || (s.kind === "failed" && !s.elsewhere)) {
      return undefined;
    }
    if (s.row.kind === "creating") await s.row.id.catch(() => {});
    return this.streamId;
  }

  /**
   * Drain everything currently buffered or in flight, so that after this
   * resolves no delta write is outstanding and #nextParts is empty.
   */
  async #flushPendingParts(): Promise<void> {
    while (this.#state.kind !== "failed") {
      const inFlight = this.#ongoingWrite;
      await inFlight;
      // #sendDelta reassigns #ongoingWrite from its own tail, so a write can
      // still be live even though the buffer it drained is now empty.
      if (this.#ongoingWrite !== inFlight) {
        continue;
      }
      if (this.#nextParts.length === 0) {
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
    this.#step({ type: "drain" });
    await this.#flushPendingParts();
    this.#step({ type: "stopAccepting" });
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
    const before = this.#state;
    if (before.kind === "failed") {
      await before.done;
      return undefined;
    }
    const streamId = await this.getStreamId();
    const after = this.#state;
    if (after.kind === "failed") {
      await after.done;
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
    if (this.#state.kind === "failed") {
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
      await this.#writeFailed(errorToString(e), false);
      return;
    }
    if (!success) {
      // A #sendDelta racing the inline save on the returnImmediately path
      // will get `success === false` because the stream row is already
      // "finished". That's a benign late-write miss, not a failure.
      if (this.#state.kind === "handedOver") {
        return;
      }
      await this.#writeFailed(await this.#abortReason(), true);
      return;
    }
    this.#keepAlive();
    // Now that we've sent the delta, check if we need to send another one.
    if (
      this.#nextParts.length > 0 &&
      Date.now() - this.#latestWrite >= this.config.throttleMs
    ) {
      // We send again immediately with the accumulated deltas.
      this.#startWrite();
    } else {
      this.#ongoingWrite = undefined;
      // Whatever is still buffered has just lost its owner: this write is
      // over and no arrival is guaranteed to follow. Hand it to the timer.
      if (this.#nextParts.length > 0) {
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
    if (this.#nextParts.length === 0) {
      return undefined;
    }
    const start = this.#cursor;
    const pendingParts = this.#nextParts;
    const end = start + pendingParts.length;
    this.#cursor = end;
    this.#nextParts = [];
    const files = this.config.materialize
      ? await this.config.materialize(pendingParts)
      : { parts: pendingParts, fileRefs: [] };
    const outputs = await storeLargeStreamOutputs(
      this.ctx,
      this.component,
      files.parts,
      this.#stepResults,
    );
    const materialized = {
      parts: outputs.parts,
      fileRefs: [...files.fileRefs, ...outputs.fileRefs],
    };
    const parts = this.config.compress
      ? this.config.compress(materialized.parts)
      : materialized.parts;
    const streamId = this.streamId;
    if (streamId === undefined) {
      throw new Error("Creating a delta before the stream is created");
    }
    return {
      streamId,
      start,
      end,
      parts,
      ...(materialized.fileRefs.length > 0
        ? { fileRefs: materialized.fileRefs }
        : {}),
    };
  }

  public async finish(): Promise<void> {
    this.#step({ type: "finish" });
    const s = this.#state;
    if (s.kind === "finishing") {
      await s.done;
    } else {
      await this.#waitForFailure();
    }
  }

  public async fail(reason: string): Promise<void> {
    this.#step({ type: "fail", reason });
    const s = this.#state;
    if (s.kind === "draining" || s.kind === "failed") {
      await s.done;
    }
  }

  async #finishRow(): Promise<void> {
    const row = this.#state.row;
    if (row.kind === "creating") await row.id.catch(() => {});
    const streamId = this.streamId;
    if (streamId === undefined) {
      this.#step({ type: "finished" });
      return;
    }
    try {
      await this.#flushPendingParts();
    } catch (error) {
      await this.#waitForFailure();
      throw error;
    }
    if (this.#state.kind !== "finishing") {
      await this.#waitForFailure();
      return;
    }
    try {
      await this.ctx.runMutation(this.component.streams.finish, { streamId });
    } catch (error) {
      this.#step({ type: "finishFailed" });
      throw error;
    }
    this.#step({ type: "finished" });
  }

  async #writeFailed(reason: string, elsewhere: boolean) {
    const before = this.#state.kind;
    this.#step({ type: "writeFailed", reason, elsewhere });
    const after = this.#state;
    let callbackFailure: { error: unknown } | undefined;
    try {
      await this.config.onAsyncAbort(reason);
    } catch (error) {
      callbackFailure = { error };
    }
    if (
      after.kind === "failed" &&
      before !== "draining" &&
      before !== "failed"
    ) {
      // The stream timeout is the bounded cleanup fallback.
      await after.done.catch(() => {});
    }
    if (callbackFailure) throw callbackFailure.error;
  }

  // Resolves at once unless the stream is failing.
  async #waitForFailure() {
    const s = this.#state;
    if (s.kind !== "draining" && s.kind !== "failed") return;
    let failure: { error: unknown } | undefined;
    try {
      await this.#ongoingWrite;
    } catch (error) {
      failure = { error };
    }
    try {
      await s.done;
    } catch (error) {
      failure ??= { error };
    }
    if (failure) throw failure.error;
  }

  async #failRow(reason: string, waitForOngoingWrite: boolean) {
    let writeFailure: { error: unknown } | undefined;
    const held = this.#state.kind === "draining";
    if (held) {
      try {
        await this.#flushPendingParts();
      } catch (error) {
        writeFailure = { error };
      }
      this.#step({ type: "drained" });
    }
    const row = this.#state.row;
    if (row.kind === "creating") await row.id;
    const streamId = this.streamId;
    if (streamId === undefined) return;
    if (waitForOngoingWrite && !held) {
      try {
        await this.#ongoingWrite;
      } catch (error) {
        writeFailure = { error };
      }
    }
    let failFailure: { error: unknown } | undefined;
    try {
      await this.ctx.runMutation(this.component.streams.fail, {
        streamId,
        reason,
      });
    } catch (error) {
      failFailure = { error };
    }
    if (writeFailure) throw writeFailure.error;
    if (failFailure) throw failFailure.error;
  }
}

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
