"use client";

import type { StreamQuery, StreamQueryArgs } from "./types.js";
import type { SyncStreamsReturnValue } from "../client/types.js";
import type { FunctionArgs } from "convex/server";
import type {
  MessageStatus,
  StreamArgs,
  StreamDelta,
  StreamMessage,
} from "../../validators.js";
import { sorted } from "../../shared.js";
import { useQuery } from "convex/react";
import { useMemo, useState } from "react";
import { assert } from "convex-helpers";

type StreamFilter = {
  startOrder?: number;
  skipStreamIds?: string[];
  /** The statuses of the messages the query lists. All by default. */
  statuses?: MessageStatus[];
};

/**
 * What one thread's streams have received. The shown streams are derived from
 * it on every render, so a filter change can't leave them stale.
 */
type Received = {
  threadId: string | undefined;
  startOrder: number;
  /** The latest listing of the thread's streams. */
  listed: StreamMessage[] | undefined;
  /**
   * The deltas of each listed stream, contiguous from its first. A stream's
   * cursor is its last delta's end, so cursor and deltas can't disagree.
   */
  deltas: Record<string, StreamDelta[]>;
};

export function useDeltaStreams<
  Query extends StreamQuery<any> = StreamQuery<object>,
>(
  query: Query,
  args: StreamQueryArgs<Query> | "skip",
  options?: StreamFilter,
): { streamMessage: StreamMessage; deltas: StreamDelta[] }[] | undefined {
  const threadIdArg = args === "skip" ? undefined : args.threadId;
  const [state, setState] = useState<Received>(() => ({
    threadId: threadIdArg,
    startOrder: options?.startOrder ?? 0,
    listed: undefined,
    deltas: {},
  }));
  // Computed from the previous render's state and committed at the end via a
  // render-phase update, so everything below sees this render's values.
  const current: Received =
    args !== "skip" && state.threadId !== args.threadId
      ? {
          threadId: args.threadId,
          startOrder: options?.startOrder ?? 0,
          listed: undefined,
          deltas: {},
        }
      : state;
  const startOrder =
    Object.keys(current.deltas).length ||
    (options?.startOrder && options.startOrder < current.startOrder)
      ? options?.startOrder
        ? // round down to the nearest 10 for some cache benefits
          options.startOrder - (options.startOrder % 10)
        : 0
      : current.startOrder;

  const streamList = useQuery(
    query,
    args === "skip"
      ? args
      : ({
          ...args,
          streamArgs: { kind: "list", startOrder } as StreamArgs,
        } as FunctionArgs<Query>),
  ) as
    | { streams: Extract<SyncStreamsReturnValue, { kind: "list" }> }
    | undefined;
  const listed = streamList?.streams.messages ?? current.listed;

  const filter = JSON.stringify({
    startOrder: options?.startOrder,
    skipStreamIds: options?.skipStreamIds,
    statuses: options?.statuses,
  });
  const shown = useMemo(
    () => listed && shownStreams(listed, JSON.parse(filter) as StreamFilter),
    [listed, filter],
  );

  const cursorQuery = useQuery(
    query,
    args === "skip" || !shown?.length
      ? ("skip" as const)
      : ({
          ...args,
          streamArgs: {
            kind: "deltas",
            cursors: shown.map(({ streamId }) => ({
              streamId,
              cursor: current.deltas[streamId]?.at(-1)?.end ?? 0,
            })),
          } as StreamArgs,
        } as FunctionArgs<Query>),
  ) as
    | { streams: Extract<SyncStreamsReturnValue, { kind: "deltas" }> }
    | undefined;
  const deltas = listed
    ? receiveDeltas(current.deltas, listed, cursorQuery?.streams.deltas ?? [])
    : current.deltas;

  const { threadId } = current;
  if (
    threadId !== state.threadId ||
    startOrder !== state.startOrder ||
    listed !== state.listed ||
    deltas !== state.deltas
  ) {
    setState({ threadId, startOrder, listed, deltas });
  }
  const skip = args === "skip";
  return useMemo(
    () =>
      skip
        ? undefined
        : shown?.map((streamMessage) => ({
            streamMessage,
            deltas: deltas[streamMessage.streamId] ?? [],
          })),
    [skip, shown, deltas],
  );
}

/**
 * The listed streams to show. A saved stream shows as the messages its save
 * wrote, when the query lists them.
 */
function shownStreams(
  listed: StreamMessage[],
  { startOrder, skipStreamIds, statuses }: StreamFilter,
): StreamMessage[] {
  return sorted(
    listed.filter(
      ({ streamId, order, saved }) =>
        !(saved && (statuses?.includes(saved.status) ?? true)) &&
        !skipStreamIds?.includes(streamId) &&
        (!startOrder || order >= startOrder),
    ),
  );
}

/**
 * The received deltas of the listed streams, with the new ones appended. A
 * delta already received is skipped; one past a stream's cursor is a gap.
 * Returns `received` itself when nothing changed.
 */
function receiveDeltas(
  received: Record<string, StreamDelta[]>,
  listed: StreamMessage[],
  newDeltas: StreamDelta[],
): Record<string, StreamDelta[]> {
  const listedIds = new Set(listed.map(({ streamId }) => streamId));
  let next = Object.keys(received).every((id) => listedIds.has(id))
    ? received
    : Object.fromEntries(
        Object.entries(received).filter(([id]) => listedIds.has(id)),
      );
  const appended = new Set<string>();
  for (const delta of newDeltas) {
    const { streamId } = delta;
    if (!listedIds.has(streamId)) continue;
    const cursor = next[streamId]?.at(-1)?.end;
    if (cursor !== undefined && delta.start < cursor) continue;
    assert(
      cursor === undefined || delta.start === cursor,
      `Gap found in deltas for ${streamId} jumping to ${delta.start} from ${cursor}`,
    );
    if (next === received) next = { ...received };
    if (!appended.has(streamId)) {
      next[streamId] = [...(next[streamId] ?? [])];
      appended.add(streamId);
    }
    next[streamId].push(delta);
  }
  return next;
}
