"use client";
import {
  type BetterOmit,
  type ErrorMessage,
  type Expand,
} from "convex-helpers";
import {
  type PaginatedQueryArgs,
  type UsePaginatedQueryResult,
} from "convex/react";
import type {
  FunctionArgs,
  FunctionReference,
  PaginationOptions,
  PaginationResult,
} from "convex/server";
import { useMemo } from "react";
import type { SyncStreamsReturnValue } from "../client/types.js";
import type { StreamArgs } from "../../validators.js";
import type { StreamQuery } from "./types.js";
import {
  type UIMessage,
  type UIStatus,
  combineUIMessages,
  decodeUIMessageToolJson,
} from "../UIMessages.js";
import { sorted } from "../../shared.js";
import { useStreamingUIMessages } from "./useStreamingUIMessages.js";
import { resolveStreams, usePaginatedOrders } from "./assemble.js";

export type UIMessageLike = {
  order: number;
  stepOrder: number;
  status: UIStatus;
  parts: UIMessage["parts"];
  role: UIMessage["role"];
};

export type UIMessagesQuery<
  Args = unknown,
  M extends UIMessageLike = UIMessageLike,
> = FunctionReference<
  "query",
  "public",
  {
    threadId: string;
    paginationOpts: PaginationOptions;
    /**
     * If { stream: true } is passed, it will also query for stream deltas.
     * In order for this to work, the query must take as an argument streamArgs.
     */
    streamArgs?: StreamArgs;
  } & Args,
  PaginationResult<M> & { streams?: SyncStreamsReturnValue }
>;

export type UIMessagesQueryArgs<
  Query extends UIMessagesQuery<unknown, UIMessageLike>,
> =
  Query extends UIMessagesQuery<unknown, UIMessageLike>
    ? Expand<BetterOmit<FunctionArgs<Query>, "paginationOpts" | "streamArgs">>
    : never;

export type UIMessagesQueryResult<
  Query extends UIMessagesQuery<unknown, UIMessageLike>,
> = Query extends UIMessagesQuery<unknown, infer M> ? M : never;

/**
 * A hook that fetches UIMessages from a thread.
 *
 * It's similar to useThreadMessages, for endpoints that return UIMessages.
 * The streaming messages are materialized as UIMessages. The rest are passed
 * through from the query.
 *
 * This hook is a wrapper around `usePaginatedQuery` and `useStreamingUIMessages`.
 * It will fetch both full messages and streaming messages, and merge them together.
 *
 * The query must take as arguments `{ threadId, paginationOpts }` and return a
 * pagination result of objects similar to UIMessage:
 *
 * For streaming, it should look like this:
 * ```ts
 * export const listThreadMessages = query({
 *   args: {
 *     threadId: v.string(),
 *     paginationOpts: paginationOptsValidator,
 *     streamArgs: vStreamArgs,
 *     ... other arguments you want
 *   },
 *   returns: vStreamUIMessagesReturnValue,
 *   handler: async (ctx, args) => {
 *     // await authorizeThreadAccess(ctx, threadId);
 *     // NOTE: listUIMessages returns UIMessages, not MessageDocs.
 *     const paginated = await listUIMessages(ctx, components.agent, args);
 *     const streams = await syncStreams(ctx, components.agent, args);
 *     // Here you could filter out / modify the documents & stream deltas.
 *     return { ...paginated, streams };
 *   },
 * });
 * ```
 *
 * Then the hook can be used like this:
 * ```ts
 * const { results, status, loadMore } = useUIMessages(
 *   api.myModule.listThreadMessages,
 *   { threadId },
 *   { initialNumItems: 10, stream: true }
 * );
 * ```
 *
 * @param query The query to use to fetch messages.
 * It must take as arguments `{ threadId, paginationOpts }` and return a
 * pagination result of objects similar to UIMessage:
 * Required fields: (role, parts, status, order, stepOrder).
 * To support streaming, it must also take in `streamArgs: vStreamArgs` and
 * return a `streams` object returned from `syncStreams`.
 * @param args The arguments to pass to the query other than `paginationOpts`
 * and `streamArgs`. So `{ threadId }` at minimum, plus any other arguments that
 * you want to pass to the query.
 * @param options The options for the query. Similar to usePaginatedQuery.
 * To enable streaming, pass `stream: true`.
 * @returns The messages. If stream is true, it will return a list of messages
 *   that includes both full messages and streaming messages.
 *   The streaming messages are materialized as UIMessages. The rest are passed
 *   through from the query.
 */
export function useUIMessages<Query extends UIMessagesQuery<any, any>>(
  query: Query,
  args: UIMessagesQueryArgs<Query> | "skip",
  options: {
    initialNumItems: number;
    stream?: Query extends StreamQuery
      ? boolean
      : ErrorMessage<"To enable streaming, your query must take in streamArgs: vStreamArgs and return a streams object returned from syncStreams. See docs.">;
    skipStreamIds?: string[];
  },
): UsePaginatedQueryResult<UIMessagesQueryResult<Query>> {
  // These are full messages
  const paginated = usePaginatedOrders(
    query,
    args as PaginatedQueryArgs<Query> | "skip",
    { initialNumItems: options.initialNumItems },
  );

  const startOrder = paginated.results.length
    ? Math.min(...paginated.results.map((m) => m.order))
    : 0;
  // These are streaming messages that will not include full messages.
  const streamMessages = useStreamingUIMessages(
    query as StreamQuery<UIMessagesQueryArgs<Query>>,
    !options.stream ||
      args === "skip" ||
      paginated.status === "LoadingFirstPage"
      ? "skip"
      : ({ ...args, paginationOpts: { cursor: null, numItems: 0 } } as any),
    { startOrder, skipStreamIds: options.skipStreamIds },
  );

  const results = useMemo(
    () => mergeUIMessages(paginated.results, streamMessages ?? []),
    [paginated.results, streamMessages],
  );

  return { ...paginated, results } as UIMessagesQueryResult<Query>;
}

export function mergeUIMessages<M extends UIMessageLike & { id: string }>(
  messages: M[],
  streamMessages: M[],
): M[] {
  const saved = messages.map(decodeUIMessageToolJson);
  const { rows, streams } = resolveStreams(
    saved,
    streamMessages
      .filter((m) => m.status !== "success" || !savedInto(saved, m))
      .map((m) => ({
        id: m.id,
        order: m.order,
        stepOrder: m.stepOrder,
        live: m.status === "streaming",
        value: m,
      })),
  );
  // Messages may have been split by pagination. Re-combine them here.
  return combineUIMessages(
    sorted([...rows, ...streams]) as unknown as UIMessage[],
  ) as unknown as M[];
}

// A finished stream was saved into the message holding its order's rows up to
// its start when that message ends with the parts the stream shows. A message
// keeps only its first row's stepOrder, so its parts are what says it holds a
// later generation's steps. An aborted stream's failure isn't in its parts.
function savedInto(messages: UIMessageLike[], stream: UIMessageLike) {
  let holder: UIMessageLike | undefined;
  for (const m of messages) {
    if (
      m.order === stream.order &&
      m.stepOrder <= stream.stepOrder &&
      (!holder || m.stepOrder > holder.stepOrder)
    ) {
      holder = m;
    }
  }
  if (holder?.role !== "assistant") return false;
  const streamed = identities(stream);
  const held = identities(holder);
  return (
    streamed.length > 0 &&
    streamed.length <= held.length &&
    streamed.every((id, i) => id === held[held.length - streamed.length + i])
  );
}

// What each part shows, which a finished stream's must match.
function identities(message: UIMessageLike) {
  return message.parts.flatMap((part) =>
    part.type === "step-start"
      ? []
      : [
          JSON.stringify(
            "text" in part || "toolCallId" in part
              ? shownFields.map((field) => part[field as keyof typeof part])
              : part,
          ),
        ],
  );
}

const shownFields: string[] = [
  "type",
  "text",
  "toolCallId",
  "state",
  "input",
  "output",
  "errorText",
];
