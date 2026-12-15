import { omitUndefined } from "../shared.js";
import {
  parsePartialJson,
  type UIDataTypes,
  type UIMessageChunk,
  type UITools,
} from "ai";
import { type UIMessage } from "./UIMessages.js";
import { joinText, sorted } from "../shared.js";
import {
  collectContiguousStreamParts,
  createPersistedUIMessageChunkState,
  reducePersistedUIMessageChunks,
  setParsedToolInput,
  toolInputText,
  type PersistedUIMessageChunkState,
  type PersistedUIMessagePart,
} from "../streaming/persistedUIMessageChunks.js";
import {
  type MessageStatus,
  type StreamDelta,
  type StreamMessage,
} from "../validators.js";

export function blankUIMessage<METADATA = unknown>(
  streamMessage: StreamMessage & { metadata?: METADATA },
  threadId: string,
): UIMessage<METADATA> {
  return omitUndefined({
    id: `stream:${streamMessage.streamId}`,
    key: `${threadId}-${streamMessage.order}-${streamMessage.stepOrder}`,
    order: streamMessage.order,
    stepOrder: streamMessage.stepOrder,
    status: statusFromStreamStatus(streamMessage.status),
    agentName: streamMessage.agentName,
    text: "",
    _creationTime: Date.now(),
    role: "assistant",
    parts: [],
    ...(streamMessage.metadata ? { metadata: streamMessage.metadata } : {}),
  });
}

export function statusFromStreamStatus(
  status: StreamMessage["status"],
): MessageStatus | "streaming" {
  switch (status) {
    case "streaming":
      return "streaming";
    case "finished":
      return "success";
    case "aborted":
      return "failed";
    default:
      return "pending";
  }
}

/** The stream state a UIMessage can't hold between batches. */
export type IncrementalStreamState = PersistedUIMessageChunkState;

export function emptyIncrementalStreamState(): IncrementalStreamState {
  return createPersistedUIMessageChunkState();
}

/**
 * Apply a batch of new UIMessageChunks to an existing UIMessage without
 * replaying prior chunks, as the AI SDK's readUIMessageStream would.
 */
export async function applyUIMessageChunksIncremental<
  METADATA = unknown,
  DATA_PARTS extends UIDataTypes = UIDataTypes,
  TOOLS extends UITools = UITools,
>(
  uiMessage: UIMessage<METADATA, DATA_PARTS, TOOLS>,
  newParts: UIMessageChunk[],
  prev: IncrementalStreamState,
): Promise<{
  message: UIMessage<METADATA, DATA_PARTS, TOOLS>;
  streamState: IncrementalStreamState;
}> {
  let state: IncrementalStreamState = omitUndefined({
    ...prev,
    parts: uiMessage.parts as PersistedUIMessagePart[],
    metadata: uiMessage.metadata,
  });
  let chunks = newParts;
  const touchedToolCallIds = new Set<string>();
  for (;;) {
    const reduced = reducePersistedUIMessageChunks(state, chunks);
    state = reduced.state;
    reduced.touchedToolCallIds.forEach((id) => touchedToolCallIds.add(id));
    if (!reduced.stop) break;
    console.warn(
      `applyUIMessageChunksIncremental: skipping chunk: ${reduced.stop.reason}`,
    );
    chunks = chunks.slice(reduced.stop.index + 1);
  }
  for (const toolCallId of touchedToolCallIds) {
    const { value } = await parsePartialJson(toolInputText(state, toolCallId));
    setParsedToolInput(state, toolCallId, value);
  }
  const parts = state.parts as UIMessage<METADATA, DATA_PARTS, TOOLS>["parts"];
  return {
    message: {
      ...uiMessage,
      parts,
      ...(state.metadata === undefined
        ? {}
        : { metadata: state.metadata as METADATA }),
      text: joinText(parts),
    },
    streamState: state,
  };
}

export async function deriveUIMessagesFromDeltas(
  threadId: string,
  streamMessages: StreamMessage[],
  allDeltas: StreamDelta[],
): Promise<UIMessage[]> {
  const messages: UIMessage[] = [];
  for (const streamMessage of streamMessages) {
    if (streamMessage.format !== "UIMessageChunk") {
      throw new Error(
        `deriveUIMessagesFromDeltas: unsupported stream format "${streamMessage.format ?? "text"}" for stream ${streamMessage.streamId}`,
      );
    }
    const deltas = allDeltas.filter(
      (d) => d.streamId === streamMessage.streamId,
    );
    const { parts, cursor } = collectContiguousStreamParts<UIMessageChunk>(
      deltas,
      0,
    );
    if (deltas.some((d) => d.start > cursor)) {
      console.warn(
        `deriveUIMessagesFromDeltas: stream ${streamMessage.streamId} has a gap at ${cursor}, so its message ends there`,
      );
    }
    const { message: uiMessage } = await applyUIMessageChunksIncremental(
      blankUIMessage(streamMessage, threadId),
      parts,
      emptyIncrementalStreamState(),
    );
    messages.push(uiMessage);
  }
  return sorted(messages);
}
