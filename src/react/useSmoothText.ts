import { useEffect, useRef, useState } from "react";

const FPS = 20;
const MS_PER_FRAME = 1000 / FPS;
const INITIAL_CHARS_PER_SEC = 128;

export type SmoothTextOptions = {
  /**
   * The number of characters to display per second.
   */
  charsPerSec?: number;
  /**
   * Whether to initially start streaming.
   * If this later turns to false, it'll continue streaming.
   * This will start streaming the first value it sees.
   */
  startStreaming?: boolean;
};
/**
 * A hook that smoothly displays text as it is streamed.
 *
 * @param text The text to display. Pass in the full text each time.
 * @param charsPerSec The number of characters to display per second.
 * @returns A tuple of the visible text and the state of the smooth text,
 * including the current cursor position and whether it's still streaming.
 * This allows you to decide if it's too far behind and you want to adjust
 * the charsPerSec or just prefer the full text.
 */
export function useSmoothText(
  text: string,
  {
    charsPerSec = INITIAL_CHARS_PER_SEC,
    startStreaming = false,
  }: SmoothTextOptions = {},
): [string, { cursor: number; isStreaming: boolean }] {
  const [visibleText, setVisibleText] = useState(startStreaming ? "" : text);
  const [mountedAt] = useState(() => Date.now());
  const smoothState = useRef<SmoothState>({
    text,
    cursor: visibleText.length,
    tick: mountedAt,
    measuredAt: mountedAt,
    measuredLength: text.length,
    charsPerMs: charsPerSec / 1000,
    initial: true,
  });

  // visibleText is the first cursor characters of the text it was cut from.
  // Of a text that no longer extends it, like a regenerated reply's under the
  // same key, only what the two share shows, and the rest streams in.
  const shown = text.slice(0, sharedLength(text, visibleText));
  const cursor = shown.length;
  const isStreaming = cursor < text.length;

  useEffect(() => {
    const state = smoothState.current;
    function show(length: number) {
      state.cursor = Math.min(Math.max(length, 0), text.length);
      setVisibleText(text.slice(0, state.cursor));
    }
    const now = Date.now();
    const change = classifyChange(state, text, now);
    state.text = text;
    switch (change.kind) {
      case "unchanged":
      case "carried":
        break;
      case "grew":
        measureGrowth(state, change, now);
        break;
      case "shrank":
        state.measuredAt = now;
        state.measuredLength = text.length;
        show(state.cursor);
        break;
      case "replaced":
        state.measuredAt = now;
        state.measuredLength = text.length;
        show(Math.min(state.cursor, change.shared));
        break;
    }
    if (!isStreaming) {
      return;
    }
    state.tick = Math.max(state.tick, now - MS_PER_FRAME);

    function update() {
      const elapsed = Date.now() - state.tick;
      const chars = Math.min(
        Math.floor(elapsed * state.charsPerMs),
        text.length - state.cursor,
      );
      state.tick += chars / state.charsPerMs;
      show(state.cursor + chars);
    }
    update();
    const interval = setInterval(update, MS_PER_FRAME);
    return () => clearInterval(interval);
  }, [text, isStreaming, charsPerSec]);

  return [shown, { cursor, isStreaming }];
}

type SmoothState = {
  /** The text the cursor indexes into. */
  text: string;
  /** How much of text shows: always within [0, text.length]. */
  cursor: number;
  /** Up to when the shown characters have been paid for at charsPerMs. */
  tick: number;
  /** When the rate was last measured, and the text's length then. */
  measuredAt: number;
  measuredLength: number;
  /** The rate the text grows at: never negative. */
  charsPerMs: number;
  initial: boolean;
};

/**
 * How the text changed since the last render. Growth is the only change that
 * measures a rate, and only over characters gained in time that has passed
 * since the last measurement. Growth with no time passed, as within one
 * millisecond or after the clock stepped back, is carried: its characters
 * count toward the next measurement. A shrink or replacement pulls the cursor
 * back to what the new text shares with the shown text, keeps the rate, and
 * restarts its measurement at the new text's length.
 */
type TextChange =
  | { kind: "unchanged" }
  | { kind: "grew"; chars: number; elapsed: number }
  | { kind: "carried" }
  | { kind: "shrank" }
  | { kind: "replaced"; shared: number };

function classifyChange(
  state: SmoothState,
  text: string,
  now: number,
): TextChange {
  const previous = state.text;
  if (text === previous) return { kind: "unchanged" };
  if (text.startsWith(previous)) {
    const chars = text.length - state.measuredLength;
    const elapsed = now - state.measuredAt;
    return chars > 0 && elapsed > 0
      ? { kind: "grew", chars, elapsed }
      : { kind: "carried" };
  }
  if (previous.startsWith(text)) return { kind: "shrank" };
  return { kind: "replaced", shared: sharedLength(text, previous) };
}

function measureGrowth(
  state: SmoothState,
  { chars, elapsed }: Extract<TextChange, { kind: "grew" }>,
  now: number,
) {
  const latestCharsPerMs = chars / elapsed;
  // Is the rate increasing?
  const rateError = latestCharsPerMs - state.charsPerMs;
  // Is our visible text falling behind what it could show?
  const lagRate = (state.measuredLength - state.cursor) / elapsed;
  const charsPerMs =
    latestCharsPerMs +
    (state.initial ? 0 : Math.max(0, (rateError + lagRate) / 2));
  state.initial = false;
  // Smooth out the rate by weighting it with the previous value.
  state.charsPerMs = Math.min(
    (2 * charsPerMs + state.charsPerMs) / 3,
    state.charsPerMs * 2,
  );
  state.measuredAt = now;
  state.measuredLength += chars;
}

function sharedLength(a: string, b: string) {
  let length = 0;
  while (length < a.length && a[length] === b[length]) length++;
  return length;
}
