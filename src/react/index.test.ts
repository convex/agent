// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { afterEach, expect, test, vi } from "vitest";
import { useSmoothText, useStreamingText } from "./index.js";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

test("useStreamingText decodes characters split across chunks", async () => {
  const bytes = new TextEncoder().encode("héllo 😀");
  const chunks = [bytes.slice(0, 2), bytes.slice(2, 9), bytes.slice(9)];
  vi.stubGlobal("fetch", async () => {
    const body = new ReadableStream<Uint8Array>({
      start(controller) {
        chunks.forEach((chunk) => controller.enqueue(chunk));
        controller.close();
      },
    });
    return new Response(body);
  });
  const { result } = renderHook(() =>
    useStreamingText("https://example.com/stream", "thread"),
  );
  await act(() => result.current[1]("hi"));
  expect(result.current[0]).toEqual({
    text: "héllo 😀",
    loading: false,
    error: null,
  });
});

// A regenerated or retried reply keeps its message's key (thread, order,
// stepOrder), so the component showing it keeps its useSmoothText state.
test("useSmoothText shows a text replaced by a shorter one", async () => {
  const hook = renderHook(({ text }) => useSmoothText(text), {
    initialProps: { text: "Half an answer that was cut off" },
  });
  expect(hook.result.current[0]).toBe("Half an answer that was cut off");

  hook.rerender({ text: "Placed." });
  await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
  expect(hook.result.current[0]).toBe("Placed.");
});

test("useSmoothText never shows a replaced text while the new one streams", async () => {
  const hook = renderHook(
    ({ text }) => useSmoothText(text, { startStreaming: true }),
    { initialProps: { text: "The first reply, shown in full." } },
  );
  await act(() => new Promise((resolve) => setTimeout(resolve, 600)));
  expect(hook.result.current[0]).toBe("The first reply, shown in full.");

  hook.rerender({ text: "A new" });
  await act(() => new Promise((resolve) => setTimeout(resolve, 100)));
  const [shown] = hook.result.current;
  expect(shown).not.toBe("");
  expect("A new".startsWith(shown)).toBe(true);
});

test("useSmoothText shows a text that comes back after it was emptied", async () => {
  const hook = renderHook(({ text }) => useSmoothText(text), {
    initialProps: { text: "abcdef" },
  });
  hook.rerender({ text: "" });
  await act(() => new Promise((resolve) => setTimeout(resolve, 100)));
  expect(hook.result.current[0]).toBe("");

  hook.rerender({ text: "abcdef" });
  await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
  expect(hook.result.current[0]).toBe("abcdef");
});

test("useSmoothText streams a shorter replacement as it grows", async () => {
  const hook = renderHook(({ text }) => useSmoothText(text), {
    initialProps: { text: "Half an answer that was cut off" },
  });
  hook.rerender({ text: "Half" });
  await act(() => new Promise((resolve) => setTimeout(resolve, 100)));
  expect(hook.result.current[0]).toBe("Half");

  hook.rerender({ text: "Half an answer" });
  await act(() => new Promise((resolve) => setTimeout(resolve, 600)));
  expect(hook.result.current[0]).toBe("Half an answer");
});

test("useSmoothText shows a replacement that comes in the same millisecond as the last update", async () => {
  let now = 1_000;
  const clock = vi.spyOn(Date, "now").mockImplementation(() => now);
  const hook = renderHook(({ text }) => useSmoothText(text), {
    initialProps: { text: "Hello" },
  });
  now += 100;
  hook.rerender({ text: "Hello world" });
  hook.rerender({ text: "Goodbye" });
  clock.mockRestore();
  await act(() => new Promise((resolve) => setTimeout(resolve, 300)));
  expect(hook.result.current[0]).toBe("Goodbye");
});

test("useSmoothText never blanks a text cut back to a shorter one it still starts", () => {
  vi.useFakeTimers();
  const hook = renderHook(({ text }) => useSmoothText(text), {
    initialProps: { text: "Hello" },
  });
  act(() => vi.advanceTimersByTime(100));
  hook.rerender({ text: "Hello world, and a long reply after it" });
  act(() => vi.advanceTimersByTime(20));
  hook.rerender({ text: "Hello world, and a long" });
  const shown: string[] = [];
  for (let frame = 0; frame < 20; frame++) {
    act(() => vi.advanceTimersByTime(50));
    shown.push(hook.result.current[0]);
  }
  expect(shown).not.toContain("");
  expect(shown.at(-1)).toBe("Hello world, and a long");
});

test("useSmoothText keeps streaming forward after the clock steps back", () => {
  vi.useFakeTimers({ now: 1_000 });
  const hook = renderHook(({ text }) => useSmoothText(text), {
    initialProps: { text: "Hello" },
  });
  vi.setSystemTime(1_100);
  hook.rerender({ text: "Hello world" });
  vi.setSystemTime(1_099);
  const full = `Hello world ${"x".repeat(600)}`;
  hook.rerender({ text: full });
  const shown = [hook.result.current[0]];
  for (let frame = 0; frame < 200; frame++) {
    act(() => vi.advanceTimersByTime(50));
    shown.push(hook.result.current[0]);
  }
  for (let i = 1; i < shown.length; i++) {
    expect(shown[i].length).toBeGreaterThanOrEqual(shown[i - 1].length);
  }
  expect(shown.at(-1)).toBe(full);
});
