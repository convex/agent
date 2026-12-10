---
"@convex-dev/agent": patch
---

`generateObject` and a `save` from `agent.start` now reject when the
generation was already stopped, by its `abortSignal` or by another generation
at the same prompt that failed its reply, as `generateText` and `streamText`
do. Before, they resolved with the output while the thread showed that reply
as failed. The output's usage is still reported. The deprecated `streamObject`
still resolves its `object` in this case, because the AI SDK ignores errors
thrown from `onFinish`, but the thread shows the reply as failed.
