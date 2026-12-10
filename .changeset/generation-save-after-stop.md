---
"@convex-dev/agent": patch
---

`generateObject`, `streamObject` and a `save` from `agent.start` now reject
when the generation was already stopped, by its `abortSignal` or by another
generation at the same prompt that failed its reply, as `generateText` and
`streamText` do. Before, they resolved with the object while the thread showed
that reply as failed. The output's usage is still reported.
