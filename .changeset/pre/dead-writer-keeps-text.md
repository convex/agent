---
"@convex-dev/agent": patch
---

A reply ended for a writer that is gone keeps the text it streamed when its step
also streamed a tool result, and keeps that result unless a retry's rows follow
it.
