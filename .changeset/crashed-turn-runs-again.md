---
"@convex-dev/agent": patch
---

A durable turn whose job crashed runs again by itself when its reply's stream times out, unless the job set `retryFailures: false` or the crash came after an `execute` tool started, an approved one included: those wait for `retryGeneration`.
