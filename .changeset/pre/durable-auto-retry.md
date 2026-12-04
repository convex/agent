---
"@convex-dev/agent": patch
---

A durable turn that fails transiently runs again by itself after 2 and then 10 seconds, at most four runs in all; `generateAction({ retryFailures: false })` opts out (#604).
