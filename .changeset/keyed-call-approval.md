---
"@convex-dev/agent": patch
---

`retryGeneration` doesn't ask for approval of a call that had already taken its
`idempotencyKey`. Approved, the call ran again with another key, which made a
second payment. (#690)
