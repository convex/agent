---
"@convex-dev/agent": patch
---

A durable job that returns with its step still open ends its turn failed, for `retryGeneration`, not answered; a job that crashed with no stream left to time out, before its reply began or after its generation ended, is noticed at the thread's next send.
