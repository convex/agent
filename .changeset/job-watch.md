---
"@convex-dev/agent": patch
---

A durable job that dies without recording its return, such as one that runs out
of memory, is noticed within about a minute by a scheduled check of the job, at
the thread's next send with `generate`, or when its reply's stream times out.
Its turn then runs again by itself while it has automatic retries left, unless
the job set `retryFailures: false` or the crash came after an `execute` tool in
the unfinished step started; those wait for `retryGeneration`. A job that
returns with its step still open ends the turn failed.
