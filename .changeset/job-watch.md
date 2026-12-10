---
"@convex-dev/agent": patch
---

A durable job that dies without throwing, as one out of memory does, is noticed
within a minute: a scheduled check reads the job's state 10, 30 and 60 seconds
after it was due to start, then each minute while it waits to start or runs.
Before, its turn stayed live until the reply's stream timed out 10 minutes
later, or until the thread's next send. A job the scheduler starts late is still
checked once it runs, and a job that returns without recording its return ends
its turn as `retryGeneration` would.
