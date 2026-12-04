---
"@convex-dev/agent": patch
---

Durable turns retry failures automatically (#604):

- A turn whose generation failed, or whose job threw before it began, runs again
  after 2 seconds, then 10. A reply it left shows as failed until then.
- Not automatically: a `ConvexError`, a step cut off after an `execute` tool
  started, a crash, or any failure of a
  `generateAction({ retryFailures: false })`.
- A turn runs again at most four times, automatic retries included, and the
  delays count `retryGeneration`'s runs too. `retryGeneration` during the delay
  runs the waiting retry at once.
- `generations.returned` takes `failure`, and failure kinds gain `"transient"`.
