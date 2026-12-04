---
"@convex-dev/agent": patch
---

A tool's `execute` gets `idempotencyKey()`, to pass to an API like Stripe. A
retry of a durable generation runs the same call again with the same key.
