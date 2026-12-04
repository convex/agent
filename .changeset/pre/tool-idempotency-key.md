---
"@convex-dev/agent": patch
---

A tool's `execute` gets `idempotencyKey()` to pass to an API like Stripe: a durable turn's retry runs the same call with the same key (#603).
