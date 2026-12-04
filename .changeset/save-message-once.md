---
"@convex-dev/agent": patch
---

`saveMessage` and `saveMessages` take an `idempotencyKey`, like a webhook's
event ID. Saving again in the thread with the same key adds no message and
starts no reply.
