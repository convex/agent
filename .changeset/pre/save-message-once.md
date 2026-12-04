---
"@convex-dev/agent": patch
---

`saveMessage` and `saveMessages` take an `idempotencyKey`: a repeat save by the
same user in the thread adds no message and starts no reply.
