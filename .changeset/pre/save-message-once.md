---
"@convex-dev/agent": patch
---

`saveMessage` and `saveMessages` take an `idempotencyKey`: a repeat save by the
same user in the thread adds no message and starts no reply. Both now also
return `repeated`, true when the save was a repeat. A function that returns
their result under a strict `returns` validator needs `repeated: v.boolean()` in
it.
