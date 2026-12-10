---
"@convex-dev/agent": patch
---

`agent.deleteMessageRange` deletes a range of large messages, such as big tool
results, a page at a time: each call deletes up to 64 messages or about 1 MiB
and returns `isDone: false` until the range is empty, so call it until `isDone`.
It used to fail with "Read too much data".
