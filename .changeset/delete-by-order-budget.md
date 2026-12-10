---
"@convex-dev/agent": patch
---

`deleteMessageRange` (`messages.deleteByOrder`) deletes an order of large
messages, such as many big tool results, a page at a time. Each call reads at
most 1 MiB or 64 messages and returns `isDone: false` until the range is
empty, where it used to read 64 whole messages and fail with "Read too much
data".
