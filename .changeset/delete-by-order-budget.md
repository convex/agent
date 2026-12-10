---
"@convex-dev/agent": patch
---

`deleteMessageRange` (`messages.deleteByOrder`) deletes an order of large
messages, such as many big tool results, a page at a time. Each call reads up to
64 messages or about 1 MiB of them, whichever comes first, and returns
`isDone: false` until the range is empty. It used to read 64 whole messages and
fail with "Read too much data".
