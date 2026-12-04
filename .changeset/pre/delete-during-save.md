---
"@convex-dev/agent": patch
---

Deleting a thread or a user also deletes messages saved while it runs, aborts
every stream still streaming, including one started while it runs, instead of
deleting its deltas under its writer, and saving or starting a stream on a
deleted thread throws, even with a `userId` (#544).
