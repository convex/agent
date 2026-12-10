---
"@convex-dev/agent": patch
---

`cloneThread` copies each source message once: running it again into the same
thread no longer duplicates messages, and `insertAtOrder` into a thread that
already has messages copies them at the shifted orders instead of skipping them.
A source message is skipped only when the target already has a message at the
place it would be copied to.

`cloneThread` now returns how many messages it inserted, so a run that finds
every message already copied returns 0. It used to return how many source
messages it read, even when it inserted none. `limit` still counts the source's
newest messages.
