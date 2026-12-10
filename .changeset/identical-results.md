---
"@convex-dev/agent": patch
---

A step whose tool calls return many identical large results saves. `storeFile`
stores blobs with one hash one at a time, where storing them together failed the
reply with a write conflict on the `files` table.
