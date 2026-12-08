---
"@convex-dev/agent": patch
---

A step's tool results are saved as one tool message each, and a result over 256
KiB is kept in file storage, so a step whose tool results total more than 1 MiB
saves, streams and retries. A mutation tool's recorded result over 32 KiB is
kept in file storage too. Requires `convex` 1.48 or newer.
