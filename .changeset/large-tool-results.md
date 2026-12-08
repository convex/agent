---
"@convex-dev/agent": patch
---

A step's tool results are saved as one tool message each, and a result over 256
KiB is kept in file storage, so a step whose tool results total more than 1 MiB
saves, streams and retries. A mutation tool's recorded result over 32 KiB is
kept in file storage too. A step keeps at most 4 MiB of tool results inline
across its messages, and the model reads an error result for a stored value
whose file was deleted. Requires `convex` 1.48 or newer.
