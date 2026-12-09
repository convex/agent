---
"@convex-dev/agent": patch
---

A step's tool results are saved as one tool message each, so a step whose tool
results total more than 1 MiB saves, streams and retries. A message keeps at
most 512 KiB of files and tool result values inline, and a step's messages at
most 4 MiB of them; a result past that is kept in file storage, as are results
past 128 KiB per step in stream deltas, and a mutation tool's recorded result
over 32 KiB. Approved calls answered in one decision share one message's budget.

A tool result kept in file storage reaches UIMessages with an empty `output` (or
`errorText`) and its URL in `resultProviderMetadata.convexAgent.storedValue`.
Before, a result up to 1 MiB stayed inline in `output`. The model reads the
whole value, and gets an error result if a stored value's file was deleted.

Requires `convex` 1.48 or newer.
