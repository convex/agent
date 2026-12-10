---
"@convex-dev/agent": patch
---

`useUIMessages` shows a failed reply and its retry at the same prompt as two
messages, as `toUIMessages` does, instead of one message holding both attempts'
text. `toUIMessages` also shows a retry after a failed tool call as its own
message.
