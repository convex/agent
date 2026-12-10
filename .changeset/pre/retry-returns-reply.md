---
"@convex-dev/agent": patch
---

Behavior change: `generateText` or `streamText` called again with a
`promptMessageId` the agent already answered returns the saved reply without
calling the model or tools; pass `regenerate: true` to replace it. `replyKey`
names a reply when one agent answers a message twice
(https://github.com/convex/agent/pull/625).
