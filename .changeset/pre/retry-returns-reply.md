---
"@convex-dev/agent": patch
---

A plain generation called again at an answered `promptMessageId` returns its saved reply without calling the model or tools, and `replyKey` names a reply when one agent answers a message twice (https://github.com/convex/agent/pull/625).
