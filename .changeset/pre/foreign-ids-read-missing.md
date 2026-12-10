---
"@convex-dev/agent": patch
---

`addMessages` treats a `finishStreamId`, `pendingMessageId` or `promptMessageId`
from another thread like a missing one.
