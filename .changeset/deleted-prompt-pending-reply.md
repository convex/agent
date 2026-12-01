---
"@convex-dev/agent": patch
---

Deleting a message fails the pending reply at its order, so a generation whose
prompt was deleted no longer leaves its reply pending (#564).
