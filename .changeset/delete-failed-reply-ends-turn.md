---
"@convex-dev/agent": patch
---

Deleting a failed reply of a durable turn waiting to run again ends the turn "deleted", so no automatic retry writes a new reply (https://github.com/convex/agent/issues/605).
