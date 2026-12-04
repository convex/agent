---
"@convex-dev/agent": patch
---

A durable retry no longer asks for approval of a replayed tool call that already
ran, whatever its `needsApproval` or the call's `toolApproval` says now.
