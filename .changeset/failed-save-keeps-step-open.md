---
"@convex-dev/agent": patch
---

A durable step whose save failed its rows stays open, so its retry doesn't run its mutation tools again and its turn doesn't wait on a failed approval request.
