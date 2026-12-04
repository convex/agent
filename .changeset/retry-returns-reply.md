---
"@convex-dev/agent": patch
---

A plain generation run again at an answered `promptMessageId` returns the saved
reply instead of replacing it. `regenerate: true` replaces that reply, and
leaves other agents' replies and follow-ups.
