---
"@convex-dev/agent": patch
---

Recovering a stream skips a tool output whose call is in an earlier stream and keeps the text after it, instead of dropping the rest (#591).
