---
"@convex-dev/agent": patch
---

An approved execute call that ran before a crash keeps its "may have taken
effect" result, so later turns don't tell the model it was auto-denied.
