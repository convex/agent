---
"@convex-dev/agent": patch
---

Concurrent sends on one thread no longer fail their prompt save after OCC retries as often: new turns take their order from a per-thread counter, and a deleted newest turn's order isn't reused (#561).
