---
"@convex-dev/agent": patch
---

Ending several large replies in one mutation no longer aborts it: each recovers
its streamed text within half of what the transaction has left (about 3.5 MB
alone, was 8 MB), or ends failed (#NNN).
