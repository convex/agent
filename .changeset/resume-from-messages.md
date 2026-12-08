---
"@convex-dev/agent": patch
---

A durable turn's retry reads its saved steps from the thread's messages, and a
step cut off part-way resumes from the record kept on its own message row. The
component's `records` table is gone. (#641)
