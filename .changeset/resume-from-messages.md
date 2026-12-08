---
"@convex-dev/agent": patch
---

A durable turn's retry reads its saved steps from the thread's messages. A step
in progress keeps the model's output once, and each mutation tool call's result,
in the component's `stepRecords` table until the step saves. The `records` table
is gone: `migrations.dropBetaRecords` deletes its rows. (#641)
