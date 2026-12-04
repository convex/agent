---
"@convex-dev/agent": patch
---

A durable turn whose job crashed runs again by itself, unless an `execute` tool
had started in the step it cut off. Then its reply ends failed, and
`retryGeneration` runs it again.
