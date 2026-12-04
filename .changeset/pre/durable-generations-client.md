---
"@convex-dev/agent": patch
---

Durable generations: a save with `generate` schedules the job `agent.generateAction()` makes, `agent.retryGeneration` runs a failed turn again, `createTool({ mutation })` runs a mutation once per turn, and `agent.start` takes `prepareStep` (#581).
