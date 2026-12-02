---
"@convex-dev/agent": patch
---

Durable generations in the client: `agent.generateAction()` makes the job a save
with `generate` schedules, the generation given its `turn` answers the turn,
`agent.retryGeneration` runs a crashed job again and replays the steps its
turn's generation saved, `createTool({ mutation })` runs each call's mutation
once, a model error the provider marks not retryable is the turn's answer, from
text and object generations alike, and a turn at an answered prompt replaces
that answer, so later turns read only the new one (#562, #573). The job's new
`userId` arg is the turn's user, and the default job and its `customCtx` run as
it.
