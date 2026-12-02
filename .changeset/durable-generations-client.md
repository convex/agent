---
"@convex-dev/agent": patch
---

Durable generations in the client: `agent.generateAction()` makes the job a save
with `generate` schedules, the generation or save given its `turn` answers the
turn, `agent.retryGeneration` runs a crashed job again and replays the steps its
turn's generation saved, `createTool({ mutation })` runs each call's mutation
once, a model error the provider marks not retryable is the turn's answer, from
text and object generations alike, and a turn reads its prompt and its own rows,
not another turn's answer to the prompt (#562). The job's new `userId` arg is
the turn's user, and the default job and its `customCtx` run as it.
