---
"@convex-dev/agent": patch
---

Durable generations in the client (#581):

- A save with `generate` schedules the job `agent.generateAction()` makes, which
  answers the turn with `streamText`, taking `streamText`'s args. It throws for
  an Agent with `saveMessages: "none"`.
- `agent.retryGeneration` runs a crashed job again: the turn's generation
  replays its saved steps with their warnings and files, and the step a crash
  left open runs again with its recorded mutation calls replayed.
- A step a crash cut off after its mutation tool ran keeps its generated files
  on the retry.
- `createTool({ mutation, mutationArgs })` takes a mutation in place of
  `execute`: a call runs it with `mutationArgs(input, { userId, threadId })`,
  else the input, and outputs its return. In a turn's generation it runs once
  whichever attempt runs the call.
- A model error the provider marks not retryable is the turn's answer.
- Later turns read only the new answer of a prompt answered again (#562, #573).
- The job's `userId` arg is the turn's user, and the default job and its
  `customCtx` run as it.
- A turn's generation passes the app's `onStart` to the AI SDK call unchanged.
- A plain `agent.start` job whose approved calls' results fail to save fails the
  generation at its next step, as a turn's failed step save does.
- A retry of a turn its last save answered replays the answer and stops.
- `agent.start`'s args take `prepareStep`, which runs in place of the Agent's.
