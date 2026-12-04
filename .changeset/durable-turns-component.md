---
"@convex-dev/agent": patch
---

Durable turns in the component (#580):

- New tables `turns` and `records`, and turn stamps `messages.turnId`,
  `messages.step`, `messages.turnPrompt`, `messages.answer` and
  `streamingMessages.turnId`.
- New `generations.returned`, `generations.runMutation` and
  `messages.retryGeneration`.
- `addMessages` takes `turn`, `generation`, `step` and `generate`, and
  `finalizeGeneration` takes `generation` and `failure`.
- A turn's handle opens one generation at a time: another is refused.
- A mutation call at a recorded key gets the recorded result, even when a deploy
  changed its mutation.
- A retry of a step that failed after its tools ran leaves no failed row behind.
- Aborting a turn's stream by id stops the turn, `abortByOrder` also ends a
  queued turn, and deleting a thread ends its turns first.
- `cloneThread` drops the turn stamps.
- A turn runs as its send's `userId`, else the thread's.
- A turn's mutation records last until its thread is deleted, which removes them
  a page at a time.
- A turn at an answered prompt replaces its answer: the earlier turn's rows and
  the rows answering them are deleted and reported as deletes (#562, #573).
