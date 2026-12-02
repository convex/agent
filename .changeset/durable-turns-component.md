---
"@convex-dev/agent": patch
---

Durable turns in the component: new tables `turns` (indexes `threadId`,
`threadId_status_order`, `promptMessageId_status`) and `records` (`key`,
`turnId_step`), turn stamps `messages.turnId`, `messages.step` and
`messages.turnPrompt`, and `streamingMessages.turnId`; aborting a turn's stream
by id stops the turn, `abortByOrder` also ends a queued turn, deleting a thread
ends its turns first, and `cloneThread` drops the turn stamps. A turn records
its send's `userId`, else the thread's, in `turns.userId` and passes it to its
job.

- A durable turn's mutation-tool records last until its thread is deleted, which
  removes them a page at a time.
- A turn at an answered prompt replaces its answer: the earlier turn's rows, the
  rows answering them and their streams are deleted and reported as deletes, and
  the earlier turn's saves are refused (#562, #573).
