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
