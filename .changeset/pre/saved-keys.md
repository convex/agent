---
"@convex-dev/agent": patch
---

An `idempotencyKey` is scoped by the `userId` the save passes, not the thread's
owner; an empty key is refused; and `messages.getSavedMessages` takes
`pendingMessageId`, so a repeated keyed fill no longer embeds again.
