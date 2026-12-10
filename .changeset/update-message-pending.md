---
"@convex-dev/agent": patch
---

Behavior change: `agent.updateMessage` throws for a message that is still
pending, such as a reply that is streaming, since it always sets a status. To
end such a reply from your app, call
`agent.finalizeMessage(ctx, { messageId, result: { status: "failed", error } })`
first, then `updateMessage`. The component's `messages.updateMessage` throws
when given a status for a pending message and no longer accepts
`status: "pending"`; it still edits a pending message's content when no status
is given.
