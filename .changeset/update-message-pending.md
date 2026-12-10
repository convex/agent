---
"@convex-dev/agent": patch
---

Behavior change: `agent.updateMessage` now throws for a message that is still
pending, such as a reply that is streaming. It always sets a status, and a
pending reply belongs to the generation writing it until that generation ends
it. To end such a reply from your app, call `finalizeMessage` first, then
`updateMessage`. Before, the edit marked the reply finished while its stream
kept running, and a durable turn then answered a second time.

The component's `messages.updateMessage` also throws when given a status for a
pending message, and no longer accepts `status: "pending"`. It still edits a
pending message's content when no status is given.
