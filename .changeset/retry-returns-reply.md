---
"@convex-dev/agent": minor
---

A generation retried at a `promptMessageId` it already answered returns the
saved reply, without calling the model or saving a second one. Pass
`regenerate: true` for a new reply.

An agent that replies to one message more than once passes a `replyKey` for each
extra reply.
