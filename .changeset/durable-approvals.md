---
"@convex-dev/agent": patch
---

Durable approvals (#582):

- A turn waits on its step's tool approval request: new `turns` status
  `waiting`, fields `requestMessageId`, `continuation`, `anchorMessageId` and
  `firstStep`, index `anchorMessageId_status`, and `approvalClaims.key`.
- `approveToolCall`, `denyToolCall` and `respondToToolCallApprovals` take
  `generate`: the step's last decision continues the waiting turn if any
  decision carried it.
- A plain step's decisions start a job only when its last decision carries
  `generate`.
- `abortByOrder` also ends a waiting turn.
- A step ending in a client tool's call answers its turn, and `addToolOutput`
  with `generate` starts a new turn at the output.
- A new turn at a decision that continued a waiting turn replaces that
  continuation.
- A turn's retry gets the recorded result of an approved mutation call its
  attempt ran.
- A generation can't claim or answer the approved calls of another turn that
  hasn't ended.
- New `messages.getRequestMessageId`, and `messages.claimApproval` takes `tool`:
  `"mutation"` claims a mutation tool's approved call.
