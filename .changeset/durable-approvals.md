---
"@convex-dev/agent": patch
---

Durable approvals: a turn waits on its step's tool approval request (`turns`
status `waiting`, fields `requestMessageId`, `continuation`, `anchorMessageId`
and `firstStep`, index `anchorMessageId_status`), the step's last decision
continues it if any decision carried `generate` (`approveToolCall`,
`denyToolCall`, `respondToToolCallApprovals`), `abortByOrder` also ends a
waiting turn, a step ending in a client tool's call answers its turn, and
`addToolOutput` with `generate` starts a new turn at the output, which reads the
call's turn.

- A new turn at a decision that continued a waiting turn replaces that
  continuation.
- A plain step's decisions with `generate` start a job only at its last
  decision, as a waiting turn's do: pass `generate` with a plain step's last
  decision, while a waiting turn continues if any decision carried it.
- A retry of a turn whose attempt claimed an approved call and recorded its
  durable mutation, but saved no result, replays the recorded mutation instead
  of getting the "saved no result" error.
