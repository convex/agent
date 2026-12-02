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
call's turn. An approved `mutation` tool's result is saved once when a plain
continuation races the turn's job (`records.resultMessageId`, #570), and a
custom job's `save({ step })` keeps the approved calls' results.
