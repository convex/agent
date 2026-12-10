---
"@convex-dev/agent": patch
---

A durable retry now replays a tool call that failed as a failed call. Before,
the replayed step held a successful result with the saved error text, so a
`stopWhen` such as `hasSuccessfulToolCall`, `prepareStep` and `onStepEnd` took
it for a success, and the turn could stop at the replayed step and use up its
retries without calling the model. The model still gets the error as it was
saved.

A `toolApproval` that sends a call to a tool without `execute` (a client tool)
to `"user-approval"` now fails the generation with an error that names the tool,
as `createTool` already refuses `needsApproval` on such a tool. Before, the
request was saved and could never be answered: approving it failed the reply
with a missing tool result, or a durable turn told the model the tool was no
longer available, and `addToolOutput` refused the call as already handled. Ask
the user in the client before calling `addToolOutput` instead.
