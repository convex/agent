---
"@convex-dev/agent": patch
---

A `toolApproval` that sends a call to a tool without `execute` (a client tool)
to `"user-approval"` fails the generation with an error that names the tool, as
`createTool` refuses `needsApproval` on such a tool: nothing could answer that
request. Ask the user in the client before calling `addToolOutput` instead.
