---
"@convex-dev/agent": patch
---

`streamText` with `output` keeps a reply waiting on a tool call, and a retried
reply never runs a tool that is waiting for approval.

A tool result saved by hand with `saveMessage` continues the reply that called
the tool.
