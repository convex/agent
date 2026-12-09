---
"@convex-dev/agent": patch
---

`streamText` with `output` keeps a reply waiting on a tool call, and a retried
reply never runs a tool that is waiting for approval.

A tool result saved by hand with `saveMessage` continues the reply that called
the tool.

A prompt's image is hashed without a JSON key per byte, which changes its reply
key from 0.7.12-beta.0, so a retry that spans the upgrade asks the model again.
