---
"@convex-dev/agent": patch
---

`streamText` no longer starts a stream when it only returns a saved reply: in a
repeated call, or in a retry of a turn that had already saved its reply. Nothing
finished that stream, so for 10 minutes `useUIMessages` showed an empty message
in place of the prompt and its reply. (#692)
