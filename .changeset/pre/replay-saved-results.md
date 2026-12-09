---
"@convex-dev/agent": patch
---

A durable retry replays a tool call that already ran from its saved or recorded result, without running it or asking for approval again, even after a deploy removed its tool or `execute`.
A replayed call whose saved result was deleted, or that a `toolApproval` policy approved when its step ran, isn't asked for approval again, and a cut-off step's call that never ran still is.
A call a `toolApproval` policy denied replays as the same denial, where the model got an empty result.
