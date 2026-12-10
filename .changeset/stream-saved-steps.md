---
"@convex-dev/agent": patch
---

A streaming reply that is stopped, times out or is finalized as failed keeps the
text its open step streamed, even when another message was saved at its order
while it streamed, such as a `saveMessage` during the stream or a sibling tool
approval decided meanwhile. Before, the reply ended failed and empty. A stopped
reply's writer saving a step late now replaces only the stand-in rows for that
step, and keeps what later steps streamed.
