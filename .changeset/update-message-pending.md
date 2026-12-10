---
"@convex-dev/agent": patch
---

`updateMessage` no longer ends a pending message. A status change on a reply
that is still being generated throws, so editing a streaming reply can no
longer leave its stream running and make a durable turn answer twice. Its
content can still be edited, and `finalizeMessage` ends it. The component's
`updateMessage` no longer accepts `status: "pending"`.
