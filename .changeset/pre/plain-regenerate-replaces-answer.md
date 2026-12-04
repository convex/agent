---
"@convex-dev/agent": patch
---

`regenerate: true` on a plain `generateText` or `streamText` at an answered prompt replaces that call's reply, like the AI SDK's regenerate, and keeps other agents' replies and follow-ups (https://github.com/convex/agent/issues/562, https://github.com/convex/agent/issues/573).
