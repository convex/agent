---
"@convex-dev/agent": patch
---

A plain `generateText` or `streamText` at a prompt whose answer is finished replaces that answer, like the AI SDK's regenerate, instead of sending the old one and keeping both (https://github.com/convex/agent/issues/562, https://github.com/convex/agent/issues/573).
