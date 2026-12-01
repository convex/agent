---
"@convex-dev/agent": patch
---

Approving a tool whose input schema transforms its input no longer fails with
`AI_InvalidToolInputError`: approval requests keep the AI SDK's
`inputSchemaInput` (https://github.com/convex/agent/issues/555).
