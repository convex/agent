---
"@convex-dev/agent": patch
---

`extractText` and `isTool` accept a stored message again in an app that sets
`exactOptionalPropertyTypes`. In 0.7.12 passing `doc.message` from a
`MessageDoc` to either failed to typecheck with "Type 'boolean | undefined' is
not assignable to type 'boolean'".
