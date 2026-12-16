---
"@convex-dev/agent": patch
---

An app that sets `noUncheckedIndexedAccess` or
`noPropertyAccessFromIndexSignature` can import `@convex-dev/agent/test` again.
In 0.7.12 and 0.7.13 its typecheck failed inside the package, for example with
"Argument of type 'T | undefined' is not assignable to parameter of type 'T'" in
`src/streaming/toolJson.ts`. (#687)
