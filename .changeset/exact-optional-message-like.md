---
"@convex-dev/agent": patch
---

`extractText` and `isTool` accept a stored message again in an app that sets
`exactOptionalPropertyTypes`. In 0.7.12 passing `doc.message` from a
`MessageDoc` to either failed to typecheck with "Type 'boolean | undefined' is
not assignable to type 'boolean'". (#682)

`useThreadMessages` also accepts a query that returns `MessageDoc` in such an
app. Before, its args only accepted `"skip"`.

`fromUIMessages` takes `meta` fields that may be `undefined`, such as
`userId: thread.userId`, and `respondToToolCallApprovals` takes a stored
approval response part as a decision, in such an app.
