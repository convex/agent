---
"@convex-dev/agent": patch
---

`generateAction` takes `prepareCall(ctx, target)`, for `streamText` args that need ctx, such as tools that depend on the user (#610).
