---
"@convex-dev/agent": patch
---

A durable turn's generation begins and saves its steps through
`generations.begin` and `generations.saveStep`; `messages.addMessages` no longer
takes `turn`, `generation` or `step`.
