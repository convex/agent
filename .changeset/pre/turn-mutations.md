---
"@convex-dev/agent": patch
---

A durable turn's generation begins and saves its steps through
`generations.begin` and `generations.saveStep`; `messages.addMessages` no longer
takes `turn`, `generation` or `step`. `generations.runMutation` takes the tool's
mutation as `mutation`, where 0.7.12-beta.0 took `handle`. A durable job that
started before the deploy calls the component with the old arguments and fails
its step: let running replies finish before deploying, or run `retryGeneration`
on the ones that fail.
