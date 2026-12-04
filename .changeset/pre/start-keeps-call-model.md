---
"@convex-dev/agent": patch
---

`agent.start` keeps a model the AI SDK call passes over `args.model`, such as one wrapped in middleware, unless the agent's `prepareStep` picks one; a resumed durable turn still uses its replay plan's model.
