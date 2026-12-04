---
"@convex-dev/agent": patch
---

A durable turn whose context read fails transiently, like a throwing `contextHandler` or a failed search, runs again by itself like a failed model call, including a turn that only replays saved steps (https://github.com/convex/agent/issues/606).
