---
"@convex-dev/agent": patch
---

A durable turn whose context read fails, like a throwing `contextHandler` or a failed search, runs again by itself like a failed model call (https://github.com/convex/agent/issues/606).
