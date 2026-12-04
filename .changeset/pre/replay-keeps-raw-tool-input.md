---
"@convex-dev/agent": patch
---

A replayed durable step keeps its tool calls' input from before their schema ran, so a tool whose input schema transforms its input no longer replays as a failed call.
