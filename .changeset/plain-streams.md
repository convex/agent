---
"@convex-dev/agent": patch
---

Every plain reply ends: its stream starts with its pending message, and a reply that times out, is stopped or is deleted ends failed with the text it streamed (#568).
