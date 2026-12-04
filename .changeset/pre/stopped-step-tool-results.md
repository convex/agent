---
"@convex-dev/agent": patch
---

A stopped or failed step's tool results reload as they streamed: finished
results stay `output-available` and a failed tool keeps its own `errorText`.
