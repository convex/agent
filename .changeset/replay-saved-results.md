---
"@convex-dev/agent": patch
---

A durable retry gives the model each replayed call's saved result even after a
deploy or `prepareCall` removed its tool or its `execute`, reads a cut-off
step's recorded mutation result for a removed mutation tool or one that lost its
`execute` (new component query `generations.recordedOutput`), and never runs a
replayed call whose saved result was deleted.
