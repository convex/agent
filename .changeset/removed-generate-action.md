---
"@convex-dev/agent": patch
---

A thread accepts new messages after a deploy removes or renames the
`generateAction` of a turn that crashed. Before, every later send with
`generate` on that thread failed with "Function handle not found". The old turn
now ends failed, and the send goes through. A removed `onSaveMessages` function
misses its report, with an error in the logs, instead of undoing the save.
(#685)
