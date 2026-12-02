---
"@convex-dev/agent": patch
---

Ending several large streamed replies in one mutation stays within its read
limit (#577): text that doesn't fit is recovered by a scheduled mutation, which
reports it to onSaveMessages or ends the reply failed.
