---
"@convex-dev/agent": patch
---

Ending several large streamed replies in one mutation stays within its read
limit (#577): every reply ends at once, and one whose streamed text doesn't fit
gets that text from a scheduled mutation right after, which is when
onSaveMessages reports it.
