---
"@convex-dev/agent": patch
---

Ending several large streamed replies in one mutation stays within its read
limit (#577): a reply whose streamed text doesn't fit gets it from a scheduled
mutation right after, which then reports it to onSaveMessages, or ends it failed
if that recovery fails. Recovery stops at about 7.5 MiB of streamed text per
step, leaving its save room to read the text back.
