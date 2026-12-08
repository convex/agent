---
"@convex-dev/agent": patch
---

Deleting a thread counts the files each message owns against the transaction's
read budget, so a thread whose messages own hundreds of files deletes. (#641)
