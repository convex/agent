---
"@convex-dev/agent": patch
---

`retryGeneration` called while an automatic retry waits out its delay runs that
retry at once without counting it a second time. If that run fails too, the turn
still gets its 10-second automatic retry, and it keeps the rest of its four
retries. A failure a turn's job reports later no longer makes an earlier, worse
failure milder: a final failure stays final.
