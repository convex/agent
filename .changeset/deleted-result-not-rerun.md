---
"@convex-dev/agent": patch
---

A retry no longer runs a tool a second time when the app deleted that call's
saved result. The call gets the error "The saved result of this call was
deleted" instead. A client tool that gained an `execute` while its call waited
for the client gets the same error on a retry, where it used to run. (#685)
