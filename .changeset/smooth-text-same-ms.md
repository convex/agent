---
"@convex-dev/agent": patch
---

`useSmoothText` no longer goes blank when a text is replaced in the same millisecond as its last update, or cut back to a shorter text that starts with what it shows. Characters that arrive in the same millisecond now count toward the next rate measurement.
