---
"@convex-dev/agent": patch
---

Opening a thread while a reply streams no longer blanks the reply's saved steps
for one round trip. `useUIMessages` and `useThreadMessages` keep them on screen
until the stream's first text loads. (#685)
