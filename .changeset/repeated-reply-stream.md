---
"@convex-dev/agent": patch
---

A repeated `streamText` call that returns its saved reply starts no stream. The
stream was never finished, and hid the prompt and its reply in `useUIMessages`.
(#692)
