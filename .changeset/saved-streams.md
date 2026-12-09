---
"@convex-dev/agent": patch
---

A stream ended by the save of its messages is listed as `saved`, and the React hooks skip it. `useUIMessages` no longer shows a reply twice when it was saved with citations or streamed data parts, and no longer drops a finished stream because a saved message happens to have the same text.
