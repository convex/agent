---
"@convex-dev/agent": patch
---

A stream ended by the save of its messages is listed as `saved`, with the status
of the reply the save wrote, and the React hooks skip it when their query lists
that status. A query that lists only some statuses passes the same `statuses` to
the hook. `useUIMessages` no longer shows a reply twice when it was saved with
citations or streamed data parts, and no longer drops a finished stream because
a saved message happens to have the same text.
