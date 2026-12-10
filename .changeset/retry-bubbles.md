---
"@convex-dev/agent": patch
---

After a reply fails and is retried at the same prompt, or regenerated with
`regenerate: true`, `useUIMessages` shows the failed attempt and the retry as
two messages, as `toUIMessages` does. Before, it showed one successful message
that also held the failed attempt's text. `toUIMessages` also shows a retry
after a failed tool call as its own message.
