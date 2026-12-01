---
"@convex-dev/agent": patch
---

Include the prompt message referenced by `promptMessageId` in
`fetchContextWithPrompt` even when `contextOptions.recentMessages` is `0`, and
deduplicate it from search results. (#560)
