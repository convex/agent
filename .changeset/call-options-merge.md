---
"@convex-dev/agent": patch
---

A call's `contextOptions` and `storageOptions` no longer erase the Agent's. A
key a call passes as `undefined` keeps the Agent's value, and `contextOptions`,
its `searchOptions` and `storageOptions` merge field by field. Before, passing
`storageOptions: undefined` to an Agent set up with `saveMessages: "none"` saved
the messages anyway, and a call's `{ recentMessages: 5 }` dropped the Agent's
search options. `generateText`, `streamText`, `generateObject`, `streamObject`,
`start` and `fetchContextMessages` all follow this one rule (#677).
