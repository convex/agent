---
"@convex-dev/agent": patch
---

A generation with a `promptMessageId` and only a `userId` sends the prompt, read
in the user's scope (#587):

- `messages.getMessagesByIds` takes an optional `userId` scope.
