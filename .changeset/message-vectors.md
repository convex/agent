---
"@convex-dev/agent": patch
---

Deleting a user, thread or message deletes every embedding of its messages, and
works after `vector.index.deleteBatch` removed one. `insertBatch` deletes the
vector a message named before. Two runs that embedded one message, like a
scheduled `generateAndSaveEmbeddings` and the reply, left a vector with the
user's id that no delete reached. (#691)
