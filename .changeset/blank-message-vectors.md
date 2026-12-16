---
"@convex-dev/agent": patch
---

`saveMessages`, `embedMessages` and `generateAndSaveEmbeddings` accept a message
with only whitespace among others. It gets no embedding. Before, the embeddings
after it went to the wrong messages and the save failed. (#691)
