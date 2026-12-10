---
"@convex-dev/agent": patch
---

A file that several messages share keeps its correct reference count when those
messages are copied or deleted together. Before, `cloneThread`,
`deleteMessages`, `deleteMessageRange`, and thread or user deletion counted such
a file once per batch instead of once per message. After a thread copy, deleting
messages could drop the count to zero while a copied message still used the
file, so the file cleanup deleted it and the copy's file URL stopped working.
Deleting several messages that share a file at once left it counted, so it was
never cleaned up.
