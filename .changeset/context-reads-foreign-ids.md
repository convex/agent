---
"@convex-dev/agent": patch
---

Context and search reads treat a message id from another thread, or from another
user in a user-wide search, like a missing one (#566).
