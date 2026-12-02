---
"@convex-dev/agent": patch
---

`storeFile` checks `sha256` against the blob's own digest before reusing a
stored file, instead of trusting it (#520, #575).
