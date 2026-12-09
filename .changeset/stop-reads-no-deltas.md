---
"@convex-dev/agent": patch
---

A stop no longer fails while its writer is still adding deltas: it ends the
stream only, and the reply it stops is filled with everything it streamed in a
transaction of its own, while the stream keeps showing in the reply's place.
