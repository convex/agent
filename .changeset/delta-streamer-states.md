---
"@convex-dev/agent": patch
---

A `DeltaStreamer` stops once it is finished. Parts added after `finish()` are
dropped instead of calling `onAsyncAbort` and failing the finished stream, a
second `finish()` doesn't finish the stream again, and a streamer finished
before it wrote anything no longer creates a stream that stays `streaming` until
it times out. `getStreamId()` on such a streamer throws, and `streamId` stays
undefined.
