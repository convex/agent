---
"@convex-dev/agent": patch
---

An `image` part is now saved the way a `file` part is. An image over 64 KiB, or
one that no longer fits what its message keeps inline, moves to file storage and
the message gets its `fileId`, whether the image is bytes, a base64 string
(standard or URL-safe) or a `data:` URL. Saving a large base64 image used to
fail with `Value is too large`, and many small images in one message could do
the same.

A stored file with no media type now takes the one its `data:` URL declares, or
else one guessed from its bytes as `guessMimeType` does, instead of
`application/octet-stream`.

`guessMimeType` now returns `image/svg+xml` only for SVG, whose `<svg` root may
follow an XML declaration, comments or a doctype. Other documents that start
with an XML declaration get `application/xml`.
