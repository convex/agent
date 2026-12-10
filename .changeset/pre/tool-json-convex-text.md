---
"@convex-dev/agent": patch
---

A tool value or `toolMetadata` that Convex can't hold as a field, such as one
with a `$ref` key, is kept as text in Convex's JSON encoding, as a tool result
in file storage already is. NaN, the infinities and -0 in it read back
unchanged, where they read back as `null`, and a bigint or bytes no longer make
the save throw. `listUIMessages` flags such text `"convex"` in `toolJson`, and
`useUIMessages` decodes it. Rows that 0.7.12-beta.0 saved as plain JSON text
still decode.
