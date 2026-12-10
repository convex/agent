---
"@convex-dev/agent": patch
---

Reloaded tool parts match the stream: they keep the tool's `title` and
`toolMetadata`, including metadata Convex refuses such as `$ref` keys, and a
dynamic tool's part is `dynamic-tool`. A stopped step's parts no longer show
internal metadata (#527).
