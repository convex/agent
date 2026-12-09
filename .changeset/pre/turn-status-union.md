---
"@convex-dev/agent": patch
---

The component's `turns` schema is a union on `status`: a waiting turn has its
request, an ended turn has its outcome, and ending a turn removes its request
and continuation. Rows written by 0.7.12-beta.0 still validate.
