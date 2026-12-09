---
"@convex-dev/agent": patch
---

A stopped reply ends with the stop's reason whatever ends it first, a late save
that writes no reply leaves the stop's filled rows in place, and
`streams.list` with `statuses: ["streaming"]` keeps showing a stopped stream
until its reply is filled.
