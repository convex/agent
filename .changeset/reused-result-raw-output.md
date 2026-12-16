---
"@convex-dev/agent": patch
---

An approval continuation that reuses a result another one saved reports what the
tool returned as the call's output, where it reported the `toModelOutput` value.

To do this, an approved call of a tool with `toModelOutput` saves what the tool
returned in a new optional `rawOutput` field on its `approvalClaims` row. Once any
row has that field, downgrading to an earlier version fails schema validation
until those rows are deleted or have `rawOutput` removed.
