---
"@convex-dev/agent": patch
---

A durable turn's lifecycle is a `state` field on the component's `turns` table,
moved only by the rules in `src/component/turnMachine.ts`. Rows 0.7.12-beta.0
wrote don't validate: before deploying, empty the component's `turns` table as
MIGRATION.md describes. (#641)
