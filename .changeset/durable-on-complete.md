---
"@convex-dev/agent": patch
---

`saveMessage` and `saveMessages` with `generate` take `onComplete`, an internal
mutation that runs once the durable reply is finished, failed or stopped.
