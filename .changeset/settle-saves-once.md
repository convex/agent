---
"@convex-dev/agent": patch
---

When saving a generation's last step fails, the step is no longer saved a second
time as part of failing the generation. The reply ends `failed` with the save's
error, as before, without the extra save attempt.
