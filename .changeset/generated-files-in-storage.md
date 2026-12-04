---
"@convex-dev/agent": patch
---

A model's generated file over 64 KiB is saved in file storage, as an uploaded file's bytes are, so a reply or a durable step with a picture past 1 MiB saves, runs its tools and replays.
