---
"@convex-dev/agent": patch
---

File and reasoning-file data over 64 KiB saved from an action, base64 included, now goes to file storage, as a model's generated files do, so a reply or durable step with files past 1 MiB saves, runs its tools and replays.
