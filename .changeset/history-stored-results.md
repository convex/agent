---
"@convex-dev/agent": patch
---

Saved messages passed back in `messages` or `prompt` give the model the whole
value of a tool result over 512 KiB. Before, the model got an empty result, with
no error. A value the app put in place of the empty one is kept. (#685)
