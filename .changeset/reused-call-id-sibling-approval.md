---
"@convex-dev/agent": patch
---

When a step asks approval for several tool calls and you approve only some of
them and continue, a later step that reuses an undecided call's id (as providers
that number calls `call_0`, `call_1`, … per response do) no longer counts its
own result as the answer to that call. The undecided approval can still be
approved or denied, and continuing from that decision runs the call once.
Before, `approveToolCall` and `respondToToolCallApprovals` threw "Approval … was
already handled" for it.
