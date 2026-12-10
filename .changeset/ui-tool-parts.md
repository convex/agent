---
"@convex-dev/agent": patch
---

A decided tool approval stays decided after a reload. `useUIMessages` used to
show it as `approval-requested` again, with its Approve and Deny buttons back,
when a page boundary fell between the approval request and its decision. Each
page of `listUIMessages` now keeps the decision as a tool part that names only
its approval id, and `useUIMessages` joins it to the request's part, so a thread
shows the same whether it is converted whole or a page at a time.

When a model reuses a tool call id (such as `call_0`) in a later step of the
same reply, `toUIMessages` puts the approval request and the result on that
step's own tool part. They used to go on the first part with the id, so the
approval card showed an earlier call's tool and input, and the later call stayed
`input-available`.
