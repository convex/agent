---
"@convex-dev/agent": patch
---

A durable turn whose last step has a tool call that a `toolApproval` policy
approved or denied now ends as answered. Before, it stayed waiting on an
approval nobody could give. A client tool's call that a policy approved now
takes its output through `addToolOutput` or `respondToToolCallApprovals`.
Before, those calls threw "already handled". An approval request in a failed
step can no longer be decided: the decision is rejected as not found, and the
turn's automatic retry runs as usual. Before, the decision replaced the live
turn with one that could never answer. A turn no longer starts at a failed
message.
Deciding a request or sending an output for a call in a failed step now says
the step failed, instead of "was not found". A structured-output reply whose
provider-executed tool call asks for approval keeps that request open when its
output doesn't parse.
