---
"@convex-dev/agent": patch
---

A durable turn whose last step has a tool call that a `toolApproval` policy
approved or denied now ends as answered. Before, it stayed waiting on an
approval nobody could give. A client tool's call that a policy approved now
takes its output through `addToolOutput` or `respondToToolCallApprovals`.
Before, those calls threw "already handled".

An approval request in a failed step can no longer be decided: the decision is
rejected with an error saying the step failed, and the turn's automatic retry
runs as usual. Before, the decision replaced the live turn with one that could
never answer. Sending an output for a call in a failed step is rejected the
same way, and a turn no longer starts at a failed message.

Behavior change: a durable turn whose last step asks for approval of a
provider-executed tool call now waits for that decision, as a plain generation
already did. Before, the turn ended as answered without it. A structured-output
reply with such a request keeps it open when its output doesn't parse.
