---
"@convex-dev/agent": patch
---

An approved tool call runs at most once (#593):

- New `approvalClaims` table: a continuation claims each approved call before
  its tool runs.
- New `messages.claimApproval` and `messages.answerApprovals`.
- Results a continuation gets before its first step, denied ones included, go in
  their decision's row before the model is called.
- A retry or a concurrent continuation reuses that result, and gets an error
  result if the claimant saved none, which the claimant's later result replaces.
- A second AI SDK call on the same `agent.start` args is refused for an approved
  call that had no saved result.
- A generation with `saveMessages: "none"` leaves its approvals undecided.
- A claim that fails to commit, or a `toModelOutput` that throws after the tool
  ran, fails the generation and saves no result for the call.
- `messages.cloneThread` copies the claims of the decision rows it copies.
- An `agent.start` job with its own `prepareStep` saves the approved calls'
  results with its first `save({ step })`.
- A call whose saved result was deleted gets the same error result as one whose
  claimant saved none.
