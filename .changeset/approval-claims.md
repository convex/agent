---
"@convex-dev/agent": patch
---

An approved tool call runs at most once (#593):

- New `approvalClaims` table: a continuation claims each approved call before
  its tool runs.
- New `messages.claimApproval` and `messages.answerApprovals`.
- Results a continuation gets before its first step, denied ones included, go in
  the row holding their decision before the model is called.
- A retry or concurrent continuation reuses that result. While the claimant may
  still be running the call (its message is pending and its claim is under 10
  minutes old), a retry of the turn fails with an error and leaves it alone.
  After that, the call gets an error result instead of running again, and the
  claimant's later result replaces it.
- A generation a retry restarted before it claimed a call leaves the call to the
  retry.
- A generation with `saveMessages: "none"` leaves its approvals undecided.
- `messages.cloneThread` copies the claims of the decision rows it copies, so a
  copy does not run a call its source already started.
- `agent.start` callers that pass their own `prepareStep` to the AI SDK keep the
  approved call's result: their first `save({ step })` writes it.
- A claim records that its result was saved, so a call whose decision row was
  deleted gets an error result saying so instead of "saved no result".
