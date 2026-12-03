---
"@convex-dev/agent": patch
---

Plain streams start with their pending message, and every reply they leave ends (#568):

- `addMessages` takes `createStream`, so a streamed reply's stream starts with
  its pending message (#432).
- New `messages.streamId` and `messages.generationId`, held by a pending reply
  until it settles; older component versions reject such rows.
- A reply recovers only its own stream's text.
- A retry or `finalizeMessage` that fails a streaming reply aborts its stream
  (#432).
- New `messages.finalizeGeneration` fails a step save that committed but threw
  (#498).
- A plain reply whose stream times out, is stopped or is deleted ends failed,
  and what it streamed follows in a transaction of its own, reported once.
- A restarted reply whose old writer stalls and saves after the restart is
  still reported a second time, with text its stream never carried. A stop
  between a reply's last step and its final save ends it failed with the
  stop's reason, keeping its text; it used to end `success`.
- New `streams.fail`; `streams.list` gives an aborted stream's `abortReason`.
- `DeltaStreamer` takes the `streamId` of a stream its pending message's save
  already started.
- An inline `streamText` stopped mid-step rejects with the stop's reason.
- `streamObject`'s promises reject once the failed reply has ended.
- `cloneThread` copies an unfinished reply as failed.
