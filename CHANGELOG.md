# Changelog

## 0.7.14

### Patch Changes

- An approval continuation that reuses a result another one saved reports what
  the tool returned as the call's output, where it reported the `toModelOutput`
  value.

  To do this, an approved call of a tool with `toModelOutput` saves what the
  tool returned in a new optional `rawOutput` field on its `approvalClaims` row.
  Once any row has that field, downgrading to an earlier version fails schema
  validation until those rows are deleted or have `rawOutput` removed.

- An app that sets `noUncheckedIndexedAccess` or
  `noPropertyAccessFromIndexSignature` can import `@convex-dev/agent/test`
  again. In 0.7.12 and 0.7.13 its typecheck failed inside the package, for
  example with "Argument of type 'T | undefined' is not assignable to parameter
  of type 'T'" in `src/streaming/toolJson.ts`.
  ([#687](https://github.com/convex/agent/issues/687))

## 0.7.13

### Patch Changes

- `extractText` and `isTool` accept a stored message again in an app that sets
  `exactOptionalPropertyTypes`. In 0.7.12 passing `doc.message` from a
  `MessageDoc` to either failed to typecheck with "Type 'boolean | undefined' is
  not assignable to type 'boolean'".
  ([#682](https://github.com/convex/agent/issues/682))

  `useThreadMessages` also accepts a query that returns `MessageDoc` in such an
  app. Before, its args only accepted `"skip"`.

  `fromUIMessages` takes `meta` fields that may be `undefined`, such as
  `userId: thread.userId`, and `respondToToolCallApprovals` takes a stored
  approval response part as a decision, in such an app.

## 0.7.12

### Patch Changes

- A call's `contextOptions` and `storageOptions` no longer erase the Agent's. A
  key a call passes as `undefined` keeps the Agent's value, and
  `contextOptions`, its `searchOptions` and `storageOptions` merge field by
  field. Before, passing `storageOptions: undefined` to an Agent set up with
  `saveMessages: "none"` saved the messages anyway, and a call's
  `{ recentMessages: 5 }` dropped the Agent's search options. `generateText`,
  `streamText`, `generateObject`, `streamObject`, `start` and
  `fetchContextMessages` all follow this one rule
  ([#677](https://github.com/convex/agent/issues/677)).

- `cloneThread` copies each source message once: running it again into the same
  thread no longer duplicates messages, and `insertAtOrder` into a thread that
  already has messages copies them at the shifted orders instead of skipping
  them. A source message is skipped only when the target already has a message
  at the place it would be copied to.

  `cloneThread` now returns how many messages it inserted, so a run that finds
  every message already copied returns 0. It used to return how many source
  messages it read, even when it inserted none. `limit` still counts the
  source's newest messages.

- `agent.deleteMessageRange` deletes a range of large messages, such as big tool
  results, a page at a time: each call deletes up to 64 messages or about 1 MiB
  and returns `isDone: false` until the range is empty, so call it until
  `isDone`. It used to fail with "Read too much data".

- A `DeltaStreamer` stops once it is finished. Parts added after `finish()` are
  dropped instead of calling `onAsyncAbort` and failing the finished stream, a
  second `finish()` doesn't finish the stream again, and a streamer finished
  before it wrote anything no longer creates a stream that stays `streaming`
  until it times out. `getStreamId()` on a streamer finished before it wrote
  throws "Cannot create a stream after it has finished", and `streamId` stays
  undefined.

- `generateObject` and a `save` from `agent.start` now reject when the
  generation was already stopped, by its `abortSignal` or by another generation
  at the same prompt that failed its reply, as `generateText` and `streamText`
  do. Before, they resolved with the output while the thread showed that reply
  as failed. The output's usage is still reported. The deprecated `streamObject`
  still resolves its `object` in this case, because the AI SDK ignores errors
  thrown from `onFinish`, but the thread shows the reply as failed.

- An `image` part is now saved the way a `file` part is. An image over 64 KiB,
  or one that no longer fits what its message keeps inline, moves to file
  storage and the message gets its `fileId`, whether the image is bytes, a
  base64 string (standard or URL-safe) or a `data:` URL. Saving a large base64
  image used to fail with `Value is too large`, and many small images in one
  message could do the same.

  A stored file with no media type now takes the one its `data:` URL declares,
  or else one guessed from its bytes as `guessMimeType` does, instead of
  `application/octet-stream`.

  `guessMimeType` now returns `image/svg+xml` only for SVG, whose `<svg` root
  may follow an XML declaration, comments or a doctype. Other documents that
  start with an XML declaration get `application/xml`.

- A durable job that dies without recording its return, such as one that runs
  out of memory, is noticed within about a minute by a scheduled check of the
  job, at the thread's next send with `generate`, or when its reply's stream
  times out. Its turn then runs again by itself while it has automatic retries
  left, unless the job set `retryFailures: false` or the crash came after an
  `execute` tool in the unfinished step started; those wait for
  `retryGeneration`. A job that returns with its step still open ends the turn
  failed.

- A `toolApproval` that sends a call to a tool without `execute` (a client tool)
  to `"user-approval"` fails the generation with an error that names the tool,
  as `createTool` refuses `needsApproval` on such a tool: nothing could answer
  that request. Ask the user in the client before calling `addToolOutput`
  instead.

- `useUIMessages` shows a failed reply and its retry at the same prompt as two
  messages, as `toUIMessages` does, instead of one message holding both
  attempts' text. `toUIMessages` also shows a retry after a failed tool call as
  its own message.

- When a step asks approval for several tool calls and you approve only some of
  them and continue, a later step that reuses an undecided call's id (as
  providers that number calls `call_0`, `call_1`, … per response do) no longer
  counts its own result as the answer to that call. The undecided approval can
  still be approved or denied, and continuing from that decision runs the call
  once. Before, `approveToolCall` and `respondToToolCallApprovals` threw
  "Approval … was already handled" for it.

- Text search no longer returns failed or stopped replies. Since failed and
  stopped streamed replies keep the partial text the user saw, text search used
  to hand that abandoned text to the model as history. Text hits, vector hits
  and the messages around them now all return only successful messages, the
  status rule the recent window uses, and leave out tool messages. Text search
  filters by status in its index, so failed rows no longer use up its `limit`.

  A message saved with an embedding but no text, such as an image with a stored
  embedding, is still found by vector search.

  A prompt with no text, such as an image alone, no longer fails the generation
  with `No text to search` when text or vector search is on. Vector search still
  runs when the prompt message has a stored embedding; with neither text nor an
  embedding, nothing is searched and the generation runs with the recent
  messages.

  Search results from `searchOtherThreads` keep each thread's messages together
  and in order, with threads ordered by their best hit, instead of interleaving
  turns from different threads by order. When there are more hits than `limit`,
  the best-ranked hits are kept rather than the oldest.

- When saving a generation's last step fails, the step is no longer saved a
  second time as part of failing the generation. The reply ends `failed` with
  the save's error, as before, without the extra save attempt.

- A file that several messages share keeps its correct reference count when
  those messages are copied or deleted together. Before, `cloneThread`,
  `deleteMessages`, `deleteMessageRange`, and thread or user deletion counted
  such a file once per batch instead of once per message. After a thread copy,
  deleting messages could drop the count to zero while a copied message still
  used the file, so the file cleanup deleted it and the copy's file URL stopped
  working. Deleting several messages that share a file at once left it counted,
  so it was never cleaned up.

- A decided tool approval stays decided after a reload. `useUIMessages` used to
  show it as `approval-requested` again, with its Approve and Deny buttons back,
  when a page boundary fell between the approval request and its decision. Each
  page of `listUIMessages` now keeps the decision as a tool part that names only
  its approval id, and `useUIMessages` joins it to the request's part, so a
  thread shows the same whether it is converted whole or a page at a time.

  When a model reuses a tool call id (such as `call_0`) in a later step of the
  same reply, `toUIMessages` puts the approval request and the result on that
  step's own tool part. They used to go on the first part with the id, so the
  approval card showed an earlier call's tool and input, and the later call
  stayed `input-available`.

- Behavior change: `agent.updateMessage` throws for a message that is still
  pending, such as a reply that is streaming, since it always sets a status. To
  end such a reply from your app, call
  `agent.finalizeMessage(ctx, { messageId, result: { status: "failed", error } })`
  first, then `updateMessage`. The component's `messages.updateMessage` throws
  when given a status for a pending message and no longer accepts
  `status: "pending"`; it still edits a pending message's content when no status
  is given.

- Add a `prepareStep(ctx, step)` agent option, with the ctx tools get
  ([#535](https://github.com/convex/agent/issues/535)).

- Stored images reach the model as file parts, and output-error tool parts keep
  their input in `input` instead of `rawInput`.
  ([#519](https://github.com/convex/agent/issues/519))

- Approving a tool whose input schema transforms its input no longer fails with
  `AI_InvalidToolInputError`: approval requests keep the AI SDK's
  `inputSchemaInput` ([#556](https://github.com/convex/agent/issues/556)).

- Context and search reads treat a message id from another thread, or from
  another user in a user-wide search, like a missing one
  ([#566](https://github.com/convex/agent/issues/566)).

- A reply ended for a writer that is gone keeps the text it streamed when its
  step also streamed a tool result, and keeps that result unless a retry's rows
  follow it.

- Deleting a thread or a user also deletes messages saved while it runs, aborts
  every stream still streaming, including one started while it runs, instead of
  deleting its deltas under its writer, and saving or starting a stream on a
  deleted thread throws, even with a `userId`
  ([#544](https://github.com/convex/agent/issues/544)).

- Deleting a message fails the pending reply at its order, so a generation whose
  prompt was deleted no longer leaves its reply pending
  ([#564](https://github.com/convex/agent/issues/564)).

- `DeltaStreamer`'s `metadata.format` type no longer accepts `"TextStreamPart"`,
  which nothing wrote ([#590](https://github.com/convex/agent/issues/590)).

- Durable generations: pass `generate: internal.x.respond` (made with
  `agent.generateAction()`) to `saveMessage`, `saveMessages`, the approval
  methods or `addToolOutput`, and the reply is generated by a job scheduled in
  the same transaction. A turn that fails transiently runs again by itself after
  2 and then 10 seconds, and `agent.retryGeneration` runs it again by hand; a
  turn runs again at most four times, and four more after each approval that
  continues it. Retries replay saved steps without calling the model or running
  tools again; `createTool({ mutation })` runs a side effect exactly once per
  call, an approved tool call runs at most once, and `execute` tools get
  `idempotencyKey()` for external APIs. `generateAction` takes
  `prepareCall(ctx, target)` and `retryFailures: false` to leave failures to
  `retryGeneration`. `onSaveMessages` hears `ended` with the outcome when a turn
  ends. See docs/durable-generations.mdx.

  Deploying 0.7.12 over 0.7.12-beta.0 while durable jobs run fails their current
  step; run `retryGeneration` on those turns.

- Ending a reply with no streams no longer fails it when the mutation has little
  room left ([#584](https://github.com/convex/agent/issues/584)).

- A generation's first save reads only its own turn's pending messages, so
  concurrent generations on one thread no longer give up and lose their reply.
  ([#524](https://github.com/convex/agent/issues/524))

- A generation with a `promptMessageId` and `recentMessages: 0` sends the prompt
  and the rest of its turn ([#572](https://github.com/convex/agent/issues/572)).

- `addMessages` treats a `finishStreamId`, `pendingMessageId` or
  `promptMessageId` from another thread like a missing one.

- A system or assistant message saved with `generate` gets its own order, so it
  no longer fails the reply in progress.

- File and reasoning-file data over 64 KiB saved from an action, base64
  included, now goes to file storage, as a model's generated files do, so a
  reply or durable step with files past 1 MiB saves, runs its tools and replays.

- A failed or stopped stream keeps the text it had streamed, in its deltas and
  its failed message. A stream that fails to start now stops the generation and
  calls `onAbort`, with or without `returnImmediately`.
  `DeltaStreamer.consumeStream` ends a stream that has an error part as aborted,
  so drop `streamer.fail` from `onError`. `DeltaStreamer.handOver` is deprecated
  ([#531](https://github.com/convex/agent/issues/531)).

- Requires `convex` 1.48 or newer. A step's tool results are saved as one tool
  message each, so a step whose tool results total more than 1 MiB saves,
  streams and retries. A message keeps at most 512 KiB of files and tool result
  values inline, and a step's messages at most 4 MiB of them; a result past that
  is kept in file storage, as are results past 128 KiB per step in stream
  deltas, and a mutation tool's recorded result over 32 KiB. Approved calls
  answered in one decision share one message's budget.

  A tool result kept in file storage reaches UIMessages with an empty `output`
  (or `errorText`) and its URL in
  `resultProviderMetadata.convexAgent.storedValue`. Before, a result up to 1 MiB
  stayed inline in `output`. The model reads the whole value, and gets an error
  result if a stored value's file was deleted.

- `listDeltas` treats a stream from another thread like a deleted one and
  returns no deltas for it, instead of throwing
  ([#526](https://github.com/convex/agent/issues/526)).

- Streaming messages now show partial tool input as it arrives and deep-merge
  message metadata, as the AI SDK does
  ([#591](https://github.com/convex/agent/issues/591)).

- A thread's message pages stop before the 16 MiB read and return limits and ask
  the paginated hook to split them, so a thread with large messages lists
  instead of failing ([#533](https://github.com/convex/agent/issues/533)).

- `asTextAction` takes an `output` and returns it as `output`. `generateObject`,
  `streamObject`, `saveObject`, `asObjectAction` and the `imagePart` from
  `storeFile`/`getFile` are deprecated in favour of `generateText`, `streamText`
  or `asTextAction` with `output`, and file parts
  ([#530](https://github.com/convex/agent/issues/530)).

- Add `onSaveMessages`, an internal mutation an Agent schedules with each save
  to a thread's messages ([#147](https://github.com/convex/agent/issues/147)).

- Filling a pending message without files releases the files it held
  ([#597](https://github.com/convex/agent/issues/597)).

- `regenerate: true` on a plain `generateText` or `streamText` at an answered
  prompt replaces that call's reply, like the AI SDK's regenerate, and keeps
  other agents' replies and follow-ups
  (https://github.com/convex/agent/issues/562,
  https://github.com/convex/agent/issues/573).

- Every plain reply ends: its stream starts with its pending message, and a
  reply that times out, is stopped or is deleted ends failed with the text it
  streamed ([#568](https://github.com/convex/agent/issues/568)).

- Ending several large replies in one mutation no longer aborts it: each
  recovers its streamed text within half of what the transaction has left (about
  3.5 MB alone, was 8 MB), or ends failed
  ([#579](https://github.com/convex/agent/issues/579)).

- A save that fills a pending message continues in that message's turn, so a
  stopped generation's recovered steps no longer land after a newer message.
  ([#516](https://github.com/convex/agent/issues/516))

- Recovering a stream skips a tool output whose call is in an earlier stream and
  keeps the text after it, instead of dropping the rest
  ([#591](https://github.com/convex/agent/issues/591)).

- A thread stream delete ends a pending reply failed, a failed reply keeps no
  vector, and a successful `finalizeMessage` finishes its stream
  ([#599](https://github.com/convex/agent/issues/599)).

- `streamText` with `output` keeps a reply waiting on a tool call, and a retried
  reply never runs a tool that is waiting for approval.

  A tool result saved by hand with `saveMessage` continues the reply that called
  the tool.

- Behavior change: `generateText` or `streamText` called again with a
  `promptMessageId` the agent already answered returns the saved reply without
  calling the model or tools; pass `regenerate: true` to replace it. `replyKey`
  names a reply when one agent answers a message twice
  (https://github.com/convex/agent/pull/625).

- `saveMessage` and `saveMessages` take an `idempotencyKey`: a repeat save by
  the same user in the thread adds no message and starts no reply. Both now also
  return `repeated`, true when the save was a repeat. A function that returns
  their result under a strict `returns` validator needs `repeated: v.boolean()`
  in it.

- A stream whose reply a save finished is listed as `saved`, with the status of
  the reply the save wrote, even if a stop or timeout ended the stream first,
  and the React hooks skip it when their query lists that status. A query that
  lists only some statuses passes the same `statuses` to the hook.
  `useUIMessages` no longer shows a reply twice when it was saved with citations
  or streamed data parts, and no longer drops a finished stream because a saved
  message happens to have the same text.

- `useSmoothText` no longer goes blank when a text is replaced in the same
  millisecond as its last update, or cut back to a shorter text that starts with
  what it shows. Characters that arrive in the same millisecond now count toward
  the next rate measurement.

- `agent.start` keeps a model the AI SDK call passes over `args.model`, such as
  one wrapped in middleware, unless the agent's `prepareStep` picks one. A
  resumed durable turn still uses its replay plan's model.

- A stopped or failed step's tool results reload as they streamed: finished
  results stay `output-available` and a failed tool keeps its own `errorText`.

- `storeFile` checks `sha256` against the blob's own digest before reusing a
  stored file, instead of trusting it
  ([#520](https://github.com/convex/agent/issues/520)).

- `streams.deleteAllStreamsForThreadIdAsync` deletes only the thread's streams
  and no longer deletes the thread row; use `threads.deleteAllForThreadIdAsync`
  to delete a thread ([#539](https://github.com/convex/agent/issues/539)).

- `streams.finish`, `streams.abort` and `addMessages`' `finishStreamId` refuse a
  final delta or stream that isn't theirs, and add no delta to a stream that
  already ended ([#545](https://github.com/convex/agent/issues/545)).

- A stop shows what the reply streamed right away and a late save by its writer
  replaces it, an ended stream stops showing as streaming, `useSmoothText` shows
  a replaced text, and stream sources show once.

- Store a message's text only in `text` when that makes the row smaller
  (one-way: older component versions reject these rows); responses no longer
  save empty `sources` or `warnings`.
  ([#453](https://github.com/convex/agent/issues/453))

- Concurrent sends on one thread no longer fail their prompt save after OCC
  retries as often: new turns take their order from a per-thread counter, and a
  deleted newest turn's order isn't reused
  ([#561](https://github.com/convex/agent/issues/561)).

- A tool value or `toolMetadata` that Convex can't hold as a field, such as one
  with a `$ref` key, is kept as text in Convex's JSON encoding, as a tool result
  in file storage already is. NaN, the infinities and -0 in it read back
  unchanged, where they read back as `null`, and a bigint or bytes no longer
  make the save throw. `listUIMessages` flags such text `"convex"` in
  `toolJson`, and `useUIMessages` decodes it. Rows that 0.7.12-beta.0 saved as
  plain JSON text still decode.

- Reloaded tool parts match the stream: they keep the tool's `title` and
  `toolMetadata`, including metadata Convex refuses such as `$ref` keys, and a
  dynamic tool's part is `dynamic-tool`. A stopped step's parts no longer show
  internal metadata ([#527](https://github.com/convex/agent/issues/527)).

- `ToolCtx` types the `promptMessageId` tools get, in place of `messageId`,
  which the agent hasn't set since 0.2.0
  ([#534](https://github.com/convex/agent/issues/534)).

- `useUIMessages` no longer shows a finished stream twice when a later
  generation in the turn saved it.

- `usageHandler` and `rawRequestResponseHandler` get the generation's
  `promptMessageId`. ([#510](https://github.com/convex/agent/issues/510))

- Deleting a user or thread no longer gets stuck on a thread whose first
  messages are large ([#598](https://github.com/convex/agent/issues/598)).

- A generation with a `promptMessageId` and only a `userId` sends the prompt,
  read in the user's scope ([#587](https://github.com/convex/agent/issues/587)):
  - `messages.getMessagesByIds` takes an optional `userId` scope.

## 0.7.12-beta.1

### Patch Changes

- An approved execute call that ran before a crash keeps its "may have taken
  effect" result, so later turns don't tell the model it was auto-denied.

- File and reasoning-file data over 64 KiB saved from an action, base64
  included, now goes to file storage, as a model's generated files do, so a
  reply or durable step with files past 1 MiB saves, runs its tools and replays.

- A step's tool results are saved as one tool message each, so a step whose tool
  results total more than 1 MiB saves, streams and retries. A message keeps at
  most 512 KiB of files and tool result values inline, and a step's messages at
  most 4 MiB of them; a result past that is kept in file storage, as are results
  past 128 KiB per step in stream deltas, and a mutation tool's recorded result
  over 32 KiB. Approved calls answered in one decision share one message's
  budget.

  A tool result kept in file storage reaches UIMessages with an empty `output`
  (or `errorText`) and its URL in
  `resultProviderMetadata.convexAgent.storedValue`. Before, a result up to 1 MiB
  stayed inline in `output`. The model reads the whole value, and gets an error
  result if a stored value's file was deleted.

  Requires `convex` 1.48 or newer.

- A stopped reply's writer saving its step late leaves only the rows it saved,
  however many the stop's fill wrote.

- A durable retry replays a tool call that already ran from its saved or
  recorded result, without running it or asking for approval again, even after a
  deploy removed its tool or `execute`. A replayed call whose saved result was
  deleted, or that a `toolApproval` policy approved when its step ran, isn't
  asked for approval again, and a cut-off step's call that never ran still is. A
  call a `toolApproval` policy denied replays as the same denial, where the
  model got an empty result.

- `streamText` with `output` keeps a reply waiting on a tool call, and a retried
  reply never runs a tool that is waiting for approval.

  A tool result saved by hand with `saveMessage` continues the reply that called
  the tool.

- An `idempotencyKey` is scoped by the `userId` the save passes, not the
  thread's owner; an empty key is refused; and `messages.getSavedMessages` takes
  `pendingMessageId`, so a repeated keyed fill no longer embeds again.

- A stream whose reply a save finished is listed as `saved`, with the status of
  the reply the save wrote, even if a stop or timeout ended the stream first,
  and the React hooks skip it when their query lists that status. A query that
  lists only some statuses passes the same `statuses` to the hook.
  `useUIMessages` no longer shows a reply twice when it was saved with citations
  or streamed data parts, and no longer drops a finished stream because a saved
  message happens to have the same text.

- `useSmoothText` no longer goes blank when a text is replaced in the same
  millisecond as its last update, or cut back to a shorter text that starts with
  what it shows. Characters that arrive in the same millisecond now count toward
  the next rate measurement.

- A stop no longer fails while its writer is still adding deltas: it ends the
  stream only, and the reply it stops is filled with everything it streamed in a
  transaction of its own, while the stream keeps showing in the reply's place.

- A stopped reply ends with the stop's reason whatever ends it first, a late
  save that writes no reply leaves the stop's filled rows in place, and
  `streams.list` with `statuses: ["streaming"]` keeps showing a stopped stream
  until its reply is filled.

- A stop shows what the reply streamed right away and a late save by its writer
  replaces it, an ended stream stops showing as streaming, `useSmoothText` shows
  a replaced text, and stream sources show once.

- A tool value or `toolMetadata` that Convex can't hold as a field, such as one
  with a `$ref` key, is kept as text in Convex's JSON encoding, as a tool result
  in file storage already is. NaN, the infinities and -0 in it read back
  unchanged, where they read back as `null`, and a bigint or bytes no longer
  make the save throw. `listUIMessages` flags such text `"convex"` in
  `toolJson`; `useUIMessages` and `decodeUIMessageToolJson` read it, and the
  plain JSON text 0.7.12-beta.0 saved.

- A durable job that returns with its step open ends the turn failed, and one
  that crashed unseen is noticed at the thread's next send.

- A durable turn's generation begins and saves its steps through
  `generations.begin` and `generations.saveStep`; `messages.addMessages` no
  longer takes `turn`, `generation` or `step`. `generations.runMutation` takes
  the tool's mutation as `mutation`, where 0.7.12-beta.0 took `handle`. A
  durable job that started before the deploy calls the component with the old
  arguments and fails its step: let running replies finish before deploying, or
  run `retryGeneration` on the ones that fail.

- The component's `turns` schema is a union on `status`: a waiting turn has its
  request, an ended turn has its outcome, and ending a turn removes its request
  and continuation. Rows written by 0.7.12-beta.0 still validate.

- `useUIMessages` no longer shows a finished stream twice when a later
  generation in the turn saved it.

## 0.7.12-beta.0

### Patch Changes

- Add a `prepareStep(ctx, step)` agent option, with the ctx tools get
  ([#535](https://github.com/convex/agent/issues/535)).

- Stored images reach the model as file parts, and output-error tool parts keep
  their input in `input` instead of `rawInput`.
  ([#519](https://github.com/convex/agent/issues/519))

- An approved tool call runs at most once, across retries and concurrent
  continuations ([#593](https://github.com/convex/agent/issues/593)).

- Approving a tool whose input schema transforms its input no longer fails with
  `AI_InvalidToolInputError`: approval requests keep the AI SDK's
  `inputSchemaInput` ([#556](https://github.com/convex/agent/issues/556)).

- A durable turn whose context read fails transiently, like a throwing
  `contextHandler` or a failed search, runs again by itself like a failed model
  call, including a turn that only replays saved steps
  (https://github.com/convex/agent/issues/606).

- Context and search reads treat a message id from another thread, or from
  another user in a user-wide search, like a missing one
  ([#566](https://github.com/convex/agent/issues/566)).

- A durable turn whose job crashed runs again by itself when its reply's stream
  times out, unless the job set `retryFailures: false` or the crash came after
  an `execute` tool started, an approved one included: those wait for
  `retryGeneration`.

- A reply ended for a writer that is gone keeps the text it streamed when its
  step also streamed a tool result, and keeps that result unless a retry's rows
  follow it.

- Deleting a thread or a user also deletes messages saved while it runs, aborts
  every stream still streaming, including one started while it runs, instead of
  deleting its deltas under its writer, and saving or starting a stream on a
  deleted thread throws, even with a `userId`
  ([#544](https://github.com/convex/agent/issues/544)).

- Deleting a failed reply of a durable turn waiting to run again ends the turn
  "deleted", so no automatic retry writes a new reply
  (https://github.com/convex/agent/issues/605).

- Deleting a message fails the pending reply at its order, so a generation whose
  prompt was deleted no longer leaves its reply pending
  ([#564](https://github.com/convex/agent/issues/564)).

- `DeltaStreamer`'s `metadata.format` type no longer accepts `"TextStreamPart"`,
  which nothing wrote ([#590](https://github.com/convex/agent/issues/590)).

- Approval decisions saved with `generate` continue a waiting durable turn, and
  a client tool output saved with `generate` starts a new one
  ([#582](https://github.com/convex/agent/issues/582)).

- A durable turn that fails transiently runs again by itself after 2 and then 10
  seconds, at most four runs in all; `generateAction({ retryFailures: false })`
  opts out ([#604](https://github.com/convex/agent/issues/604)).

- Durable generations: a save with `generate` schedules the job
  `agent.generateAction()` makes, `agent.retryGeneration` runs a failed turn
  again, `createTool({ mutation })` runs a mutation once per turn, and
  `agent.start` takes `prepareStep`
  ([#581](https://github.com/convex/agent/issues/581)).

- `generateAction` takes `prepareCall(ctx, target)`, for `streamText` args that
  need ctx, such as tools that depend on the user
  ([#610](https://github.com/convex/agent/issues/610)).

- `onSaveMessages` gets `ended`, with the outcome, once each time a durable turn
  ends ([#613](https://github.com/convex/agent/issues/613)).

- Durable turns in the component: one generation answers a turn, its mutation
  tool calls are recorded once, and a new turn at an answered prompt replaces
  its answer ([#580](https://github.com/convex/agent/issues/580)).

- Ending a reply with no streams no longer fails it when the mutation has little
  room left ([#584](https://github.com/convex/agent/issues/584)).

- A durable step whose save failed its rows stays open, so its retry doesn't run
  its mutation tools again and its turn doesn't wait on a failed approval
  request.

- A generation's first save reads only its own turn's pending messages, so
  concurrent generations on one thread no longer give up and lose their reply.
  ([#524](https://github.com/convex/agent/issues/524))

- A generation with a `promptMessageId` and `recentMessages: 0` sends the prompt
  and the rest of its turn ([#572](https://github.com/convex/agent/issues/572)).

- `addMessages` treats a `finishStreamId`, `pendingMessageId` or
  `promptMessageId` from another thread like a missing one.

- A system or assistant message saved with `generate` gets its own order, so it
  no longer fails the reply in progress.

- A failed or stopped stream keeps the text it had streamed, in its deltas and
  its failed message. A stream that fails to start now stops the generation and
  calls `onAbort`, with or without `returnImmediately`.
  `DeltaStreamer.consumeStream` ends a stream that has an error part as aborted,
  so drop `streamer.fail` from `onError`. `DeltaStreamer.handOver` is deprecated
  ([#531](https://github.com/convex/agent/issues/531)).

- `listDeltas` treats a stream from another thread like a deleted one and
  returns no deltas for it, instead of throwing
  ([#526](https://github.com/convex/agent/issues/526)).

- Streaming messages now show partial tool input as it arrives and deep-merge
  message metadata, as the AI SDK does
  ([#591](https://github.com/convex/agent/issues/591)).

- A thread's message pages stop before the 16 MiB read and return limits and ask
  the paginated hook to split them, so a thread with large messages lists
  instead of failing ([#533](https://github.com/convex/agent/issues/533)).

- `asTextAction` takes an `output` and returns it as `output`. `generateObject`,
  `streamObject`, `saveObject`, `asObjectAction` and the `imagePart` from
  `storeFile`/`getFile` are deprecated in favour of `generateText`, `streamText`
  or `asTextAction` with `output`, and file parts
  ([#530](https://github.com/convex/agent/issues/530)).

- Add `onSaveMessages`, an internal mutation an Agent schedules with each save
  to a thread's messages ([#147](https://github.com/convex/agent/issues/147)).

- Filling a pending message without files releases the files it held
  ([#597](https://github.com/convex/agent/issues/597)).

- `regenerate: true` on a plain `generateText` or `streamText` at an answered
  prompt replaces that call's reply, like the AI SDK's regenerate, and keeps
  other agents' replies and follow-ups
  (https://github.com/convex/agent/issues/562,
  https://github.com/convex/agent/issues/573).

- Every plain reply ends: its stream starts with its pending message, and a
  reply that times out, is stopped or is deleted ends failed with the text it
  streamed ([#568](https://github.com/convex/agent/issues/568)).

- Ending several large replies in one mutation no longer aborts it: each
  recovers its streamed text within half of what the transaction has left (about
  3.5 MB alone, was 8 MB), or ends failed
  ([#579](https://github.com/convex/agent/issues/579)).

- A save that fills a pending message continues in that message's turn, so a
  stopped generation's recovered steps no longer land after a newer message.
  ([#516](https://github.com/convex/agent/issues/516))

- Recovering a stream skips a tool output whose call is in an earlier stream and
  keeps the text after it, instead of dropping the rest
  ([#591](https://github.com/convex/agent/issues/591)).

- A replayed durable step keeps its tool calls' input from before their schema
  ran, so a tool whose input schema transforms its input no longer replays as a
  failed call.

- A thread stream delete ends a pending reply failed, a failed reply keeps no
  vector, and a successful `finalizeMessage` finishes its stream
  ([#599](https://github.com/convex/agent/issues/599)).

- A plain generation called again at an answered `promptMessageId` returns its
  saved reply without calling the model or tools, and `replyKey` names a reply
  when one agent answers a message twice
  (https://github.com/convex/agent/pull/625).

- `saveMessage` and `saveMessages` take an `idempotencyKey`: a repeat save by
  the same user in the thread adds no message and starts no reply.

- `agent.start` keeps a model the AI SDK call passes over `args.model`, such as
  one wrapped in middleware, unless the agent's `prepareStep` picks one; a
  resumed durable turn still uses its replay plan's model.

- A stopped or failed step's tool results reload as they streamed: finished
  results stay `output-available` and a failed tool keeps its own `errorText`.

- `storeFile` checks `sha256` against the blob's own digest before reusing a
  stored file, instead of trusting it
  ([#520](https://github.com/convex/agent/issues/520)).

- `streams.deleteAllStreamsForThreadIdAsync` deletes only the thread's streams
  and no longer deletes the thread row; use `threads.deleteAllForThreadIdAsync`
  to delete a thread ([#539](https://github.com/convex/agent/issues/539)).

- `streams.finish`, `streams.abort` and `addMessages`' `finishStreamId` refuse a
  final delta or stream that isn't theirs, and add no delta to a stream that
  already ended ([#545](https://github.com/convex/agent/issues/545)).

- Store a message's text only in `text` when that makes the row smaller
  (one-way: older component versions reject these rows); responses no longer
  save empty `sources` or `warnings`.
  ([#453](https://github.com/convex/agent/issues/453))

- Concurrent sends on one thread no longer fail their prompt save after OCC
  retries as often: new turns take their order from a per-thread counter, and a
  deleted newest turn's order isn't reused
  ([#561](https://github.com/convex/agent/issues/561)).

- A tool's `execute` gets `idempotencyKey()` to pass to an API like Stripe: a
  durable turn's retry runs the same call with the same key
  ([#603](https://github.com/convex/agent/issues/603)).

- Reloaded tool parts match the stream: they keep the tool's `title` and
  `toolMetadata`, including metadata Convex refuses such as `$ref` keys, and a
  dynamic tool's part is `dynamic-tool`. A stopped step's parts no longer show
  internal metadata ([#527](https://github.com/convex/agent/issues/527)).

- `ToolCtx` types the `promptMessageId` tools get, in place of `messageId`,
  which the agent hasn't set since 0.2.0
  ([#534](https://github.com/convex/agent/issues/534)).

- `usageHandler` and `rawRequestResponseHandler` get the generation's
  `promptMessageId`. ([#510](https://github.com/convex/agent/issues/510))

- Deleting a user or thread no longer gets stuck on a thread whose first
  messages are large ([#598](https://github.com/convex/agent/issues/598)).

- A generation with a `promptMessageId` and only a `userId` sends the prompt,
  read in the user's scope ([#587](https://github.com/convex/agent/issues/587)):
  - `messages.getMessagesByIds` takes an optional `userId` scope.

## 0.7.11

### Patch Changes

- ca390f7: `generateText` aborted during its last step resolves, as the AI SDK
  does, and a step cut off by `stopStream` fails instead of staying pending.
- 52d99de: Add `agent.addToolOutput` to save a client tool's output next to its
  call; `createTool` accepts a tool without `execute` unless it sets
  `needsApproval` (#231).
- 767fb5f: Approval continuations resume after a provider-executed result and
  run a later approval that reuses a completed call's `toolCallId` (#475, #476);
  a context handler that reshapes a message holding a reused id, or leaves a
  tool call without its result, is refused before any tool runs.
- 7ec6c35: Async thread, user and stream deletes do more per scheduled
  transaction, and `deleteStreamSync` no longer refuses a stream that fits in
  one.
- 40d8d46: `finalizeMessage` recovers long or multiple streams faster with
  built-in `.paginate()`; self-hosted backends need
  precompiled-2026-10-22-db19afd or later.
- 3907c54: Continue an approval with `textSearch` or `vectorSearch` on by
  searching with the order's user prompt, instead of throwing "Target message
  has no text for searching" (#474).
- cd96852: Build against convex 1.49.0 and keep the published types compatible
  with convex 1.46.0.
- a3352b9: Export `deriveUIMessagesFromDeltas` from the root entry, so a client
  on another framework can turn stream deltas into UIMessages without React.
- 69bdb2b: Fail a `streamObject` pending message when its save fails, instead of
  leaving it pending.
- 69bdb2b: Keep every step the AI SDK finished when a generation fails or is
  aborted, and fail the message after them, reversing #326.
- ca390f7: `onStepEnd`, `usageHandler` and `rawRequestResponseHandler` run
  before each step is saved, and `onEnd` after the last save, also after a
  provider error; a provider error or refused final save no longer calls
  `onAbort`.
- ac68684: Throw instead of overwriting when a `pendingMessageId` already
  succeeded.
- d7ed05f: `respondToToolCallApprovals` reads messages only back to the request,
  and its order once, instead of the newest 100 and the order again.
- 69bdb2b: Save every step the AI SDK runs, including one a steering message
  continues past, and keep provider errors in `fullStream` with
  `saveStreamDeltas` (#388, #428). A failed step save fails the generation
  instead of retrying with the next step (#419).
- a203522: Skip AI SDK `steering-message` stream chunks (ai 7.0.163+, with
  `experimental_steering`) instead of warning and failing to recover a failed or
  aborted stream.
- 69bdb2b: Throw `model is required` before saving the prompt, and fail the
  pending message an `agent.start()` save makes when the caller aborts during
  it.
- dc77e07: Keep a stream alive while its action is quiet for over 10 minutes,
  such as during a long tool call, instead of timing it out with "async abort".
- ca390f7: With `saveStreamDeltas`, an abort rejects `text` with its reason
  instead of `AbortError`, a provider error resolves it with the partial text,
  and deltas end at `finish-step` without the UI `finish` chunk.
- 69bdb2b: Throw `Restarting` from a generation superseded by a newer one from
  the same `promptMessageId`, instead of resolving.
- e12afb6: Keep text citations, such as Anthropic's, while streaming, saving and
  reloading. One-way: an older component version rejects messages saved with
  citations.
- e981c9e: Store tool inputs and outputs Convex refuses, such as JSON Schemas
  with `$ref` keys, as JSON text and read them back parsed (#457).
- 468c83e: Give UI text, reasoning and tool parts their own provider metadata,
  so signatures and citations survive `toUIMessages` and `fromUIMessages`; a
  tool result's message-level `providerMetadata` now shows as
  `resultProviderMetadata` instead of `callProviderMetadata`.
- 3887740: Let `updateMessage` replace or clear `reasoning` and
  `reasoningDetails`, from the component and `agent.updateMessage`.

## 0.7.10

### Patch Changes

- a3ded8a: Continue an approval when the context handler returns approvals from
  outside the fetched messages, instead of throwing (#411).
- 36bd080: Decode UTF-8 characters split across chunks in `useStreamingText`
  (#440).
- 36bd080: Give an approved call that never ran an `execution-denied` result
  when a new prompt arrives, as required by ai 7.0.138 and later.
- 36bd080: Fail a `streamObject` pending message when the streamed object fails
  its schema, instead of leaving the message pending (#438).
- 36bd080: Keep the whole order being continued in context beyond the recent
  window (#433, #436).
- 36bd080: Add a `lastTouchedBefore` cutoff to `getFilesToDelete` and
  `deleteFiles` for cleaning up recent unreferenced files (#361, #437).
- 04f3521: Keep a string `error-json` tool output as its `errorText` on reload
  instead of adding quotes, matching the streamed text (#463).
- 36bd080: Render tool results containing an `error-text` or `error-json` output
  as `output-error` (#162, #441).
- 870c134: Merge streamed tool input into fewer, smaller deltas, and read the
  stream once per delta write.
- 36bd080: Store a step whose finish reason is `interrupted` with ai 7.0.149 and
  later.
- 36bd080: Store a step's reasoning once, in content, so long reasoning fits the
  document size limit (#418, #423).
- 7cd4278: Add `vStreamUIMessagesReturnValue`, the `returns` validator for a
  query that returns `listUIMessages`, with or without `syncStreams` (#295).
- 853c286: Drop the `getThread` query a generation made to find its thread's
  `userId`. The first save returns it. A `contextHandler`, embedding usage, or
  `saveMessages: "none"` still reads it from the thread first.

## 0.7.9

- Uses built-in pagination instead of the paginator for listing threads by
  userId, as well as listing files and embeddings. Impact: If a user is
  currently paginating, their cursor will not be valid and their paginated query
  will reset to the first page. Also, if you called `listThreadsByUserId`,
  `getFilesToDelete`, or paginate vectors from a query that already makes
  another pagination call, it will now fail, since each query is only allowed
  one built-in `.paginate` call currently.
- Fix TS2590 when constructing Agent or calling startGeneration with large model
  (#424) catalogs or model id unions (#414, #417)
- Pass embedding providerMetadata to usageHandler (#393)
- Require ai 7.0.129 or later. Before 7.0.119 a provider error before the first
  chunk failed the action with an unhandled rejection (#387), and before 7.0.129
  approvals dropped provider options
- Don't leave a failed delta write or stream cleanup as an unhandled rejection
  (#366)
- Fix useUIMessages and useThreadMessages freezing when a page ends partway
  through a message (#395)
- Run approved tools when `excludeToolMessages` is set: `listMessages` with
  `upToAndIncludingMessageId` keeps that order's tool messages (#409, #427)

## 0.7.8

- Fix answering a tool approval after an earlier approval in the same thread
  (#404)

## 0.7.7

- Enforce that the stream being synced matches the thread ID associated with the
  request. (#398)

## 0.7.6

- Bounds listDeltas by bytes (#375)
- Fixes peer dependencies and updates types to match convex 1.46

## 0.7.5

- Allow tool approvals to be handled atomically and more robust (#367)

## 0.7.4

- Run agent queries and mutations inline in workflow steps (#279, #394)
- Deprecate `agent.createThreadMutation()` in favor of `createThread` (#279)
- Split the playground API so actions can run in `"use node"` (#373)
- Read the whole delta log when materializing a failed stream (#370)
- Bound async stream deletion by bytes (#369)
- Honor `cloneThread` batch options and drop dangling parent ids (#371)
- Drop the unused `refcount` index on files (#380)
- Stop mutating state during render in the streaming React hooks (#335)

## 0.7.3

- Preserve stream cleanup order across statuses (#365)
- Preserve async thread deletion limits across continuations (#363)
- Flush throttled deltas on a timer, not on the next part (#328)
- Persist opted-in source parts (#362)
- Finish the stream row when messages aren't stored (#327)
- Drain deltas at end-of-stream, not at the final step (#326)

## 0.7.2

- Preserve classified provider errors when streamed responses fail, including
  aborts racing late message writes (#320). `DeltaStreamer.getOrCreateStreamId`
  now accepts `{ ifAborted: "returnUndefined" }` for abort-aware writes; its
  existing no-argument behavior is unchanged.

- Add `hasSuccessfulToolCall(toolName)` stop-condition helper. Like the AI SDK's
  `hasToolCall` but only matches tool calls that produced a `tool-result`
  content part — failed tool calls (`tool-error` parts under AI SDK v6) do not
  match. Use when you want the agent to retry on argument-validation or runtime
  tool failures rather than stopping.

  ```ts
  import { hasSuccessfulToolCall, stepCountIs } from "@convex-dev/agent";

  await agent.streamText(
    ctx,
    { threadId },
    {
      prompt: "...",
      stopWhen: [hasSuccessfulToolCall("generateImage"), stepCountIs(5)],
    },
  );
  ```

- Fix: `willContinue` (the internal helper that decides whether to keep looping
  after a step that has tool calls) now counts `tool-error` content parts as
  completed outputs. Without this, AI SDK v6 agents would stop after a step
  where any tool call errored, even if the model had more work queued.

- Stop a generation whose prompt message was deleted (#324)
- Preserve complete message orders (#317)
- Support explicit message ordering (#319)

## 0.7.1

- Persists oversized streamed files (#307)
- fix: preserve text-part metadata on user messages (#318)

## 0.7.0

- Breaking: requires AI SDK v7, provider packages v4, provider utilities v5, and
  Node.js 22 or newer.
- Migrates generation, streaming, tools, callbacks, usage, warnings, runtime
  context, and provider types to AI SDK v7.
- Uses one `UIMessageChunk` reducer for existing v0.6 stream data and new v0.7
  streams. Existing persisted messages remain readable.
- Adds AI SDK v7 message parts, tool-result forms, approval flows, and model
  registry identifiers.
- Deprecates top-level `system` in favor of `instructions`.
- Does not yet offload every oversized inline file encoding. Reasoning files,
  nested tool-result files, and tagged/base64/data-URL payloads will be
  completed separately.

## 0.6.4

- Fix streaming UI message dedupe (#281)
- chore(deltas): delete legacy TextStreamPart streaming path (#275)
- fix(react): Fix O(n²) lag streaming long tool-input deltas (#190) (#270)
- fix(mapping): preserve tool messages in multi-step history (#200) (#272)
- fix: Stops a cleanup task from canceling itself (#285)

## 0.6.3

- Update types for `ctx` args to be more compatible with convex 1.41

## 0.6.2

- fix: persist final step when saveStreamDeltas.returnImmediately is true (#266)
- fix: handle tool validation errors in stopWhen and willContinue (#241)

## 0.6.1

- Fix bundled package

## 0.6.0

- Tool approval support: `needsApproval` in `createTool`,
  `agent.approveToolCall()`, `agent.denyToolCall()`
- Auto-deny unresolved tool approvals when a new generation starts
- Fix unhandled rejection in DeltaStreamer on transaction teardown

**Note on versioning:** This release jumps from 0.3.2 to 0.6.0, skipping
versions 0.4.0 and 0.5.0. This is intentional and aligns the `@convex-dev/agent`
package version with the AI SDK v6 major version for clearer compatibility
signaling. Going forward, the minor version of this package will track the AI
SDK major version to make it easier for developers to identify which version of
the AI SDK is supported.

- Breaking: Requires AI SDK v6 and drops support for AI SDK v5. Projects pinned
  to v5 must upgrade their AI SDK dependencies before updating to this version.
- Aligns this package's message and tool invocation types with the AI SDK v6
  APIs to reduce casting/adapter code when integrating with the core SDK.
- Updates internal helpers to use the AI SDK v6 request/response shapes and
  error handling semantics.
- Migration from 0.3.x:
  - Update your AI SDK dependency to v6 in `package.json` and reinstall
    dependencies.
  - Rebuild and run your type checker to surface any call sites that depend on
    the old AI SDK v5 types or message shapes.
  - Review any custom integrations that relied on deprecated v5-only helpers and
    update them to the new AI SDK v6-compatible APIs.
  - See Vercel's
    [v6 migration guide](https://ai-sdk.dev/docs/migration-guides/migration-guide-6-0)
    for details on AI SDK changes.

## 0.3.2

- Fix deleteByOrder spanning many messages

## 0.3.1

- Avoid JSON.stringify in the render path for logging in useUIMessages.
- Ensures input messages are saved associated with promptMessageId. This
  generally happens by default, but if the promptMessageId wasn't latest, it
  would have previously saved them as the newest messages.

## 0.3.0

- Adds /test and /\_generated/component.js entrypoints
- Drops commonjs support
- Improves source mapping for generated files
- Changes to a statically generated component API

## 0.2.12

- Capture tool errors in the message

## 0.2.11

- Filters out empty content arrays when prompting the LLM.
- Fixes combining sequential user messages in useUIMessages
- Breaking: now joins all text parts with a space delimiter instead of strict
  concatenation. This improves text search and is unlikely to look worse, as
  text parts aren't meant to be deltas.
- Exports a `docsToModelMessages` to convert MessageDoc to ModelMessage taking
  into account omitting missing messages or empty content.
- Fixes playground UI showing follow-up messages.
- Adds a /test entrypoint to make adding tests with the agent easier.
- Simplifies the types for generating object & text to more closely match the AI
  SDK.
- Allows passing a `promptMessageId` to `saveMessage` to match `saveMessages`.

## 0.2.10

- Support models that return no content ([])
- Breaking bug fix: we were returning output in UIMessages with extra { type:
  "json", value: ... } instead of the value itself. Now we return the output
  directly.

## 0.2.9

- Add documentation for new behavior and export new functions.
- Deprecation: Renames deserializeMessage to toModelMessage.
- Fix: Pass provider metadata through more consistently in message parts.

## 0.2.8

- Adds useUIMessages and useUIStreamingMessages for UIMessage-first client
  usage. These have more metadata around reasoning streaming status, and provide
  support for metadata and custom data parts.
- Adds a `listUIMessages` akin to `listMessages` converted to UIMessages.
- Uses the UIMessageChunk stream when streaming text, which fixes many bugs
  which stemmed from the AI SDK's onChunk callback.
- Enables having streaming hooks skip streamIds so you can stream via HTTP for
  some clients and have others get the deltas.
- Compresses the deltas saved to the DB - combining text deltas & reasoning
  deltas that come from the same part `id`.
- `optimisticallySendMessage` will set fields for both MessageDoc and UIMessage,
  so it should transparently work for either hook strategy, though you may see
  more fields than you expect.
- Defaults `text` to `undefined` if it's empty (no text chunks)
- `mockModel` can now simulate responses for multi-step generation, by passing a
  `contentSteps` array to its constructor. Each element is an array of content
  for that step.
- `createTool` supports async iteration.
- Add `experimental_download` type to `generateObject`
- Adds `structuredClone` polyfill for ReactNative UIMessages.

## 0.2.7

- Updates types to match the latest `ai` package types - note: you should update
  the `ai` package to 5.0.29 or above.

## 0.2.6

- Splits out the `start` function from the Agent, along with other utilities
  that can be used without the Agent, e.g. to `saveInputMessages` and fetch
  context messages combined with input messages.
- Adds a `contextHandler` option to the Agent, which is a function to modify the
  context messages before they are passed to the LLM.
- Adds a `fromUIMessage` function to convert UIMessage[] to MessageDoc[].
- Fixes asObjectAction being generic on the wrong DataModel.
- Using `mockModel` works better now for streaming.
- Search text will use the last message, prompt, or promptMessage string.
- Fixes the `stepOrder` being off when streaming with tool calls.
- More readable MessageDoc type.
- The output of a tool result is now saved differently from the `result` and
  matches the ModelMessage expected format. This also coerces the previous
  `result` format into the new `output` data format.
- cachedInputTokens is now saved in the usage field
- The global default for providerOptions is supplied correctly, however lmk if
  you actually want it, otherwise it's deprecated and may be removed.
- Fix: useSmoothText starts streaming even if no text update happens.
- The DeltaStreamer class is now generic on the type of part to save, and
  decoupled to make it easier to use on its own.
- Running agent-playground works on windows (credit: yahyasamet)
- The setup script works interactively (credit: kfiroo)
- Playground assistant messages CSS fix (credit: jamieday)
- Fix: promptMessageId is back on the generate/streamObject args type

## 0.2.5

- omit fileIds in saveMessages when none present (credit:mlshv)
- Add source as a first-class content type for assistants (unstable)
- Adds a `mockModel` utility for testing (that works in the default Convex
  runtime).
- Fixes async abort saving of messages.
- No longer saves the final delta when aborting a stream async.

## 0.2.4

- No longer fails previous messages by default when generating without a
  promptMessageId
- Fixes double-submitting the user prompt when using promptMessageId

## 0.2.3

- Reintroduces the `maxSteps` config for Agents / global config. This becomes
  the default when `stopWhen` is not provided.
- Supports a tool response in an assistant message
- Correctly handles providerOptions vs. providerMetadata in ser/de
- Fix up reasoning state (breaking but shouldn't be present anywhere)
- You can now pass `args` directly to `listMessages` instead of passing threadId
  & paginationOpts manually.
- useSmoothText is even smoother
- toUIMessage is much better - works in both directions with any ordering
- Only embeds the first 10k of characters for vector search.

## 0.2.2

- Add \_creationTime to UIMessage (number) to replace v4's createdAt
- Improves the playground debugging by enabling streaming
- Fixes .text in UIMessages when `text` wasn't set already
- Fixes skipping failed agent tool calls in toUIMessages
- Assume no stop when means only one step

## 0.2.1

- Defaults to consuming the stream when saving deltas, so you don't have to do
  `result.consumeStream()`. You can pass `returnImmediately: true` if you want
  to save deltas and also process the stream yourself.
- Agent name is now required.
- You can specify default `providerOption`s at the Agent level.
- The `agent` param in `ToolCtx` is now optional to make it easier to manually
  wrap tools before the agent is defined.

## 0.2.0 AI SDK v5 support

Adds support for the AI SDK v5, and associated versions of LLM providers. This
involves some breaking changes associated with the changes to the UI, but the
data at rest is backwards compatible.

- Supports LanguageModel: a string for gateway or LanguageModelV2.
- No longer returns lastMessageId when saving message, instead it returns all
  the messages it saved with all metadata.
- All saved messages are returned when generating / streaming text / objects.
  Not just the prompt message ID / order.
- Adds a `SmoothText` component that can be used to render streaming text.
- Generating / streaming will return a `promptMessageId` field, which is the
  message ID of the last message that was used as the prompt. This replaces the
  `messageId` field, which was confusing.
- There's a `.start` function you can use to call the AI SDK directly and still
  get all the message management benefits.
- More functions are supported without using an Agent class.
- The UIMessage is now based on the v5 UIMessage, and the MessageDoc is based on
  the ModelMessage. The data at rest has not changed - backwards compatible.
- Add a `.text` field to the toUIMessages return value (this is the UIMessage
  exported by the Agent library) to replace the `content` field.
- The `id` is no longer used / configurable when saving messages. Reach out if
  you were using it - the normal message ID should suffice.
- `maxRetries` option has been moved into a general `callSettings` config on
  Agent, and in general has been renamed to `stopWhen` in v5.
- Saving pending messages now requires passing status: "pending" instead of a
  top-level pending: true. Most people don't use this feature currently.
- A pending message is now created by default when generating / streaming text /
  objects, representing the message that is being generated. It will attempt to
  only create pending messages when it anticipates generating a response.
- On failure / abort, the pending message is updated with streaming contents.
- Breaking: the `thread` return value from `continueThread` no longer allows
  overriding the tools or usage handler at the thread level. You can still
  override the agent defaults at the call-site.

## 0.1.18

- definePlaygroundAPI uses the new interface functions
- Add generic types on UIMessages (credit: ethan-huo)
- Deleting returns the order range (credit: ethan-huo)
- Allow specifying a custom `ctx` type for use in tools created with
  `createTool`
- Fix resolution of `definePlaygroundApi`
- Fix: ReactNative can do optimistic updates even if it has crypto defined
- Fix: getMessageByIds correctly serializes non-user messages
- Fix: usage handler won't be overwritten with undefined.

## 0.1.17

- Importing `definePlaygroundAPI` from @convex-dev/agent directly
- Supports adding a file to the message history from an httpAction
- Fix: enforce storageOptions "none" in streamText (credit: fvaldes33)

## 0.1.16

- It's possible to call many agent functions directly from a workflow.
- Support calling generate/stream with the same `promptMessageId` multiple times
  and have it continue the generation, e.g. when maxSteps is 1.
- `asTextAction` and `asObjectAction` now return `order` and `warnings`.
- generating embeddings asynchronously is more efficient
- Deprecated: dropped long-deprecated args like `isTool`, and some
  `storageOptions.save*` options that have been replaced with alternatives.
- Breaking: `.id` on `toUIMessages` is now always the message's `_id`, not any
  custom id provided from the AI SDK. Shouldn't affect ~anyone.
- Fix embedding/vector argument to search messages
- Fix handling of `undefined` in streaming text
- Return the last agent name to the playground UI
- Validate the playground backend less frantically
- Allow passing null for userId arguments

## 0.1.15

- Agents can be dynamically created for the playground
- You can abort streaming messages by ID or message `order`
- You can request that `syncStreams` return aborted streamed messages, if you
  want to show those in your UI.
- They will have `msg.streaming === false` if they were aborted.
- Factored out functions so you don't have to have an agent to call:
  `saveMessages`, `getThreadMetadata`, `createThread`, `fetchContextMessages`,
  `listMessages`, `syncStreams`
- Improved the `ctx` type for the raw request handler and exposed more types
- Add `agentName` to `UIMessage`
- Saving messages returns the `order` of the last message saved.
- Fix: stream deletion is idempotent and cleanup is canceled if it's already
  deleted.

## 0.1.14

- Show reasoning before text in UI messages
- List un-named agents in the playground
- Expose delete functions for messages & threads on the Agent class
- Expose updating messages on the Agent class
- Expose the types for ThreadQuery, StreamArgs, and SyncStreamsReturnValue
- Fix thread title text search
- Fix loading state of pagination (peer bump)
- Fix user messages going from pending-> failed when using prompt with
  generateText repeatedly in a thread.

## 0.1.13

- Allow updating a thread's userId
- Auth is available in the `createTool` ctx.
- Add text search on thread titles.
- Add RAG example & docs

## 0.1.12

- Pass the final model & provider when storing messages, in case it was
  overriden at the thread/callsite level.

## 0.1.11

- Supports passing both a promptMessageId and messages, so you can pass context
  messages while also generating the propt message ahead of time in a mutation.
- Now includes an example of RAG using the Memory component.

## 0.1.10

- Fix object serialization
- Sources will be populated to non-tool results
- Deleting files will return the files actually deleted
- Agents without names will warn if used in the playground
- More graceful deletion of streams

## 0.1.9

- You can abort a stream asynchronously and have it stop writing deltas
  smoothly.
- The timeout for streaming deltas with no sign of life has been increased to 10
  minutes.
- Delete stream deltas automatically 5 min after the stream finishes.
- Fix: deleting threads asynchronously will clean up deltas.
- Fix: update the reasoning in the top-level message when streaming

## 0.1.8

- Support images in localhost by loading them locally and passing them to the
  LLM as raw data. (author: @julionav)
- Add `updateMessage` to the raw components.agent.messages API for patching
  existing message contents, status, and error details. (author: @julionav)
- Add extensions to support NodeNext bundling
- Fix: paginating over all users now works for more than one page
- Fix: streams are now deleted when deleting threads / user data

## 0.1.7

- Image and file handling! It now auto-saves large input messages, and has an
  API to save and get metadata about files, as well as automatic reference
  counting for files being used in messages, so you can vacuum unused files.
  Check out [examples/files-images](./example/convex/files), which also includes
  an example generating an image and saving it in messages one-shot.
- Adds a `rawRequestResponseHandler` argument to the Agent that is a good spot
  to log or save all raw request/responses if you're trying to debug model
  behavior, headers, etc.
- Centralizes the example model usage so you can swap models in one place.
- StorageOptions now takes a better argument name
  `saveMessages?: "all" | "none" | "promptAndOutput";`, deprecating
  `save{All,Any}InputMessages` and `saveOutputMessages`.
- Add `rawRequestResponseHandler` to the Agent definition, so you can log the
  raw request and response from the LLM.

### Deprecated

- The `files` field is deprecated in favor of `fileIds` in the message metadata.
  This wasn't really used before but it was possible folks discovered how to set
  it.

### Breaking

- The `steps` table is now gone. It will still be around in your backend, where
  you can inspect or clear it if you want, but it will not be written to, and
  the low-level APIs around saving steps alongside messages are gone. To get
  debug information, you can use the `rawRequestResponseHandler` and dump the
  request and response to your own debug table. Maybe conditional on some
  environment variable so you can turn it on/off for debugging.

## 0.1.6

- Fix pagination for the Agent messages when loading more
- Allow using useSmoothText in Next.js
- Fix: re-export `ToolCtx` in `@convex-dev/agent/react`

## 0.1.5

- APIs to get and update thread metadata on the agent / thread objects.
- Support generating embeddings asynchronously to save messages in mutations.
- Allow embedding generation to be done lazily by default.
- Build the project so it's compatible with composite and verbatim module syntax
- `useSmoothText` is even smoother
- Fix handling of file messages to include `filename` and `data` field instead
  of `file`.
- Fix bundling of api.d.ts to fix the `AgentComponent` type being `any`.
- More examples in the examples/ directory, that you can access from the root
  example
- Improve scripts for running the examples. See README.
- Starting to unify model definitions for examples so you only have to change it
  in one place to e.g. use grok.
- Better import hygiene for folks using `verbatimModuleSyntax`.

## 0.1.4

- Automatically pulls in the thread's userId when no userId is specified.
- Fixes bugs around duplicate content when streaming / using toUIMessages.
- `useSmoothText` is now even smoother with a stream rate that auto-adjusts.
- Defaults streaming chunks to sentence instead of word.

### Breaking

- The `userId` associated with the thread will automatically be associated with
  messages and tool calls, if no userId is passed at thread continuation or
  call-site. This is likely what you want, but in case you didn't, consider not
  setting a default userId for the thread and passing it in only when continuing
  the thread.
- The `searchMessage` and `textSearch` functions now take the more explicit
  parameter `searchAllMessagesForUserId` instead of `userId`.

## 0.1.3

- Allows you to pass `promptMessageId` to `agent.streamText`. This parameter
  allows you to create a message ahead of time and then generate the response
  separately, responding to that message.

## 0.1.2

- Added text delta streaming with `useThreadMessages` and
  `useStreamingThreadMessages` React hooks. See examples/chat-streaming for
  example usage.
- Also includes a `useSmoothText` hook and `optimisticallySendMessage` to get
  smooth streaming UI and immediate feedback when a user sends a msg.
- Adds a UIMessage type that is an AI SDK UIMessage with some extra fields for
  convenience, e.g. a stable key, order/stepOrder, streaming status.
- Allow listing threads without an associated userId in the playground.
- make stepOrder always increasing, for more predictable sorting of failed +
  non-failed messages.
- A reference to the agent is now passed to tool calls using the `createTool`
  utility.
- In more places, we aren't storing the AI SDK `id` unless explicitly passed in,
  and favoring the built-in Convex ID instead.
- The examples/ folder will become a better resource with more specific
  examples. For now, there's an index page when running the examples, that
  points to the text streaming and weather demos.
- There's now `listMessages` `saveMessage`, and `asSaveMessagesMutation` on the
  Agent. `listMessages` is compliant with the normal pagination API.

### Breaking

- `components.agent.messages.listMessagesByThreadId` is now `asc`ending by
  default! It'll have a type error to help you out. While you're at it, you can
  use the new `.listMessages` on the agent itself!
- `addStep` now returns the messages it created instead of a step. This is not
  likely to be called by clients directly. It's mostly used internally.
- `toUIMessages` has been moved to the `@convex-dev/agent/react` import
  entrypoint.

## 0.1.1

- The file api has been improved to allow for upserting files more correctly.
  You can use it to track images and files in messages, and have a cron that
  queries for images that can be safely deleted. When adding it to a message,
  call `addFile`, `useExistingFile`, or `copyFile` to get the `fileId` and add
  it to the message metadata. When the message is deleted, it will delete the
  file (if it has the last reference to it).
- Added an example for passing in images to LLMs.
- Embeddings of length 1408 are now supported.

## 0.1.0

- UI Playground, to host locally or embed into your app.
  - On the left panel it has a dropdown to select a users, then lists the user's
    treads
  - In the middle you can see the thread's messages and tool calls, as well as
    send new messages in the thread:
    - Configurable context & message saving options
    - Play with the system prompt for rapid prototyping.
  - On the right you can see the selected message's details, as well as fetch
    contextual messages to investigate what messages would get fetched for that
    message, with configurable ContextOptions.
  - Use the [hosted version](https://convex.github.io/agent/) or run it locally
    with `npx @convex-dev/agent-playground` - uses Vite internally for now.
  - API key management (to authenticate into the UI Playground)
- The `order` and `stepOrder` is now well defined: each call to something like
  `generateText` will be on the next "order" and each message generated from it
  will have increasing "subOrder" indexes.
- Adds a function to turn MessageDoc[] into UIMessage[].
- Eliminates an index to reduce storage cost per-message.
- The README is a better resource.

### Breaking

- `agent.fetchContextMessages` now returns `MessageDoc` instead of a
  `CoreMessage` objects.
- `isTool` configuration for context has been changed to `excludeToolMessages` -
  where `false`/`undefined` is the default and includes tool messages, and
  `true` will only return user/assistant messages.
- Reorganization of API (split `agent.messages.*` into `agent.threads.*`,
  `agent.messages.*`, `agent.files.*`, and `agent.users.*`.
- Parameters like `parentMessageId` have generally been renamed to
  `promptMessageId` or `beforeMessageId` or `upToAndIncludingMessageId` to
  better clarify their use for things like using an existing message as a prompt
  or searching context from before a message, or fetching messages up to and
  including a given message. The `generate*` / `stream*` functions can take a
  `promptMessageId` instead of a `prompt` / `messages` arg now.
- Calls to steps and objects now take a parentMessageId instead of messageId
  parameter, as this is the true meaning of parent message (the message being
  responded to).

### Deprecated

- The `steps` table is going away, to be replaced with a callback where you can
  dump your own comprehensive debug information if/when you want to. As such,
  the `stepId` field isn't returned on messages.
- The `parentMessageId` field is no longer exposed. Its purpose is now filled by
  the order & stepOrder fields: each message with the same order is a child of
  the message at stepOrder 0.

## 0.0.16

- Fixes a bug with providing out-of-order tool messages in the prompt context.
  (author: @apostolisCodpal)

## 0.0.15

- You can pass tools at the agent definition, thread definition, or per-message
  call, making it easier to define tools at runtime with runtime context.

- README improvements

### Breaking Changes

- `getEmbeddings` has been renamed to `generateEmbeddings`

### Deprecated

- Passing `ConfigOptions` and `StorageOptions` should now be passed as separate
  parameters via `configOptions` and `storageOptions`. e.g. for `generateText`
  `{ prompt }, { contextOptions: { recentMessages: 10 } }` instead of
  `{ prompt, recentMessages: 10 }`

## 0.0.14

- There is now a usageHandler you can specify on the Agent definition, thread,
  or per-message that can log or save token usage history.

- The model and provider are being stored on the messages table, along with
  usage, warnings, and other fields previously hidden away in the steps table.

### Bug fixes

- The agent name is now correctly propagating to the messages table for non-user
  messages.

### Deprecated

- parentThreadIds is deprecated, as it wasn't merging histories and the desire
  to do so should have a message as its parent to make the history behavior
  clear.
