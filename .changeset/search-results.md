---
"@convex-dev/agent": patch
---

Text search no longer returns failed or stopped replies. Since failed and
stopped streamed replies keep the partial text the user saw, text search used to
hand that abandoned text to the model as history. Text hits, vector hits and the
messages around them now all return only successful messages, the status rule
the recent window uses, and leave out tool messages. Text search filters by
status in its index, so failed rows no longer use up its `limit`.

A message saved with an embedding but no text, such as an image with a stored
embedding, is still found by vector search.

A prompt with no text, such as an image alone, no longer fails the generation
with `No text to search` when text or vector search is on. Vector search still
runs when the prompt message has a stored embedding; with neither text nor an
embedding, nothing is searched and the generation runs with the recent messages.

Search results from `searchOtherThreads` keep each thread's messages together
and in order, with threads ordered by their best hit, instead of interleaving
turns from different threads by order. When there are more hits than `limit`,
the best-ranked hits are kept rather than the oldest.
