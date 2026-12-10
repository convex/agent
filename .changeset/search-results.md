---
"@convex-dev/agent": patch
---

Text search no longer returns failed or stopped replies. Since failed and
stopped streamed replies keep the partial text the user saw, text search used
to hand that abandoned text to the model as history. Text hits, vector hits and
the messages around them now all return only successful, non-tool messages,
the same messages the recent window reads.

A prompt with no text, such as an image alone, no longer fails the generation
with `No text to search` when text or vector search is on. It searches nothing
and the generation runs with the recent messages.

Search results from `searchOtherThreads` keep each thread's messages together
and in order, with threads ordered by their best hit, instead of interleaving
turns from different threads by order. When there are more hits than `limit`,
the best-ranked hits are kept rather than the oldest.
