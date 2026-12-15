// A stored message must be accepted by the helpers that read one when the
// app sets `exactOptionalPropertyTypes` (#681). tsconfig.exact-optional.json
// compiles this file with that option on.
import { extractText, isTool, type MessageDoc } from "@convex-dev/agent";

declare const doc: MessageDoc;
if (doc.message) {
  extractText(doc.message);
  isTool(doc.message);
}
