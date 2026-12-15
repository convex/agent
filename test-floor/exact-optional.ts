// The package's own types must fit its own helpers and hooks when the app
// sets `exactOptionalPropertyTypes` (#681). tsconfig.exact-optional.json
// compiles this file with that option on. Each call passes a type the package
// exports to a function the package exports, so a parameter type that drops
// `| undefined` from an optional field fails here.
import {
  docsToModelMessages,
  extractText,
  isTool,
  sorted,
  toModelMessage,
  toUIMessages,
  type MessageDoc,
  type UIMessage,
} from "@convex-dev/agent";
import { useThreadMessages, useUIMessages } from "@convex-dev/agent/react";
import type { FunctionReference, PaginationResult } from "convex/server";

declare const doc: MessageDoc;
declare const docs: MessageDoc[];
if (doc.message) {
  extractText(doc.message);
  isTool(doc.message);
  toModelMessage(doc.message);
}
toUIMessages(docs);
docsToModelMessages(docs);
sorted(docs);

type ListArgs = {
  threadId: string;
  paginationOpts: { numItems: number; cursor: string | null };
};
declare const listMessageDocs: FunctionReference<
  "query",
  "public",
  ListArgs,
  PaginationResult<MessageDoc>
>;
declare const listUIMessages: FunctionReference<
  "query",
  "public",
  ListArgs,
  PaginationResult<UIMessage>
>;
// If the hook's query type rejects `MessageDoc` or `UIMessage`, its args
// parameter narrows to "skip" and `{ threadId }` fails to typecheck.
export function ExactOptionalHooks() {
  useThreadMessages(
    listMessageDocs,
    { threadId: "t" },
    { initialNumItems: 10 },
  );
  useUIMessages(listUIMessages, { threadId: "t" }, { initialNumItems: 10 });
}
