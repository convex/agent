// Passes stored docs to the package's helpers and hooks, compiled with
// `exactOptionalPropertyTypes` on (#681).
import {
  docsToModelMessages,
  extractText,
  fromUIMessages,
  isTool,
  sorted,
  toModelMessage,
  toUIMessages,
  type Agent,
  type MessageDoc,
  type ThreadDoc,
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

declare const uiMessages: UIMessage[];
declare const thread: ThreadDoc;
void fromUIMessages(uiMessages, { threadId: "t", userId: thread.userId });

type Decision = Parameters<
  Agent["respondToToolCallApprovals"]
>[1]["decisions"][number];
declare const reason: string | undefined;
export const decision: Decision = { approvalId: "a", approved: false, reason };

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
export function ExactOptionalHooks() {
  useThreadMessages(
    listMessageDocs,
    { threadId: "t" },
    { initialNumItems: 10 },
  );
  useUIMessages(listUIMessages, { threadId: "t" }, { initialNumItems: 10 });
}
