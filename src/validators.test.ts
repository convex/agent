import type { FinishReason } from "ai";
import type { GenericId, Infer } from "convex/values";
import { expectTypeOf, test } from "vitest";
import type { ContextOptions, StorageOptions } from "./vercel/client/types.js";
import {
  vContextOptions,
  vFinishReason,
  vMessageDoc,
  vStorageOptions,
} from "./validators.js";
import type { Doc } from "./component/_generated/dataModel.js";

expectTypeOf<Infer<typeof vContextOptions>>().toExtend<ContextOptions>();
expectTypeOf<ContextOptions>().toExtend<Infer<typeof vContextOptions>>();

expectTypeOf<Infer<typeof vStorageOptions>>().toExtend<StorageOptions>();
expectTypeOf<StorageOptions>().toExtend<Infer<typeof vStorageOptions>>();

expectTypeOf<FinishReason>().toExtend<Infer<typeof vFinishReason>>();

type MessageBasedOnSchema = IdsToStrings<
  Omit<
    Doc<"messages">,
    | "files"
    | "stepId"
    | "parentMessageId"
    | "textLengths"
    | "streamId"
    | "generationId"
    | "fillFrom"
    | "filledFrom"
    | "turnId"
    | "step"
    | "turnPrompt"
    | "answer"
    | "replyKey"
    | "stepRecord"
    | "toolOutput"
  >
>;
expectTypeOf<Infer<typeof vMessageDoc>>().toEqualTypeOf<MessageBasedOnSchema>();
expectTypeOf<MessageBasedOnSchema>().toEqualTypeOf<Infer<typeof vMessageDoc>>();

test("noop", () => {});

type IdsToStrings<T> =
  T extends GenericId<string>
    ? string
    : T extends (infer U)[]
      ? IdsToStrings<U>[]
      : T extends ArrayBuffer
        ? ArrayBuffer
        : T extends object
          ? { [K in keyof T]: IdsToStrings<T[K]> }
          : T;
