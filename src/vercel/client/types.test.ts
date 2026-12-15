import { omitUndefined } from "../../shared.js";
import type { LanguageModelV3, LanguageModelV4 } from "@ai-sdk/provider";
import type { InferToolOutput, Tool } from "ai";
import { makeFunctionReference, type FunctionReference } from "convex/server";
import { expectTypeOf, test } from "vitest";
import { z } from "zod/v4";
import { createTool, type Agent, type OnSaveMessagesArgs } from "../index.js";
import type { startGeneration } from "./start.js";
import type { AgentPrompt, Config } from "./types.js";

expectTypeOf<{ languageModel: string }>().toExtend<Config>();
expectTypeOf<{ languageModel: LanguageModelV4 }>().toExtend<Config>();
expectTypeOf<{ languageModel: LanguageModelV3 }>().not.toExtend<Config>();

type OnSave = Config["onSaveMessages"];
type Hook<Visibility extends "public" | "internal"> = FunctionReference<
  "mutation",
  Visibility,
  OnSaveMessagesArgs
>;
expectTypeOf<Hook<"internal">>().toExtend<OnSave>();
expectTypeOf<Hook<"public">>().not.toExtend<OnSave>();

expectTypeOf<{ model: string }>().toExtend<AgentPrompt>();
expectTypeOf<{ model: LanguageModelV4 }>().toExtend<AgentPrompt>();
expectTypeOf<{ model: LanguageModelV3 }>().not.toExtend<AgentPrompt>();

type Started<T> = Awaited<ReturnType<typeof startGeneration<T>>>["args"];
type Variants = { mode: "a"; a: number } | { mode: "b"; b: string };
expectTypeOf<
  Extract<Started<Variants>, { mode: "a" }>["a"]
>().toEqualTypeOf<number>();
expectTypeOf<
  Extract<Started<Variants>, { mode: "b" }>["b"]
>().toEqualTypeOf<string>();

type Digit = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9";
type ManyModelIds = `provider/model-${Digit}${Digit}${Digit}`;
type StartArgs<T> = Parameters<typeof startGeneration<T>>[2];
declare const _agent: Agent;
type AgentStartArgs<T extends object> = Parameters<
  typeof _agent.start<undefined, T>
>[1];
expectTypeOf<{ model: ManyModelIds }>().toExtend<
  StartArgs<{ model: ManyModelIds }>
>();
expectTypeOf<{ model: ManyModelIds }>().toExtend<
  AgentStartArgs<{ model: ManyModelIds }>
>();
expectTypeOf<{ model: LanguageModelV3 }>().not.toExtend<
  StartArgs<{ model: LanguageModelV3 }>
>();
type ModelOrDefault =
  | { kind: "override"; model: ManyModelIds }
  | { kind: "default" };
expectTypeOf<ModelOrDefault>().toExtend<StartArgs<ModelOrDefault>>();
type V3OrDefault =
  | { kind: "override"; model: LanguageModelV3 }
  | { kind: "default" };
expectTypeOf<V3OrDefault>().not.toExtend<StartArgs<V3OrDefault>>();
expectTypeOf<{ model: LanguageModelV3 }>().not.toExtend<
  AgentStartArgs<{ model: LanguageModelV3 }>
>();

const place = makeFunctionReference<"mutation">(
  "orders:place",
) as unknown as FunctionReference<
  "mutation",
  "internal",
  { item: string; userId?: string },
  { orderId: string }
>;
const outputOf = <T extends Tool>(_tool: T) =>
  expectTypeOf<InferToolOutput<T>>();
outputOf(
  createTool({
    inputSchema: z.object({ item: z.string() }),
    mutation: place,
    mutationArgs: ({ item }, { userId }) => omitUndefined({ item, userId }),
  }),
).toEqualTypeOf<{ orderId: string }>();
createTool({ inputSchema: z.object({ item: z.string() }), mutation: place });
// @ts-expect-error The input lacks the mutation's args: map them with `mutationArgs`.
createTool({ inputSchema: z.object({ name: z.string() }), mutation: place });

test("noop", () => {});
