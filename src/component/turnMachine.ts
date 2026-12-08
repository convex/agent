import { v } from "convex/values";
// The agent package's own copy of @convex-dev/state-machines, which is not on
// npm yet. See src/vendor/state-machines/README.md.
import {
  defineMachine,
  defineMachines,
  type Machines,
} from "../vendor/state-machines/index.js";
import {
  internalMutation,
  internalQuery,
  mutation,
  type MutationCtx,
} from "./_generated/server.js";
import type { Id } from "./_generated/dataModel.js";
import schema, { vContinuation, vTurnOutcome } from "./schema.js";

/**
 * The lifecycle of a turn, the durable reply to one prompt. The rules are
 * data: `turnDiagram` draws them, and `moveTurn` is the only way the
 * component changes a turn's `state`.
 */
export const turnMachine = defineMachine(
  schema,
  {
    name: "turn",
    table: "turns",
    // No history: a turn's steps are already in the thread's messages.
    history: false,
    callers: { component: "Only the agent component moves a turn." },
    events: {
      component: {
        // `send` in generations.ts makes the turn and schedules its job.
        STARTED: {},
        // A step's save found approval requests in the model's output.
        ASKED_FOR_APPROVAL: { requestMessageId: v.id("messages") },
        // An approval named the action that continues the turn.
        CONTINUATION_NAMED: { continuation: vContinuation },
        // A new run of the job: a retry, or the continuation of an approval.
        RUN_SCHEDULED: {},
        ENDED: { outcome: vTurnOutcome },
        // A failed turn a newer turn replaced, or whose prompt was deleted.
        FAILURE_RELABELLED: {
          kind: v.union(v.literal("replaced"), v.literal("deleted")),
        },
      },
    },
    guards: {
      endedAsFailed: "Only a turn that ended as failed can do that.",
    },
    states: {
      start: { on: { STARTED: { to: "live" } } },
      live: {
        on: {
          ASKED_FOR_APPROVAL: { to: "waiting", effect: "wait" },
          RUN_SCHEDULED: {},
          ENDED: { to: "ended", effect: "end" },
        },
      },
      waiting: {
        on: {
          CONTINUATION_NAMED: { effect: "nameContinuation" },
          RUN_SCHEDULED: { to: "live" },
          ENDED: { to: "ended", effect: "end" },
        },
      },
      ended: {
        on: {
          RUN_SCHEDULED: { to: "live", guard: "endedAsFailed" },
          FAILURE_RELABELLED: { guard: "endedAsFailed", effect: "relabel" },
          // A turn that ended is ended again with the later outcome, as when
          // a retry finds a failed turn out of retries.
          ENDED: { effect: "end" },
        },
      },
    },
  },
  {
    callers: { component: () => true },
    guards: {
      endedAsFailed: (_ctx, { state }) =>
        state.kind === "ended" && state.outcome.kind === "failed",
    },
    effects: {
      wait: async (_ctx, { event }) => ({
        kind: "waiting" as const,
        requestMessageId: event.requestMessageId,
      }),
      nameContinuation: async (_ctx, { state, event }) => ({
        ...state,
        continuation: event.continuation,
      }),
      end: async (_ctx, { event }) => ({
        kind: "ended" as const,
        outcome: event.outcome,
      }),
      relabel: async (_ctx, { state, event }) => ({
        kind: "ended" as const,
        outcome: { ...state.outcome, kind: event.kind },
      }),
    },
  },
);

// `streamingMessages.state` is a union tagged with `kind` that no machine
// moves yet, so the catalog is told to leave it alone.
export const machines: Machines<typeof schema, "streamingMessages.state"> =
  defineMachines(schema, [turnMachine], {
    mutation,
    internalMutation,
    internalQuery,
    notMachines: ["streamingMessages.state"],
  });

type TurnEvent = Parameters<typeof turnMachine.send>[2];

/**
 * Sends a turn an event and throws if the machine refuses it. A refusal here
 * is a bug in the component, since the component is the only caller.
 */
export async function moveTurn(
  ctx: MutationCtx,
  turnId: Id<"turns">,
  event: TurnEvent,
) {
  const result = await turnMachine.send(ctx as never, turnId, event);
  if (result.status !== "done") {
    throw new Error(
      `Turn ${turnId} refused ${event.type}: ${result.reasons.join(" ")}`,
    );
  }
}
