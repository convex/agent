import { expect, test, vi } from "vitest";
import { api, components } from "./_generated/api.js";
import { createThread } from "@convex-dev/agent";
import * as utils from "./utils.js";
import { initConvexTest } from "./setup.test.js";

test("Agent createThread", async () => {
  const t = initConvexTest();

  const threadId = await t.run(async (ctx) => {
    return await createThread(ctx, components.agent, {
      title: "Hello, world!",
    });
  });
  const thread = await t.query(components.agent.threads.getThread, {
    threadId,
  });
  expect(thread).toMatchObject({
    title: "Hello, world!",
  });
});

test("a thread's details are for its owner only", async () => {
  const t = initConvexTest();
  const { mine, theirs } = await t.run(async (ctx) => ({
    mine: await createThread(ctx, components.agent, {
      userId: await utils.getAuthUserId(ctx),
      title: "Mine",
    }),
    theirs: await createThread(ctx, components.agent, {
      userId: "alice",
      title: "Theirs",
    }),
  }));
  const details = (threadId: string) =>
    t.query(api.threads.getThreadDetails, { threadId });
  expect((await details(mine)).title).toBe("Mine");
  await expect(details(theirs)).rejects.toThrow("Unauthorized");
  const signedOut = null as unknown as string;
  vi.spyOn(utils, "getAuthUserId").mockResolvedValueOnce(signedOut);
  await expect(details(mine)).rejects.toThrow("Unauthorized");
});
