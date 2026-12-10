/// <reference types="vite/client" />

import { describe, expect, test } from "vitest";
import { storeFile } from "./files.js";
import { components, initConvexTest } from "./setup.test.js";

// sha256("hello") in hex and base64
const HELLO_SHA256 =
  "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";
const HELLO_SHA256_BASE64 = "LPJNul+wow4m6DsqxbninhsWHlwfp0JecwQzYpOLmCQ=";

describe("storeFile", () => {
  test("throws a clear error when a reused file is missing from storage", async () => {
    const ctx = {
      runAction: async () => null,
      runMutation: async () => ({
        fileId: "existing-file",
        storageId: "existing-storage",
      }),
      storage: {
        getUrl: async () => null,
      },
    } as unknown as Parameters<typeof storeFile>[0];
    const component = {
      files: { useExistingFile: {}, addFile: {} },
    } as unknown as Parameters<typeof storeFile>[1];

    await expect(storeFile(ctx, component, new Blob(["x"]))).rejects.toThrow(
      "File not found in storage: existing-storage",
    );
  });

  test("cleans its losing blob before an existing URL read fails", async () => {
    const deleted: string[] = [];
    let mutationCount = 0;
    const ctx = {
      runAction: async () => null,
      runMutation: async () => {
        mutationCount++;
        return mutationCount === 1
          ? null
          : { fileId: "existing-file", storageId: "existing-storage" };
      },
      storage: {
        store: async () => "new-storage",
        getMetadata: async () => null,
        getUrl: async () => null,
        delete: async (storageId: string) => {
          deleted.push(storageId);
        },
      },
    } as unknown as Parameters<typeof storeFile>[0];
    const component = {
      files: { useExistingFile: {}, addFile: {} },
    } as unknown as Parameters<typeof storeFile>[1];

    await expect(storeFile(ctx, component, new Blob(["x"]))).rejects.toThrow(
      "File not found in storage: existing-storage",
    );
    expect(deleted).toEqual(["new-storage"]);
  });

  test.each([HELLO_SHA256, HELLO_SHA256.toUpperCase()])(
    "stores a blob under its sha256 %s",
    async (sha256) => {
      const t = initConvexTest();
      const { text, hash } = await t.action(async (ctx) => {
        const { file } = await storeFile(
          ctx,
          components.agent,
          new Blob(["hello"]),
          { sha256 },
        );
        return {
          text: await (await ctx.storage.get(file.storageId))?.text(),
          hash: file.hash,
        };
      });
      expect(text).toBe("hello");
      expect(hash).toBe(HELLO_SHA256);
    },
  );

  test.each([HELLO_SHA256, undefined])(
    "has storage verify the blob's own digest when sha256 is %s",
    async (sha256) => {
      const t = initConvexTest();
      const options: unknown[] = [];
      await t.action(async (ctx) => {
        const store = ctx.storage.store.bind(ctx.storage);
        ctx.storage.store = (blob, opts) => {
          options.push(opts);
          return store(blob, opts);
        };
        await storeFile(ctx, components.agent, new Blob(["hello"]), {
          sha256,
        });
      });
      expect(options).toEqual([{ sha256: HELLO_SHA256_BASE64 }]);
    },
  );

  test.each([HELLO_SHA256_BASE64, ""])(
    "rejects a blob whose sha256 is %j",
    async (sha256) => {
      const t = initConvexTest();
      await expect(
        t.action(async (ctx) => {
          await storeFile(ctx, components.agent, new Blob(["hello"]), {
            sha256,
          });
        }),
      ).rejects.toThrow("sha256 mismatch");
    },
  );

  test("rejects a sha256 that names another file instead of handing that file back", async () => {
    const t = initConvexTest();
    const outcome = await t.action(async (ctx) => {
      const { file: existing } = await storeFile(
        ctx,
        components.agent,
        new Blob(["private contents"], { type: "text/plain" }),
        { filename: "notes.txt" },
      );
      const store = (contents: string, sha256: string) =>
        storeFile(
          ctx,
          components.agent,
          new Blob([contents], { type: "text/plain" }),
          { filename: "notes.txt", sha256 },
        );
      let forged;
      try {
        const { file } = await store("anything", existing.hash);
        forged = {
          sameFile: file.fileId === existing.fileId,
          text: await (await ctx.storage.get(file.storageId))?.text(),
        };
      } catch (error) {
        forged = { error: (error as Error).message };
      }
      const { file: honest } = await store("private contents", existing.hash);
      return { forged, honestReuse: honest.fileId === existing.fileId };
    });
    expect(outcome).toEqual({
      forged: { error: expect.stringContaining("sha256 mismatch") },
      honestReuse: true,
    });
  });
  test("stores identical blobs one at a time, and different ones together", async () => {
    // Forty saves of one hash each patch the same `files` row. Run together
    // on a deployment, Convex's retries of that write conflict run out.
    const inFlight = new Map<string, number>();
    const most = new Map<string, number>();
    let stored = 0;
    const ctx = {
      runAction: async () => null,
      runMutation: async (_ref: unknown, args: { hash: string }) => {
        const now = (inFlight.get(args.hash) ?? 0) + 1;
        inFlight.set(args.hash, now);
        most.set(args.hash, Math.max(most.get(args.hash) ?? 0, now));
        await new Promise((resolve) => setTimeout(resolve, 1));
        inFlight.set(args.hash, now - 1);
        return { fileId: `file-${args.hash}`, storageId: `s-${args.hash}` };
      },
      storage: {
        store: async () => `new-${stored++}`,
        getUrl: async (id: string) => `https://files.test/${id}`,
        delete: async () => {},
      },
    } as unknown as Parameters<typeof storeFile>[0];
    const component = {
      files: { useExistingFile: {}, addFile: {} },
    } as unknown as Parameters<typeof storeFile>[1];
    const files = await Promise.all([
      ...Array.from({ length: 40 }, () =>
        storeFile(ctx, component, new Blob(["same"])),
      ),
      storeFile(ctx, component, new Blob(["other"])),
    ]);
    expect({
      files: new Set(files.map((f) => f.file.fileId)).size,
      mostAtOnce: [...most.values()],
    }).toEqual({ files: 2, mostAtOnce: [1, 1] });
  });

  test("stores a blob after an identical one failed", async () => {
    // The first save takes 5 ms to fail. The second save must start after
    // that, and must still run.
    const events: string[] = [];
    let calls = 0;
    const ctx = {
      runAction: async () => null,
      runMutation: async () => {
        const call = calls++;
        events.push(`start ${call}`);
        if (call === 0) {
          await new Promise((resolve) => setTimeout(resolve, 5));
          events.push("fail 0");
          throw new Error("first save failed");
        }
        return { fileId: "file", storageId: "storage" };
      },
      storage: { getUrl: async () => "https://files.test/storage" },
    } as unknown as Parameters<typeof storeFile>[0];
    const component = {
      files: { useExistingFile: {}, addFile: {} },
    } as unknown as Parameters<typeof storeFile>[1];
    const saves = await Promise.allSettled([
      storeFile(ctx, component, new Blob(["same"])),
      storeFile(ctx, component, new Blob(["same"])),
    ]);
    expect(events).toEqual(["start 0", "fail 0", "start 1"]);
    // Either call may finish hashing first, so either may be the one to fail.
    expect(saves.map((save) => save.status).sort()).toEqual([
      "fulfilled",
      "rejected",
    ]);
  });
});
