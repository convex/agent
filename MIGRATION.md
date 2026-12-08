# Upgrading a durable beta: 0.7.12-beta.0 to 0.7.12-beta.1

These steps are written for a coding agent to follow. They apply only to an app
that runs `@convex-dev/agent@0.7.12-beta.0` and has used durable generations,
where `saveMessage` is called with `generate`. An app on 0.7.11 or earlier has
no `turns` rows and can skip to step 3.

A turn is the durable reply to one prompt. 0.7.12-beta.0 saved each turn as a
row in the component's `turns` table with a `status` field. 0.7.12-beta.1 keeps
the lifecycle in a `state` field. Convex checks existing rows against the new
schema on deploy, so a deploy over beta.0 rows fails with:

```
Schema validation failed in component "agent".
Document with ID "..." in table "turns" does not match the schema:
Object is missing the required field `state`.
```

The fix is to empty the component's `turns` table before the deploy. Messages
and threads are kept. Clearing the table has these effects on replies that
beta.0 started:

- A reply still running when the table is cleared can't save its next step.
  Wait for running replies to finish before clearing the table.
- A reply waiting for a tool approval, or a failed reply waiting for
  `retryGeneration`, can't continue. `retryGeneration` returns `false` for it.
  Send the prompt again, or regenerate it.
- Finished replies are unaffected, and their threads take new prompts.

## 1. Find the component's name

Read `convex/convex.config.ts`. `app.use(agent)` installs the component as
`agent`. `app.use(agent, { name: "support" })` installs it as `support`. Use
that name wherever a command below says `agent`.

## 2. Empty the `turns` table in every deployment

Do this before deploying the new version, once per deployment that has run
beta.0: each developer's dev deployment, preview deployments and production. Ask
the user before running the production command.

```bash
: > empty.jsonl
npx convex import --table turns --replace --component agent -y empty.jsonl
# Production:
npx convex import --table turns --replace --component agent -y --prod empty.jsonl
```

Check that it is empty:

```bash
npx convex data turns --component agent
# There are no documents in this table.
```

In production, deploy soon after: a durable reply that beta.0 starts between the
two commands writes a new `turns` row, and the deploy fails again until the
table is emptied again.

## 3. Install and deploy

```bash
npm install @convex-dev/agent@0.7.12-beta.1 convex@^1.48.0 convex-helpers@^0.1.128
npx convex dev --once   # or: npx convex deploy
```

`convex` 1.48 or newer and `convex-helpers` 0.1.128 or newer are required: the
component stores large tool results from a mutation, which older `convex`
versions don't allow. No application code changes: `saveMessage`,
`generateAction`, `retryGeneration`, `createTool` and the React hooks keep their
signatures.

## 4. Delete the old `records` rows

beta.0 saved each mutation tool call's result in a `records` table. beta.1
doesn't have the table, and the old rows are never read. Some rows own stored
files, and the component frees a file only when nothing owns it. After the
deploy, run the component's cleanup in every deployment that ran beta.0. It
deletes the rows in batches and releases their files:

```bash
npx convex run --component agent migrations:dropBetaRecords
# Production:
npx convex run --component agent --prod migrations:dropBetaRecords
rm empty.jsonl
```

Don't empty `records` with `npx convex import --replace`: that deletes the
rows without releasing their files.

## 5. Verify

Send a prompt on a thread that existed before the upgrade and on a new one, and
check that both replies finish. Then check that new turn rows carry `state`:

```bash
npx convex data turns --component agent --limit 1
```

## Behavior that changed

- A tool result saved from an action keeps its value in file storage when the
  value is over 256 KiB, or when the message's files and tool results together
  would keep more than 512 KiB inline: a text, JSON or error result's whole
  value, and each long text part of a `content` result. Sizes are the bytes
  Convex counts for a document. The saved output has an empty value and the
  file's URL in `providerOptions.convexAgent.storedValue`. The model still
  receives the full value. A result saved from a mutation or a workflow step
  stays inline.
- UI code that reads a tool part's `output` sees the empty value for these
  results, while the reply streams and after it is saved. The file's URL is in
  the part's `resultProviderMetadata.convexAgent.storedValue`.
- Each tool result in a step is saved as a tool message of its own. beta.0
  saved a step's results together in one tool message.

---

# Migration Guide: v0.6.x to v0.7.0 (AI SDK v7)

`@convex-dev/agent` v0.7 uses AI SDK 7 at runtime. Existing messages saved by
v0.6 remain readable; applications must update their AI SDK runtime and
provider packages together.

## 1. Update Node.js and dependencies

Agent v0.7 requires Node.js 22 or newer.

```bash
pnpm add @convex-dev/agent@^0.7.0 ai@^7.0.0 \
  @ai-sdk/provider@^4.0.0 @ai-sdk/provider-utils@^5.0.0
```

Update official provider packages to v4:

```bash
pnpm add @ai-sdk/openai@^4.0.0 @ai-sdk/anthropic@^4.0.0 \
  @ai-sdk/google@^4.0.0 @ai-sdk/groq@^4.0.0
```

Update third-party providers to releases that support AI SDK 7. If your
application uses `@convex-dev/rag` with Agent, use an AI SDK 7-compatible RAG
release (0.7.6 or newer).

Avoid installing with `--force`. Mixed AI SDK major versions can compile
against incompatible model, tool, and message types.

## 2. Rename top-level `system` to `instructions`

Agent continues to accept `system` temporarily, but it is deprecated. Use
`instructions` for top-level model guidance:

```typescript
const agent = new Agent(components.agent, {
  languageModel: openai("gpt-5"),
  instructions: "You are a helpful assistant.",
});

await agent.generateText(ctx, { threadId }, {
  prompt: "Hello",
  instructions: "Answer concisely.",
});
```

Stored system messages remain supported. Passing system messages in assembled
history requires `allowSystemInMessages: true`.

## 3. Update AI SDK types and callbacks

Agent's generation, streaming, tool, usage, warning, and provider types now
come from AI SDK 7. Re-run TypeScript after updating dependencies and fix
custom callbacks or wrappers that depend on AI SDK 6 types.

In particular:

- Use `mediaType` for AI SDK image and file parts.
- Update custom tools and provider options to their AI SDK 7 forms.
- Review code that consumes usage, warnings, response metadata, or step
  results; these now use AI SDK 7 shapes.

Agent still supports `maxSteps`; `stopWhen` remains the preferred AI SDK API.

## 4. Existing data and streamed files

No message-data migration is required. Agent reads messages saved by v0.6 and
writes new streams in the AI SDK 7 `UIMessageChunk` format. The stream reader
uses one reducer for the v0.6-compatible subset and the v0.7 superset.

This release does not offload every oversized inline file encoding. Top-level
`ArrayBuffer` image/file inputs and URL-backed files continue to work.
Reasoning files, nested tool-result files, and tagged/base64/data-URL payloads
will gain durable offloading separately.

## 5. Verify

```bash
pnpm exec tsc --noEmit
pnpm test
```

See the [AI SDK migration guides](https://ai-sdk.dev/docs/migration-guides)
for upstream breaking changes.

---

## More Information

- [AI SDK v7 Migration Guide](https://ai-sdk.dev/docs/migration-guides/migration-guide-7-0)
- [Convex Agent Documentation](https://docs.convex.dev/agents)

## Earlier migration: v0.3.x to v0.6.0 (AI SDK v6)

An earlier version of this guide to transition from AI SDK v5 to v6 can be found here:

https://github.com/convex/agent/blob/2ac74487d69462b6575e21526e09d52a9371c578/MIGRATION.md
