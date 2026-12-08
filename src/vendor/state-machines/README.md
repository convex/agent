# Vendored: @convex-dev/state-machines

These files are copied, unchanged, from
[convex/state-machines](https://github.com/convex/state-machines) at commit
`7858003` (version 0.1.2). The library is not on npm yet, so the agent package
ships its own copy.

`src/component/turnMachine.ts` is the only file that imports it. It uses
`defineMachine` and `defineMachines` from `client/machine.ts`, with history off,
so the library's own component is not installed and none of its tables exist in
an app.

Copied files:

- `client/index.ts`, `client/machine.ts`, `client/mermaid.ts`
- `component/schema.ts`, for the `entry` validator `machine.ts` imports
- `component/_generated/component.ts`, for the `ComponentApi` type
- `LICENSE` (Apache-2.0)

`index.ts` is the one file written here. It re-exports `client/index.ts`.

To update, copy the same files from a newer commit and change the commit above.
When the library is published, delete this directory, add
`@convex-dev/state-machines` to `dependencies`, and change the import in
`turnMachine.ts`.
