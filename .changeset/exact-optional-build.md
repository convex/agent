---
"@convex-dev/agent": patch
---

The package is now built with `exactOptionalPropertyTypes` on, so its published
types write every optional field the same way, as `name?: T`. An app that sets
the option can pass the package's own types to its own functions without the
mismatches fixed one at a time before.

For an app with the option on, exported types that come from validators, such as
`MessageDoc`, no longer accept a field set to `undefined` when you build one by
hand. Leave the field out. Apps without the option see no type change.

Inside the package, objects that used to carry a key set to `undefined` now
leave the key out. Stored documents and function arguments are unchanged, since
Convex already dropped those keys.
