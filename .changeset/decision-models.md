---
"@convex-dev/agent": patch
---

Add experimental decision models: `experimental_decisionModel`,
`agent.experimental_decide`, `experimental_listDecisions` and
`experimental_correctDecision`, with their types, and with decisions stored in
the thread (#537). `convexGateway.decisionModel` from
`@convex-dev/ai-sdk-provider` 0.3.1 or newer works as the agent's decision model
or a per-call `model`.
