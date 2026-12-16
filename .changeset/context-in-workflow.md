---
"@convex-dev/agent": patch
---

`fetchContextMessages` works in a workflow's handler when the thread has a tool
result over 512 KiB, which is kept in file storage. Before, it threw "Cannot
read properties of undefined (reading 'getUrl')". The message comes back as
saved, with an empty value and the file's URL, as it does in a query. (#685)
