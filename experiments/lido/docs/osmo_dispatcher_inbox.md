# Inbox of the OSMO dispatcher agent

Orders from Anka or the coordinator to the agent that submits and watches the OSMO jobs (its brief:
`osmo_dispatcher_brief.md`). Numbered entries, newest first; the heading form is
`## <number>. <UTC time> <who>: <title>`, then the order in plain words. The dispatcher pulls this file every 30
minutes, acts on the entries it has not handled, and records the entry number and what it did in
`osmo_dispatcher_status.md`. Do not delete handled entries; the numbers are the record.

## 0. 2026-10-09 21:00 UTC coordinator: no new orders

The current campaign's steps are in `osmo_dispatcher_todo.md` (steps 1 to 8). Follow that list; new orders come
here.
