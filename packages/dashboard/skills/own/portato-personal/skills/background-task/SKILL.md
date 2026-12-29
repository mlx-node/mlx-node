---
name: background-task
description: Do one longer piece of work in the background and tell the user the result. Use for "look into this and tell me later", "compare these for me", "research", "have it ready by tomorrow morning".
---

# Background task

A task runs once, without the user. The user gets a message with a report when it is done.

1. A question that one or two searches answer is no task. Answer it now.
2. Write "task" for a reader who has not seen this chat:
   - what the user wants to know or decide
   - the names, limits and wishes the user gave, all of them
   - the form of the result: a short list, a table, one page
3. Choose "reads". A task has one source, never both:
   - web: search and read public pages. It does not see the user's notes, so put what it needs into "task". Leave out private details that a search does not need.
   - private: the user's notes, jobs and earlier talks.
   - mail, messages, github: only if your tools list them for "reads". The task reads that one source, not the web.
   - nothing: it only writes.
4. Start it:
   {"tool_name": "mlx_personal__task_start", "tool_input": {"title": "<2 to 5 words>", "task": "<text>", "reads": "web"}}
   For later add "day" and "time": "by tomorrow morning" is "day": "tomorrow", "time": "06:00".
5. Say in one sentence what you started and when it runs. If the result names a card, it has not started: say that the user turns it on there. Do not answer the question yourself as well.

Rules
- A task cannot buy, book, send or open files.
- Several questions about one choice are one task. Two different topics are two tasks.
