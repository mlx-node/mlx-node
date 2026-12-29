---
name: make-a-routine
description: Turn something into a routine that runs by itself at a time. Use for "every Friday send me", "each morning", "do this regularly", "once a month".
---

# Make a routine

1. Only a message at a time, such as "every Monday: bins"? That is a reminder with a repeat: call mlx_personal__reminder_set and stop here.
2. Propose it at once:
   {"tool_name": "mlx_personal__routine_draft", "tool_input": {"title": "<2 to 5 words>", "task": "<what to do each time>", "reads": "<web, private or nothing>", "repeat": "<daily, weekdays, mon,thu, 2weeks:tue, every 3 days, monthly:15, monthly:last or yearly>", "time": "<HH:MM>", "tell_when": "<always, or what is worth a message>", "stop_when": "<a condition, or leave out>", "to": "<message or brief>"}}
   - task: write it for somebody who has not read this chat. Name the sources, the order and the form.
   - reads: web, or private for the user's notes and jobs. One routine cannot have both. If the user needs both, say so and offer one. Mail, messages or github work the same way, but only if your tools list them for "reads".
   - tell_when: "always" when the user wants it each time.
   - to: "brief" when the user wants to read it with the morning brief.
3. The app shows a card with the whole text and the next three times. The routine is off until the user turns it on. Say that in one sentence.
4. If the user has not seen a result yet, offer to do it once now. Do not do it without being asked.

To change one, send the same call with its "id" and only the parts that change. New days or a new time work at once in most chats. For any other change the user gets a card, and the old routine goes on until the user accepts it. The result says which it is.

Rules
- A routine reads and prepares. It cannot send, buy, book or delete. Say what the user will still have to do.
- Once a day is enough for news and prices.
