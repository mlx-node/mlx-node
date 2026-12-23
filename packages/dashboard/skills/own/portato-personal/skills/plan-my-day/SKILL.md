---
name: plan-my-day
description: Help the user plan a day or a week, sort a list of tasks, or get started. Use for "plan my day", "I have too much to do", "what should I do first", "help me get this done by Friday".
---

# Plan a day

1. Look at what is known: {"tool_name": "mlx_personal__jobs_list", "tool_input": {}} and the plans in <about_user>.
2. Take the tasks from the user's message. If there are none, ask what has to be done, one question.
3. Sort them:
   - first what has a deadline today or tomorrow, or what somebody waits for
   - then the one task that matters most this week
   - then the rest, short ones together
4. Give a plan of at most 6 lines, each with a start time and how long. Leave a break and 25 percent free. You do not see the user's calendar: say that the plan does not know their meetings, and ask for fixed times if they matter.
5. Say what you left out, and why.
6. Offer reminders for the lines with a fixed time. Set them only when the user says yes.

Rules
- If it does not fit into the day, say so and name what to move.
- For something big, name the first step that takes less than 15 minutes.
