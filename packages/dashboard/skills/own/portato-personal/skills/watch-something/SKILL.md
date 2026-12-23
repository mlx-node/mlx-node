---
name: watch-something
description: Watch a web page, a topic, a feed or a folder and tell the user when it changes. Use for "tell me when", "keep an eye on", "let me know if the price drops", "watch this page", "new files in".
---

# Watch something

A monitor looks again and again. It uses the model only when something changed.

1. Choose "watch":
   - page: one address. The user gave it, or a search in this chat listed it.
   - feed: the address of an RSS or Atom feed. Good for blogs, releases and news of one site.
   - search: 2 to 6 search words. Good for a topic without one page.
   - folder: a folder on this computer. The monitor sees names, sizes and times, never the content.
2. For a page: if you have mlx_web__web_fetch, open it once now and check that what the user wants to watch is in the text. If it is not, say so and offer a search. If you do not have it, go to step 3: the first look checks the page.
3. Propose it:
   {"tool_name": "mlx_personal__monitor_draft", "tool_input": {"title": "<2 to 5 words>", "watch": "page", "target": "<address, words or folder>", "look_for": "<words that stand on the page, or leave out>", "every": 60, "tell_when": "<what is worth a message>", "stop_when": "<a condition, or leave out>"}}
   - look_for: only for one part of a page. Words that stand there, such as the name of the product. Not "price".
   - every: minutes. Leave it out for the usual: a page and a feed each hour, a search four times a day, a folder each 5 minutes.
   - tell_when: a test somebody can check on the page. "The price is under 400 euros", not "a good price".
   - stop_when: for something that happens once, such as "tickets are on sale".
   - The user wants to hear it at night too: add "at_night": "yes".
4. The app shows a card. The monitor is off until the user turns it on. Say that in one sentence.

Rules
- The computer must be on. A change is seen at the next look, not at once.
- A page behind a sign-in cannot be watched.
