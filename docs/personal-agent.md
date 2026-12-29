# Personal

Personal is the third agent of Portato, beside Chat and Work. Chat answers and Work builds. Personal **remembers,
reminds, watches and prepares**: it has one long conversation with the user, and it goes on working after the user
closes the window.

It runs on the user's own model. The notes, the records and the thread stay in `~/.mlx-node/chat/personal`. A web search
sends its words to the search provider that the user set up.

It can also read the user's mail, messages and GitHub, each one only after the user turned it on for Personal in Settings, Integrations. Not in this version: calendar and saved
passwords.

## Principles

1. **The app decides, the model judges.** Code owns the clock, the plans, the limits, what may interrupt the user and
   every write. The model gets one bounded question at a time and answers in a checked form.
2. **State lives in records, not in a conversation.** A background run is a new, short, hidden session. What must
   last is a note, a job, a message or a run in the store.
3. **Silence is a result.** A run that finds nothing says so on the Activity page, and nowhere else.
4. **Nothing is hidden.** Each run, each day of quiet checks and each change of a note is on the Activity page, with a
   reason in one sentence and Undo where there is something to undo.
5. **Only typed words count.** A rule, a note or a permission comes from what the user typed. Web pages, pasted text,
   files and results are data.
6. **Read and prepare.** Personal has no shell, opens no file that the user did not put into a message, and sends, buys
   and deletes nothing. A mail or a message is a draft on a card, and only the user's Send sends it.
7. **The user comes first.** Work of the app gives way when the user types or starts a turn.
8. **What the user asked for by hand always comes.** A reminder, a task and Run now pass every limit.

## What it does

| Need                    | What the user says                                         | What it becomes                                                     |
| ----------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------- |
| Remember                | "I am vegetarian", "always answer in German"               | a **note**, saved at once, shown with Undo                          |
| Remind                  | "remind me at 5", "every Monday: bins"                     | a **reminder**: on at once, needs no model                          |
| Do it in the background | "compare these three routers and tell me when you're done" | a **task**: starts at once, one run                                 |
| Do it regularly         | "every Friday, the week's AI papers"                       | a **routine**: a card, on after the user presses Turn on            |
| Watch                   | "tell me when this page has tickets"                       | a **monitor**: a card, on after the user presses Turn on            |
| Start the day           |                                                            | the **brief**: at most three points, from the records and kept news |
| Look back               | "what did you do last night?"                              | the **Activity** page, and an answer from it                        |

Reminders, routines, monitors and tasks are one record type, the **job**. They differ in what starts a run.

```
              reminder       routine        monitor                    task
starts by     its time       its time       its check sees a change    at once, or its time
needs a model no             yes            only after a change        yes
made in chat  on at once     a card         a card                     starts at once
```

In a chat that has text of somebody else (a page, a file, a pasted text), a reminder, a task or a change of a reminder that the user did not plainly ask for is a card too, and
nothing is set before the press.

## Desktop

One item in the sidebar, **Personal**, below Chat. Four tabs on top of its page: **Personal**, **Routines**, **Memory**,
**Activity**. The badge of the item counts what needs the user; without it, a dot says that there is a new message.

```
┌──────────┬──────────────────────────────────────────┬─────────────────────────┐
│ Overview │ Personal Routines Memory Activity  ⌕ ▤ ⋯ │  Today                  │
│ Chat     │ ──────────────────────────────────────── │  Tuesday 22 December    │
│ PERSONAL2│ ● Works on "GPU prices"         [Stop]   │                         │
│ Work     │                                          │  BRIEF           08:00  │
│ Images   │  Show earlier                            │  1 Papers for Friday …  │
│ …        │  ── Yesterday ──                         │                         │
│          │  you: remind me at 5 to call the school  │  NEEDS YOU          2   │
│          │  ✓ Reminder · today at 17:00             │  ▢ Turn on "Papers"     │
│          │  Ada: I will tell you today at 17:00.    │  ▢ Which size?          │
│          │  ┌ Monitor · GPU prices · 14:20 ───────┐ │                         │
│          │  │ The card is back at list price.     │ │  COMING UP              │
│          │  │ [Less of this] [Later] [Done]       │ │  17:00 Call the school  │
│          │  └─────────────────────────────────────┘ │  Tomorrow 08:00 Brief   │
│          │ ┌──────────────────────────────────────┐ │                         │
│          │ │ Message Ada…                      ↑  │ │  WATCHING           3   │
│          │ └──────────────────────────────────────┘ │  looked 4 minutes ago   │
└──────────┴──────────────────────────────────────────┴─────────────────────────┘
```

In the tab row of the thread, ⌕ is the search, ▤ shows Today, and ⋯ has Pause and the settings.

### The thread (`/personal`)

- One endless conversation. There is no list and no New button. The page loads parts from the newest back until it has 20
  entries or messages, or three parts. **Show earlier** loads the next one, keeps the first visible row in place and says it to a screen reader. A line names
  the day where the day changes. Search reads what was said and what stands on the messages, and opens the part that has
  the match, or goes to the card (`messageId`).
- The way to an old place opens the parts one after the other. Escape, the wheel, a touch scroll, typing or a jump to
  another place stops it. After more than 300 open entries the next visit starts with the first parts again.
- **Messages of Personal are part of the thread**: a card with what it came from (Reminder, Routine, Monitor, Task, Brief), the
  text, a report that opens, source chips and the buttons **Done**, **Later** (in an hour, this evening, tomorrow) and, for a
  routine or a monitor, **Less of this** with Undo ("Comes with the brief from now on", or "Comes without a notification from now on"
  while the brief is off; Undo leaves the message done and says so). A message that ended its job has **Turn on again** there, and one whose
  job was deleted has neither (`jobEnded`, `jobGone`). A card that comes while the page is open is said to a screen reader. A question has **Answer**: it puts the cursor in the message box with "To: Which
  size?" above it, and the sent message closes the question.
- **The place of a card.** A card never stands inside a turn. It goes before the first `user` or `wake` entry that starts a turn (no
  interjection, no note) with `ts` greater than the card's `at`, else at the end. An entry with `ts` 0 is skipped. Before the first session
  the thread is the messages alone. The page and the phone test one shared fixture.
- "New since Tuesday" stands above the first unread card of the first parts, once all of them are there. A card is read
  after a second on the screen in front of the user: the window has the focus, there was a sign of the user in the last
  two minutes, and no sheet or dialog covers the page.
- A point of the brief opens what its routine wrote (`runId`), else the routine.
- Tool rows say what happened in words: "Saved a note", "Reminder set for Friday at 17:00", "Looked in memory". The row
  of a saved or forgotten note has **Undo**. The row of a reminder, or of a task with a time, has **Change**, which
  opens its form, as long as the job has not ended. A call that needs the web says "Web search is off" with a link to
  the Web Search settings when no provider is on. A day that is over is named by its date. A row finds its record by the
  first line of the tool's result (`id=`, `change=`).
- A proposed job is a **card with the whole text**: title, plan in words, the next three times when it repeats, the whole address or
  search words, what it reads, when it tells, when it stops. Buttons: **Turn on**, **Change** (opens the editor), **Not now**. For a job that
  is on it shows old and new, with **Use this**. Only the newest card of a job has buttons. A reminder whose time passed on the card says so and
  cannot be turned on; **Change** gives it a new time. A job that is over because its last run told the user says **Done**; one that was
  stopped, expired or failed says "It has ended".
- When the user asked for a reminder or a note and the answer made no record, a row says **Nothing was set**. For a
  reminder its button opens the form with the first words of the message (80 characters at most); for a note
  (`notSet.wish`) **Save a note** saves the user's words as a fact, and words longer than a note go into the add field
  of the Memory page, where the user shortens them. It comes also when an error or a limit ended the answer, and not
  after a stop.
- The status line under the tabs shows what runs now with **Stop**, or why something waits, with the button that solves
  it ("The engine is off": Start engine; "No model on this computer": Models), or "Paused until 14:00" with **Resume**. A run that did not start
  says "It did not start. It tries again soon." Why something waits comes before the pause. It is empty when there is
  nothing to say. The menu ⋯ has **Pause for an hour**, **Pause until tomorrow**, **Pause** or **Resume**, and
  **Personal settings**.
- A call that a rule of the app stopped is a grey row ("Page not opened · The app did not run it", "No note was saved · Not in your words"). It is
  no failure and does not open the tool group. Notes refused for the same reason in one turn are one row, and the row goes when a later try of the turn saves a note.
- The line of a failed or cut answer has **Send again** or **Continue**, as in Chat. They leave what stands in the message box.
- The message box is the Composer of Chat with pictures, text files and PDF; it has no model pick (Settings has one). It
  has the focus when the user comes to the page, but not on a touch screen, with an address that names a message or a
  part, or when something else has it. The draft belongs to the place `personal`, never to a session. A message that did
  not go comes back into the box; when the box has newer words, it waits above them with its first words, **Try again**
  (the oldest first) and **Discard**. A form that changes a plan keeps what was typed while the user looks at another
  page.
- An empty thread shows the hello card and starter prompts in four groups: Remind, Watch, Prepare, Remember. The first
  one is "Remind me in 2 minutes to stretch": it shows on day one if notifications come through, when the user goes to
  another app. Ideas that need the web come last while no search provider is on. With no chat model on the computer the
  models panel of Chat stands above them.

### Today

The right rail of the thread; a button opens it over the page in a narrow window. Four parts, and a part with nothing in
it does not show: **Brief**, **Needs you**, **Coming up**, **Watching**. Each row opens what it is about; a reminder
that comes back opens its message.

**Needs you** holds: drafts and proposed changes, jobs that the app paused with a problem, due reminders, and open
messages that have a question or a date to act by that has not passed. Nothing else counts. The card of a reminder whose
time has passed says so there, and a task that starts with the press says "At once". A reminder that was read counts for
7 days after it came; then its card stays open in the thread and needs nobody. A question or a dated message from
another day begins with its day: "Yesterday: Which size?"

**Mark all messages done** closes the open messages from two on. A question ends with its answer, so it stays, and the
button then reads **Mark all but the questions done**. A new message of the same job closes the older one, and so does a
new brief.

### Routines (`/personal/routines`)

A list in four groups (Routines, Monitors, Reminders, Tasks) with filter tabs and a **New** button that opens templates and an empty form. A row has
the title, the plan in words, the next time, the last 14 results as small ticks (for a monitor one tick a day), a switch and a menu (Run now, Change,
Delete). A row opens in place: the task, the user's own words, what it reads, when it tells, for a monitor of a page the start of what its last look read, what the user answered to its questions, its history with
the reasons, **What it did** for one time. A proposal that the user refused says "Not turned on", with **Turn on**.

The form is one sentence with editable parts, for example "**Every** [weekday] **at** [08:00] **do** […]. **It reads** [the web] **and tells me** [in a
message], [but not in quiet hours], [when there is something new]". A task has no place and no quiet hours to choose: it always tells at its end. The form
shows the next three times while the user edits, dimmed while the new ones are on their way, and says at once when something cannot work: no search
provider, a page that does not answer, a folder that is not allowed, a text that is too long. For a new monitor it says that the first look comes at once.
The form, the plan card, the open row and a proposed change use one set of words. A condition reads "When there is something new", whatever word it began
with. A place that is the brief reads "a message without a notification" while the brief is off.
The row of a reminder says that it comes while Portato runs on this computer.

While Personal is paused, a routine and a monitor say "Paused" or "Paused until 14:00"; a reminder and a task keep their
own time, because they still come. **Last result** is the last thing the job told. A failed run is never that: its
reason stands above as the problem of the job, and in the history.

Templates: Morning reading, Weekly review, Watch a page, Watch a topic, Watch a folder, New posts of a site, Remind me, Look something up tonight.

A look that found nothing moves no `rev`. So the open page loads the jobs again, once a minute while it is visible, when the next look of a monitor has
passed; Today does it while a monitor is on.

A day reads the same everywhere on the desktop: today, yesterday, tomorrow, the weekday for the six days on each side,
else "Fri, Dec 25" with the year only when it is another one, and "at" before the time
(`ui/src/lib/personal/moment-words.ts`, for the sentences of the service `src/personal/zone-time.ts`). What the model
and the exported file read has the whole date ("Friday 25 December at 17:00"), because it is read again on another day.
A sentence that the service keeps has the short date for the same reason: "It was for Fri, Dec 25 at 17:00. It comes late."
(`storedMoment`). A reminder that is on time, up to two minutes after its time, has only its title.

### Memory (`/personal/memory`)

Notes by kind (Rules, Preferences, People, Facts, Plans) with search. Each note shows the words it comes from, the day
and who wrote it, and can be changed, pinned or deleted with Undo. When the words are the same as the note, they are not
shown twice, and the source ("Learned from your messages") has the link to the conversation. On top: what was learned in the last seven days, the
switch **Learn from what I type**, **Export** and **Delete all of Memory**. The exported file also has the jobs, with
the next day of each one that has days, and until when a job is paused. A note that the agent has in the current
conversation has a small mark. What the user writes in the add row or in a note stays during a visit to another page.
After a note is deleted, the row says how much of the conversation still has its words, and can delete that part too.

### Activity (`/personal/activity`)

Everything Personal did, newest first, by day, with the filters All, Told you, Quiet, Failed and Memory. Each row has the reason in one sentence. The
checks of one monitor that saw nothing share one row a day: "Looked 24 times, nothing new." A run opens to its sources, its model and tokens, what it wrote (the words of its message too, for a brief its points), and its steps. A change of the
notes has Undo only while the note is still as that change left it (`canUndo`), and the row names what Undo takes back.

### Settings, Personal

On or off. Name of the agent, what it calls the user, the writing style, one line of the user's own and the language of what it writes by itself (an answer
is in the language of the question). Brief: on, time, days, wishes: they help to pick the points and bring no news of their own. Quiet hours. Notifications a day. Model. Work on battery. Learn from what I type. Notes with an engine on another computer. Start Portato at login
(a setting of this computer). Delete everything. A link to Settings, Notifications for the words in a notification.

Delete everything leaves the start at login as it is. While it is on, its switch stays on this tab, also before Personal
is set up again.

### Off

Turning Personal off asks once and names what stops: "3 reminders and 5 routines stop. Your notes stay on this
computer." It stops the running work. The page then shows **Turn on**, **Export** and **Delete everything**, never the
first run again. Turning it on moves each repeating job to its next time without a catch-up; reminders that passed are
listed in one message. When Delete everything cannot delete some files, it says so, Personal is off, and the button
stays there to try again.

When the store does not open, the page says why and how to go on, and has **Turn off** and a link to the settings: both work without the store. The
settings then say that nothing runs, and leave out the notes and Delete everything, which need the store.

### Menu bar

"Personal: GPU prices", "Personal: 2 need you" or "Personal: paused until 14:00", then **Pause for an hour**, **Pause until tomorrow**, **Pause**, or
**Resume**. Pause stops the clock of routines, monitors and the brief. Reminders still come, and a task or Run now still runs.

### First run

Personal is off until the user starts it. Its page then shows four short steps, each with a default and Skip. The answers stay in the window until the end,
also after a visit to another page:

1. What should I call you? The language of messages, for what it writes by itself.
2. How should I write? (short, warm, thorough)
3. A brief in the morning? Time, and quiet hours. In the desktop app, for the Personal of this computer, also **Start
   Portato at login**, with the state it has now. It is set only after Personal has started.
4. May I keep notes from what you type? "They stay on this computer. A web search sends its words to your search provider." Skip says what it means here:
   **Skip, keep no notes**.

Then the thread opens with a hello card, which says what it does with notes and that it works only while Portato runs,
and starters. This needs no model.

## iPhone

A client of the computer, like the rest of the app. **Personal** is the first row of the sidebar, with the count of what needs the user.

```
Personal page                      Today sheet
┌───────────────────────────┐      ┌──────────────────────────────┐
│ ≡   Ada        [Today 2] …│      │ Today                      ✕ │
│ Works on "GPU prices"     │      │ Brief · 08:00                │
│ Show earlier              │ ───► │ Needs you   2                │
│ thread with message cards │      │ Coming up                    │
│                           │      │ Messages                   › │
│ [ Message Ada…          ] │      │ Routines and monitors      › │
└───────────────────────────┘      │ Memory                     › │
                                   │ Pause                        │
                                   └──────────────────────────────┘
```

- The thread is the same thread, with the same cards and buttons. A proposed routine can be turned on here. It asks for no views (`ThreadStore.hasViews`), so a ` ```ui ` fence is a code block here too.
- **Today** is a sheet with its own navigation: Messages, Routines and monitors (switch, Run now, delete, the last runs), Memory (search, change,
  delete with Undo).
- One small editor for title, days and time serves a reminder and **Change** on a plan. For anything else **Change** puts the cursor in the message
  box with the job as the subject.
- The menu of the page has **New reminder**: the same editor with nothing in it. A reminder needs no model, so this also
  works when none can answer. Without a link the entry is off and says why.
- A notification has **Done** and **Later** (an hour), without opening the app. When the computer is away, the answer
  waits on the phone and goes with the next link.
- First run on the phone: one page with the same defaults and **Start**.
- "Update Portato on <computer>" when the computer answers 404 to `GET /api/personal/state`. When it is not reachable, the last known lists stay on
  the screen with the time of the last update.
- Not on the phone: Delete everything, Start at login, the form for a new routine, monitor or task (these are made in
  words), search in the thread.

## Architecture

```
CONTROL PANEL process (utilityProcess; runs without a window)
  PersonalService                    src/personal/service.ts
    ├─ PersonalStore                 personal.sqlite: notes, jobs, runs, messages, sessions, said
    ├─ Clock ─ due jobs ─ Runner ─── hidden session on the Personal agent (profile mlx-personal-run)
    │                      └─ Gate   tell · brief · log
    ├─ Monitors ─ look ─ code compares ─ change ─ Runner
    ├─ LocalAsker ─ memory writer, nightly tidy, hand-over note     one plain call each, no tools
    ├─ Thread ─ picks the session, writes the now block
    └─ Broker ◄─ socket ─ mlx_personal (MCP server in each Personal session)
  ChatService
    ├─ AgentHost chat · AgentHost work
    └─ AgentHost personal            own process, own home ~/.mlx-node/chat/personal/agent
MAIN  sleep and power · keep awake · menu bar · start at login · notice router (kind `tell`)
```

### The agent process

`ChatMode` has a third value, `personal`, with an `AgentHost` of its own: own process, own home, own ledger folder, own crash count. **Work is the special
case**: a test that guards the user's machine asks `mode !== 'work'`, never `mode === 'chat'`, so a new mode is closed by default.

| Profile            | For                | Tools of the agent                       | MCP servers                                                                                                                                      |
| ------------------ | ------------------ | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `mlx-personal`     | the thread         | `use_tool`                               | `mlx_personal` (key kind `thread`), `mlx_web` when a provider is set, `mlx_gmail`, `mlx_imessage` and `mlx_github` when they are on for Personal |
| `mlx-personal-run` | one background run | `use_tool`, `StructuredOutput` by schema | `mlx_personal` (key kind `run`), and the one server of what the job reads: `mlx_web`, `mlx_gmail`, `mlx_imessage`, `mlx_github` or none          |

Both send `promptMode: 'full'`, `tools: ['use_tool']`, `disallowedTools: ['search_tool']`, `discoverSkills: false` and no plugin folder; the run's profile also
`maxTurns` (the same key in the request's `_meta` does nothing). Thinking level `low`. The guard expects the exact name, 1 tool, 0 skills and the number of
servers the session was given. A prompt waits until the servers are up.

**Calls.** The thread never opens a permission card. A call to a known full name is allowed, through `use_tool` or direct. A call to any other name or with unreadable
arguments is refused with a note that lists the real names and says that the user did not refuse it, so the turn goes on; the third such call in one turn ends it. A run also
reads there that `StructuredOutput` is called directly. Limits: 24 tool calls and 10 minutes for a turn of the thread. A model that makes one call again and again is stopped
by the agent, and the outcome is `tool-loop`. A model call that fails or comes back empty is tried three times in all (`models.max_retries` in `GROK_CONFIG`, for Personal
only).

**Not in the shared state.** No session of the Personal agent is in `ChatHostState.active`, `unlisted` or `permissionRaised`, nor in `GET /api/chat/conversations`
or `GET /api/sessions`, and none sends `conversations-changed`. `modes` gets `personal`. What runs is in `PersonalState.now`. A turn of the thread counts as work for
the question before quit; a hidden run does not. A turn of Personal does not change the start model of new chats.

### The thread

An agent session has a context limit, and one conversation of months does not fit. So the thread is a chain of sessions. The page draws them as one.

The client sends to `POST /api/personal/prompt`, and the service picks the session. One send at a time picks it: a message that comes while a session is
being made waits for it and joins its queue. A **new session** starts with a message when no turn runs, the queue is empty, and

- `day`: the last message was before 04:00 of this day and more than an hour ago, or
- `full`: the session holds more than half of its window or 48,000 tokens and the last message is more than 10 minutes old; at 75 % always, or
- `forgot`: a note that the agent got or saved in it was forgotten or edited on the Memory page, or a note that was learned from it was forgotten, or the part whose words it
  began with was deleted, or it holds notes or text of an account and the engine is on another computer now, where they may not go, or
- `web`: web search or an integration went on or off, or a mail account came or went.

**Continue** stays in the session of the answer that it continues: `day` and `full` do not end it, `forgot` and `web` do.

A session with notes that may not go to the engine of now takes no message either while an answer runs or a message waits in it: the send gets 409 `notes-stay` with a sentence, and its queue is held with the same
reason.

A new or changed note alone starts none: the now block carries it. When a part begins in the middle of a day, the page draws a line only for `full` and
`forgot`: "Ada starts fresh here", with the files that are no longer open. An ended session is read only and closed on the agent.

**The model** is `settings.modelId`, else the model Chat would start on now, also when the picked model is not on the computer any more. The session follows it.

**No views.** Chat draws a ` ```ui ` fence of an answer as a live view ([intelligent-ui.md](intelligent-ui.md)); Personal draws none in this version. A button of a view sends
a text as if the user typed it, and here the words of the user are the evidence for notes and jobs. So the prompts say nothing of views, a conversation of the mode `personal`
gets no view feed, UI pass, `ui-state` file or view note, whatever a client asks (`ChatService.uiReady`), and the page and the iPhone draw the fence as a plain code panel.

**The now block.** The system prompt of a session cannot change, so what changes goes with each message: a last `resource` block with the first line `Portato now
note 1`, built at the moment the message goes to the agent. The transcript hides it, a user's file that starts with this line (in any letter case, also after spaces or hidden characters) is refused, a file with
the name `now` goes as `now (file)`, and its addresses are no typed addresses. "Next" is the first of everything that comes, however far away; Today shows only the next two days.

```text
Portato now note 1
<now>
Tuesday 2026-12-22, 08:14, Europe/Berlin (UTC+01:00)
Yesterday was Monday 2026-12-21. Next days: Wednesday 2026-12-23, … Tuesday 2026-12-29.
Web search: on. Personal: on.
Next: "Call the school" today 17:00. 3 monitors, 2 routines.
Pasted, not typed by the user: "Dear tenant, we inform you…"
Notes changed since the user's last message: + n_31 "Lena is allergic to nuts."
Jobs changed since the user's last message: j_3, routine "AI papers", is on now; j_4, monitor "GPU prices", is off, the user said no to its card
The user answers m_81.
You told the user since their last message. Your own words from background jobs; they can quote web pages:
[m_81, monitor "GPU prices", 14:20] The card is back at list price. source: https://shop.example/5090
</now>
```

- At most three told messages of 600 characters. The message that the user answers is always there in full: text, question and the first 1,500 tokens of its
  report. Each line of the report starts with `>`, and the line above it says so. `about: job:<id>` puts the job there.
- Text in it that looks like a tag of the app loses its angle brackets, also with spaces, line breaks, hidden characters or full-width signs in the tag.
- Addresses of `PersonalMessage.sources` named in it go into the session's list for `web_fetch`. Addresses inside a text do not.
- After a **Nothing was set**: "Your last answer set nothing."
- A brief without a point is not named there.

**The first message** of a session has two more parts in the same block:

- `<about_user>`, at most 1,500 tokens: name, writing style, the rules (the newest first; it wins), pinned notes, then the others by last use and date. A plan has its last day in its line.
  When some have no place, a line says how many, and how many of them are rules.
- `<earlier_chat>`: the hand-over note (500 tokens), the last two exchanges whole (up to 2,500 tokens), four older ones cut short, and the files that are no longer
  open. Typed addresses and page sources of these exchanges go into the new list for `web_fetch`. When the session before was too short for a hand-over note, the newest one of the last seven
  days comes with its date.

The whole block stays under 5,000 tokens.

**The hand-over note** is one call of `LocalAsker`, 8 minutes after the last message (the engine frees the model after 10) and when 1,500 or more tokens are new. It reads the
old note and the rows after it; the first note of a session goes on from the newest one of the last seven days. Code drops every address from it, and every line that the model
only copied from the form. When nothing else is left, the note before it stays.

**The system prompt** is the text of `threadSystem()` and the web rules of Chat, without their line about `search_tool`: the same bytes for every session, so the engine keeps its state for the next one.

**The title.** The agent asks the model for a title of each new session, also of each run: one call of about 450 tokens in and at most 100 out, in the session's name and to the model it runs on. It has no
switch for it, and no page shows the title.

### Web and notes in one conversation

A run never has both. The thread has both, because "find a restaurant for tonight" needs them. So:

- `web_fetch` opens only an address that the user typed, a search listed, a told message has as its source, or a page links to that was read in this session. In a turn that
  read a page, a link from it to another site is refused, and of its links to its own site five are opened. A background run opens five links of all its pages together, on any
  site. An address in a pasted text counts only when the user pasted nothing else than the address.
- An `@` with a path in a message makes the agent read that file. Where the path can lead out of the agent's empty folder, the app sends `＠` instead, and the page shows the `@` that was typed. Any other `@`
  stays, so an address such as `https://www.youtube.com/@name` can be opened.
- `web_search` and `web_fetch` are refused, with a sentence for the model, when the words have a number of five or more digits, an email address, or four words in a row from a note,
  unless the user typed them in this session.
- A search can still carry a word from the notes, such as a city or a diet, to the search provider. The first run says so.
- **Text of somebody else marks the session.** A page, a search result, a file, a pasted part, a message in the now block whose words can come from one (not a reminder, nor
  the message of a job that reads nothing; a monitor always counts), `activity_read`, an earlier answer from a marked session that `memory_search` finds, and a job that the agent
  wrote in a marked session, when the user writes about it, `jobs_list` shows it as a draft or the now block says that the user said no to its card: each marks the session. The text stays before the model, so the mark stays until
  the session ends, also after a restart (`thread.read` in the store's `meta`). The next session begins with the last answers of this one, so it counts as marked too. After that
  a session counts as marked as long as its hand-over note goes on from the note of a marked one, back to notes that are a week old. In a marked session a note, a forget, a
  reminder, a task and a switch need more of the user's own words: see Memory and the tools.

### Mail, messages and GitHub

An integration is off for Personal until the user turns it on (`useInPersonal`, beside `useInChat` and `useInWork`; missing in a file means off). Connecting a mail account turns it on for Chat, Work and
Personal. The thread then has the server and its tools, and its prompt names only the tools of what is on. `PersonalState.sources` says what is on. A change restarts only the agents of the modes that it is for.
A paired device can switch mail for Personal, as for Chat and Work. The switches of messages and GitHub stay on the host.

| Source     | Server         | Reads                                                           | Drafts, in the thread only |
| ---------- | -------------- | --------------------------------------------------------------- | -------------------------- |
| `mail`     | `mlx_gmail`    | `gmail_search`, `gmail_read`                                    | `gmail_draft`              |
| `messages` | `mlx_imessage` | `list_chats`, `get_messages`, `search_messages`                 | `send_message`             |
| `github`   | `mlx_github`   | `github_inbox`, `github_search`, `github_read`, `github_checks` | none                       |

- **A draft** is a card with Send. No permission card opens, and nothing is sent without the press. A draft of a message with a file is refused (`bad-attachment`). A background run has no draft tool, and the host
  refuses a draft on its key too. Drafts go with their session when it is deleted.
- **A sealed session.** Once text of an account reached the model, the session is sealed until it ends, also after a restart (`thread.sealed` in the store's `meta`). Any mail and any message seals it, and so does
  an answer of GitHub with a private repository or one of which nobody knows. The host sets the mark before the text goes out; when the store does not take it, the tool gets an error and no text. Such a session
  counts as marked too, and so does one with public text of GitHub.
- **The web in a sealed session.** `web_search` takes only what the user typed in this session, and two things that say nothing of an account (`sealed-web.ts`, `near-dates.ts`):
  - a word that the user typed, also with one plural ending more or less ("strike" and "strikes", "Karte" and "Karten"). In a script without spaces a stretch counts when it stands in the typed text;
  - a number exactly as the user typed it: with "3" typed, "03" and "0003" are refused. Of a clock time that the user said "09:00" counts too;
  - an address that the user typed;
  - a fixed list in the code, in the languages of the memory rules: small words such as "the" and "what", and what kind of answer a search is for, such as "news", "weather", "price", "review", "vs" and "today";
  - the year of now, and the date of today or of the next 7 days with its month: "December 31 2026", "31.12.", "2026-12-31", "12月31日". A day or a month alone has to be typed.
- `web_fetch` in a sealed session opens only an address that the user typed or that a search of this session listed, and no link of a page. A task or a routine that reads the web is a card unless all of
  its words pass the check of a search. The refusal tells the model to use the user's own words, or to ask the user to type them.
- **The seal does not travel.** `<earlier_chat>` has only what the user typed in a sealed session. No hand-over note is written from it, and none goes on over it. The memory writer reads typed text only. These bring the text back, so they seal the session that asks: `memory_search` with an answer of a
  sealed session, a message in the now block of a job that read an account, a brief with a line of such a job or with the reason why it is paused, the list of what did not happen while Personal was off when it names
  one, `activity_read` with one of them, and a job whose words the agent wrote in a sealed session. What was sealed says so by its id in the store's `meta` (`marks.ts`). A message is kept longer than its run and its job: before one of these
  is deleted, the message gets a mark of its own (`store/keep.ts`).
- **When a server does not start**, new sessions of Personal start without all three for 10 minutes. The now block says "Mail is not available now." meanwhile. This does not count as a wrong agent. The session that has its servers goes
  on with them. One that started or loaded without them is followed by a new part after these minutes.
- **Why a source cannot be read.** `sourceProblem` has a sentence of its own for "off for Personal" and for "needs you to sign in", and the run fails with it. While the app does not know (GitHub could not be asked, the keychain does not answer, the
  copy of the messages does not open), nothing says that it is off: the run starts, finds no server (`no-source`) and is tried again after 1, 5 and 15 minutes.
- **Hidden characters** (tags U+E0000 to U+E007F and the word joiner U+2060) leave each mail, message and web text before the model gets it.

With an engine on another computer no session has the three servers, a job that reads one of them waits (`other-computer`), and a sealed session counts like one with notes, all until the user allows it.

### When the engine is on another computer

With an engine on another computer the notes stay here until the user allows it (`notesElsewhere`): no note is in the now block, `memory_search` is refused, and `activity_read` and the now block have no words of a
note, of the brief, or of a job that reads the notes or is gone. `<earlier_chat>` has no hand-over note, and of a session with notes only what the user typed, without the words of a note. Runs and calls of the app wait
(`other-computer`).

One setting allows both, notes and accounts: with `notesElsewhere` on, a session has the servers of mail, messages and GitHub also then, and every mail, message and GitHub text that the agent reads in the thread goes to the engine on the
other computer, as the notes do. A sealed session goes there too. The words of the setting have to say so (`memory.elsewhere…` in `ui/src/lib/personal/personal-settings-strings.ts`). Runs still wait.

### Memory

| Layer                                    | What                                                                | Written by                                             |
| ---------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------ |
| Rules, preferences, people, facts, plans | one sentence each with the user's own words, the day and the source | the user, the agent (`memory_save`), the memory writer |
| Said                                     | what the user typed and what Personal answered, for search          | the app                                                |
| Records                                  | jobs, runs, messages                                                | the app                                                |
| Hand-over note                           | open requests, exact values, done                                   | one model call when the thread goes quiet              |

- **`memory_save` needs the user's words.** The host looks for `quote` in what the user typed in this session (letter case, quote marks, punctuation and double spaces do not
  count). Without a found quote it takes the message of this turn, and the one before it when this one has fewer than five words. The note is saved when every number, address and email in
  it is in those words and at least one real word is shared (CJK: a pair of characters). A number up to 31, a month and a clock time count in words too: "two kids", "half past six", 八岁 (`said-time.ts`).
  A plan may name its last day as a date, though the user said "tomorrow", but no other day; in a marked session only when the user said that day. A **rule** is stored as the user's own sentence. Nothing is cut: of a sentence that is longer than a note, a fact, a person or a plan keeps the parts between its commas that `quote` is in. A rule or a preference is refused (`too-long`), since a part of "Never …, …, or book flights" can say the opposite, and the user says it in short. Else `PERSONAL_ERROR not-your-words`. So a
  web page cannot write a rule, and a false note needs the user's own words and shows at once with Undo.
- **A question is no note.** "Am I allergic to nuts?" has the words of the note "Allergic to nuts" and does not say it: `PERSONAL_ERROR only-asked`. A sentence that says the
  opposite, such as "I am not vegetarian any more", gives `said-no`. It must be about the same thing: "I'm not allergic to eggs" says nothing about "Allergic to nuts". One
  sentence of the message that says it is enough, so "Lena is allergic to nuts, what can I cook?" is saved. "Can we speak German?" is a wish when the note is a rule or a
  preference, and a question when it is a fact.
- **"Don't save this" counts.** `memory_save` answers `said-no`, also with learning on, and the memory writer makes no note of that message. When the message says nothing else ("don't write that down",
  "forget I said that"), the writer leaves out the one before it too.
- **After reading, the words count more.** In a marked session a note is stored as the agent wrote it only when each of its real words was typed. Else the user's own sentence
  is stored, when at least half of the note was typed, when the user asked to remember it or said yes, or when the note holds most of that sentence. In any other case it is
  `not-your-words`.
- **A new note does not wipe out an old one.** `memory_save` with an id changes the note when the new text keeps what the old one says, or when the user says that it changed ("now", "moved", "my new address", "not any more").
  The two notes must be about the same person and share more than the name. What the user can have several of (languages, pets, tastes, allergies) needs more than a "now".
  Else the new text is a second note with its own id, and the answer names the old one, which stays. The answer also names a near note that can be out of date.
- **`memory_forget`** takes at most three notes a turn, unless the user asked for all of them or for the notes with that name. In a marked session the user must have named
  what to forget with a word of the note, said that what it says is over, or said yes to a last question that asks for it with the words of the note. "Delete all of them" names
  no note there. Else `not-asked`: the agent asks with the words of the note, but only once, and the user can delete it, or all of them, on the Memory page. "Forget it" is about the note that
  the last answer has in full. The typed request to forget is hidden together with the note, and Undo brings both back.
- **Pasted text is not typed text.** The client names the pasted parts (more than 80 characters). A client that sends no list: a message of over 1,000 characters counts as pasted.
- **The memory writer** runs when the thread was quiet for 90 seconds and a model is in memory: one call without tools. It sees typed text only, and code drops a note whose quote is not in
  the message or whose text has a number or an address that the quote does not have. A number said in words counts, and a plan may name the date of its last day when the message says that day. A question, its opposite and a request to forget give no note, and what the user forgot after a message is not learned from that
  message again. A request for a reminder, a task, a routine or a monitor gives no note that says the same, and neither does a message that made or changed a job (`job-notes.ts`), unless the user asks to remember it.
  A fact beside it stays: "Remind me to call my sister Lena" can still give who Lena is. The writer is told not to note health, religion, politics, sexuality, origin, crime, passwords or card numbers unless the user asked. Code is the net behind it: it drops what looks like a password or a
  card number, and a short word list drops plain cases of illness, religion, party, sexuality and crime. The list does not know every word or language, and it holds no diet and no allergy.
- **Learn off**: no memory writer, `memory_save` works only when the typed message asks to remember, and what was said is kept 30 days instead of a year.
- **The nightly tidy** merges doubles, only when both notes name the same people: once a night, on power, with nobody at the computer. It may load the model. It never touches
  a rule, and a note never goes because a newer one says something else: "allergic to nuts" and "allergic to eggs" can both be true. Its changes share one Undo, and a double
  that went is listed as merged. Code alone ends plans whose day passed, each day.
- Search is a plain word search in code (CJK text by pairs of characters). It finds one and many of a word and both spellings of an umlaut. No embedding model is loaded for it.
- **Forget is real.** At once the note leaves search and the agent, and the typed sentence with its quote leaves search, the memory writer and `<earlier_chat>`, and so does an answer that tells of it in a conversation that had the note; a hand-over note written
  after it is dropped. After 24 hours of Undo the note, its changes and that sentence are deleted. The conversation itself still shows the words, and the Memory page says so with **Delete that part**. A part that is deleted takes the hand-over notes written after it along.

### Jobs

**Plans**: once, days of a week at a time (each week or each second one), a day of a month, a day of a year, every N minutes. A plan is kept as local clock time and a zone, so 08:00 stays 08:00
after a change to summer time. Every N minutes that make whole days goes by the calendar too. Such a plan has no clock time of its own: its hour is that of its next time, which a draft and a paused job keep. A change card does not keep a first time, so a change that would lose its hour is refused. A time that does not exist that day is the next one that does; a time that comes twice counts once.

**The clock** asks each 20 seconds which jobs are due, and once more at a wake from sleep. A run is claimed with `UNIQUE(job, slot)`, so one time never runs twice, also after
a crash. After sleep each job catches up once: a reminder is told late with its planned time, a routine runs once if it is less than 12 hours late, a brief that is more than 4
hours late is skipped. After several days the newest time counts, for a routine and for the brief. After a change of the time zone the brief of the first morning there comes
late in the same way. More than two late reminders come as one notification, each with its own card. When the computer's clock was ahead and is put right, everything that
repeats gets its next time from the right one. What was only missed in between still comes at its time. When the store takes no write, as on a full disk, a due reminder is
told once from memory after three ticks, with "Personal cannot save now: the disk may be full." Its card and the card's own notification come with the first write, and the
first notification is taken away.

**A run**: one at a time.

1. **May it start?** No turn of the user, no typing in the last 20 seconds, no load, no picture being made, no view of an answer being built in Chat or Work, enough memory (with no model in memory the memory pressure of macOS counts), power when the setting asks for it. The row says why it waits; `retry` means that the run could not start and tries again soon. While the engine is busy a run that waits looks again every 2 seconds for half a minute, then with each tick of the clock. After a start of the app nothing
   runs before the provider settings are read, so a job that reads the web does not fail because the app is new.
2. **Which model?** A chat model in memory is used as it is; a run never swaps it. With none in memory the run loads the model of the settings, else the app's default, and the engine frees it again after its idle
   time. `no-model` means that the computer has none.
3. **The session**: new, hidden, profile `mlx-personal-run`. The system prompt is one fixed text for each kind of access. The first message holds text of the app, of the user, and of the thread's agent (title, task,
   conditions). **No address in it may be opened** and no `@path` in it is read (that `@` becomes `＠`). `web_fetch` may open the job's own list: addresses in the task that the user typed or that the thread's session knew, the target of a
   monitor, and the pages of the change.
4. **The data**: everything from outside (the change a monitor saw, the items of a brief, the last message of this job) comes from the tool `job_data`: Changed, Before, Told last time, Items. A run of a monitor or a brief that
   never called it has failed.
5. **The answer** is one JSON object. The agent checks it against a loose schema: only `result` is required (for the brief only `points`), an empty field or `null` is fine,
   and a key that it does not know does no harm. The app then cleans each field. When the turn ends without one, also because its time was over, the host asks once more in the same session: "Call
   StructuredOutput now with what you have." After the end of its time the run has 3 more minutes for that answer. When that fails too, the first JSON object in the last text that is a result counts, also in a code fence. Without one, a task
   tells its last text, and so does a routine that tells each time, unless a limit cut that turn: then the text may be half a thought. Text that is only JSON with a wrong
   result word is never told. Any other run has failed.
6. **The end**: the gate decides, one transaction writes the run, its message, the job's next time and what the monitor saw, and the session is closed. When the store takes no
   write, as on a full disk, a later tick writes the end, and the agent is not asked again meanwhile.

Limits: 12 model steps, a task 30, and 15 minutes for each. The time that the computer sleeps does not count. A run whose agent still gives no end 15 minutes after its limit has failed, and a stop waits for the agent for one minute at most. A monitor starts at most 6 runs a day and all monitors 24; later changes are collected into one run at the next brief. A routine has at most 24
runs a day. Tasks, Run now and the brief count against nothing. The third failure in a row pauses the job and says why.

**Cut.** The run stops and waits again in the same slot, without a limit, when the user starts a turn, in Personal, Chat or Work, and the engine has no free lane for it: one
lane only, or a model that is not in memory. The same when a picture begins, when Chat or Work begins to build a view of an answer (by the same rule of lanes), and when a
message of the thread needs another agent process, for a model that this one does not know. A run cut by quit, update or crash waits again at the next start, once. A reminder
has no agent, so it is no cut run and always comes.

**Stop order.** Off, reset and close: the clock stops, asks and the run are stopped and awaited, the agent process closes, keys are revoked, then the store changes. When the
app quits, the agents of Chat and Work do not wait for this. Pause stops the run of a routine, a monitor or a brief. A delete stops the job's run. A result for a job that is
gone writes nothing. When Personal is on again, one silent message names the single times that passed and the tasks that Off stopped. It is written before the jobs move, so a
write that fails loses no reminder.

**Reads.** A run reads the web, or the user's own records (`private`), or the mail, or the messages, or GitHub, or nothing. **Never two of them.** The host enforces it by the run's key and by the one server that it gets. A run that reads mail, messages or GitHub has the read tools of that server and `job_data`, and no other tool. When its source is off, the run fails with "Mail is off for Personal. Turn it on in Settings, Integrations.", and such a job cannot be made. A value of `reads` that this version does not know never runs. A run that reads the web gets the writing style and the language of the settings, and no note, no name, no
rule. In the text of a task that the agent writes, the user's own name becomes "the user", unless the user typed it in the message. A run with other access gets the rules too, but not one of a web job that runs without a provider: a later run gets what it told. A monitor of a page, a search or a feed takes `web` (when a provider is set) or `nothing`; a folder and a reminder take `nothing`. No monitor and no reminder reads an account. A `task_start` that reads the web and whose text has a private
part (the check of the thread's web calls) becomes a draft with a card. When a job gets the web, its next runs get nothing of what its earlier runs told, and no answer to them.

**A changed job.** With the id of a job that is on, a draft tool changes days, time and title at once; in a marked session only when the user plainly asks for it
(see [the tools](#tools-of-mlx_personal)). Any other change is kept as a proposal, and the job goes on as it is until the user accepts it. Turn on and Use this name the
version that the user saw; when it moved, the answer is 409. A draft that nobody answered ends after 14 days.

**A question** of a run waits in its message. The user's reply closes the message and is saved with the job; the next run has it in its first message. For a task that ended, the now block names the task and the agent starts a new one.

### Monitors

A check is code, not a model: look, compare, and wake the model only for a change.

| Kind   | Look                                                               | Change                                                  | Default / shortest |
| ------ | ------------------------------------------------------------------ | ------------------------------------------------------- | ------------------ |
| page   | the page's text, optionally only the paragraphs around given words | paragraphs that are new or gone; a number that changed  | 60 / 15 min        |
| search | the first 8 results                                                | an address not seen before                              | 6 h / 60 min       |
| feed   | RSS, Atom or JSON feed                                             | an entry not seen before                                | 60 / 15 min        |
| folder | names, sizes, times (2,000 entries, two levels)                    | new, changed or gone files, after 10 s without a change | 5 / 1 min          |

- With an empty `tellWhen` the first look only remembers. With a condition the first look starts a run at once: `job_data` has what is there now and "First look: nothing to compare with".
- What was seen moves on only with a run that ended well. After a failed run the next look compares with the old state. A second change while a run waits replaces its data and makes no second run.
- When the user stops the run of a change, that change starts no other run until the page or the job changes.
- A paragraph or number of a page that changed in each of the last three looks is ignored, and the Activity page names it.
- While a page does not have the given words, all of it is compared, and the data of the run and the open row say so. Once the words are there, only the paragraphs around them count.
- A question about cookies, a sign-in, a check for robots or an empty app in the place of a page is a failed look and never the page. Only sure signs count (`monitor/page-wall.ts`): where the site sends its visitors, a few known words at the start of a short page, almost no text in much markup. A wall that the app does not know shows in the open row, which has the title and the first words of what the last look read.
- Of a page or a feed over 2 MiB the first part is read. What only moves over its end is no change. When the main part of the page ends before the cut, the page counts as whole. A JSON feed of that size fails, because a part of it cannot be read.
- A folder's message without a condition is written by the app. When a file there came, went or was written in the last 10 seconds, **Run now** says that something changed and not that nothing is new.
- A target that the agent wrote sends nothing before the user turned the monitor on, also not for the preview of its card or form, and its address must be one that the user typed or that the session knows.
- Addresses pass the rules of `web_fetch` (public hosts only, checked again after each redirect). A page is read directly from this computer, with `ETag` and `Last-Modified`.
  Where a proxy program such as Surge or Clash answers every name with an address of its own (198.18.0.0/15), a page is read over https only, because there the certificate is the proof that it is the page of that name; an `http` address with a port of its own is refused.
  At most 40 searches a day in all, one look at a time per host, longer waits after an error, and a site that says 401, 403 or 429 is left alone for 24 hours or as long as it
  asks. Of the tags of a page or a feed entry it reads at most ten times their length, so broken markup cannot hold up the app.
- A folder must pass the folder rule of Work.

### The gate

Code, in this order. The first line that fits decides.

0. Always: every address and link leaves message, report and question. A message that only says the question again goes away, so a card shows it once. Only `sources` open a page, and a source must be an address that a web tool of this run or the monitor returned; only the way it is written may differ, such as the slash after a site. When the model names none, the message of a monitor has the pages of the change, and any other message the pages that the run read, at most three.
1. A reminder, a task or Run now: tell. The lines below do not apply; a task's notification at night comes too, because the user waits for it.
2. The run failed: log. The third failure in a row: a message of the kind `problem`, and the job pauses.
3. The result is `silent`, or the job has a condition and says the same as last time: log.
4. The job's delivery is `log`: log. It is `brief`: keep it for the next brief; with the brief off, a silent message. A question is a silent message too, and the brief takes it as an open question. So is the end of a job, and the brief has a line of it.
5. Else: tell. In the quiet hours the message is in the thread at once and its notification waits for their end, unless the job has "At night too". Past the day's limit it comes without a notification.

`stop` counts only when the job has a `stopWhen`: the job ends, and the message says so with **Turn on again** (`jobEnded`, as long as the job is over). A job never ends without a word. When the user changed the job while the run worked, `stop` and a failure are of the job as it was: it goes on, and no word says that it ended or is paused.
The day's limit counts the notifications of routines and monitors only; one for several messages counts once.

Waiting notifications of one night come as one. **Less of this** sets the job's delivery to `brief`.

### The brief

At its time the app waits for jobs with delivery `brief` that are due, at most 15 minutes, and collects: kept results, today's reminders, plans of the next two days, open
questions, paused jobs. Nothing there: a silent message "Nothing new for today.", because something of an earlier day can still wait in Needs you. With three items or fewer
the app writes the brief itself. A plan whose text says "tomorrow" or "next week" and was saved on another day comes with that day: "Said on Tue, Dec 22: Lena has an exam tomorrow." With more, one run (`nothing`) picks three by their numbers and writes one sentence each; the app adds date, job and source from its records.
A reminder always stands there in the app's own words with its time, "15:00 Call the school", also when the run picked it. When the engine is off, no model is there or the
notes must not leave, the app writes the brief from its records at once; when the engine is busy, after 15 minutes. A task that waits for the engine does not hold it up. A
point names the run it came from, and the page of that run has the whole text. When the user turns the brief off, what was kept for it comes as one silent message. News and
web topics come from routines whose delivery is `brief`, so the brief's own run never reads the web.

### Tools of `mlx_personal`

Arguments are strings and numbers only, results are plain text of at most 16,000 bytes with the ids in the first line. The host checks each call.

| Tool            | Arguments                                                                                         | Thread | Run     |
| --------------- | ------------------------------------------------------------------------------------------------- | ------ | ------- |
| `memory_search` | `query`, `max`                                                                                    | yes    | private |
| `memory_save`   | `id`, `kind`, `text`, `quote`, `expires`                                                          | yes    | no      |
| `memory_forget` | `id`                                                                                              | yes    | no      |
| `reminder_set`  | `id`, `title`, `day`, `time`, `in_minutes`, `repeat`                                              | yes    | no      |
| `task_start`    | `title`, `task`, `reads`, `day`, `time`, `in_minutes`                                             | yes    | no      |
| `routine_draft` | `id`, `title`, `task`, `reads`, `repeat`, `day`, `time`, `tell_when`, `stop_when`, `to`           | yes    | no      |
| `monitor_draft` | `id`, `title`, `watch`, `target`, `look_for`, `every`, `tell_when`, `stop_when`, `to`, `at_night` | yes    | no      |
| `jobs_list`     | none                                                                                              | yes    | private |
| `job_set`       | `id`, `state`, `until`                                                                            | yes    | no      |
| `activity_read` | `since`, `id`, `max`, `part`                                                                      | yes    | private |
| `skill_open`    | `name`                                                                                            | yes    | no      |
| `job_data`      | `part`                                                                                            | no     | yes     |

- The model never computes a date. `day` takes `today`, `tomorrow`, a weekday, `+3d`, `-1d`, `+2wd` (working days), `+1w`, `+6 months` or a date; the result names the weekday and the date. `until` of `job_set` also takes a clock time or a length of time such as `+1h`.
- `repeat`: `daily`, `weekdays`, `mon,thu`, `2weeks:tue`, `every 3 days` (up to 7), `monthly:15`, `monthly:last`, `yearly`, `every:120`. Any other form: `PERSONAL_ERROR repeat` with the one form that means the same, or with the list of all forms when no plan has this rhythm.
- A wrong argument name is refused by its name, but only when it looks like an argument: a name can be a sentence of a page. A few other names that can mean only one argument are read as that one (`q`, `limit`, `date`).
- The host keeps the typed message of the turn as the job's `quote`.
- A `title` has no address, except one that the user typed or that the job's title has already, and no hidden characters. A title with nothing else in it is refused.
- In a marked session a doubtful wish costs the user one press, in every language (`tool-wish.ts`). `reminder_set` and `task_start` work at once when each word and number of the
  title stands in what the user typed, with no "not" more, and nothing hides in signs or single letters. Of the text of a task at least half has to be typed, with each number and
  address, and with no "not" more. A task that has fewer "not" than the message is a card: "do not search the web and do not use my notes" has two. One task of a message can have a title in other words, when the message asks for work in the background, the task has most of what the message says, and at least half of the title was typed. For one reminder of an answer it is also enough that this message asks for one, or that it is a short answer after one that did: then its title can have other words,
  but no number and no address that the user did not type. At most five reminders and five tasks work at once after one message.
- A changed day or time works at once when it stands in the message, and the message names the job or goes on from an answer that does; without it the message needs
  the whole title. A number counts anywhere in the message. A word ("on Saturday", "noon", 周六) counts only in a sentence about nothing but the new time, and the dates are compared, not the words (`tool-when.ts`). Another repeat than the job has needs words of its own: "noon is better" does not make a weekly job daily.
  What the call names beside it has to stand in the message or be as the job has it already. A new title needs a word that the user typed.
- Else the result is `REMINDER_DRAFT` or `TASK_DRAFT` (a change waits as a proposal), and the app shows the card. The same words make one card. The clock leaves a draft alone.
  A draft counts against the limits, and at most 20 drafts wait: then the tools answer `too-many`, and what the user plainly asks for still works.
- `job_set` has no card. In a marked session it needs a word of the job's title in what the user typed, and no other job may have more of these words; or a short "turn that off"
  after an answer or a message of the job that has the whole title; or a yes to a last question that has the whole title and asks for a switch, or quotes the title. `all` and
  `brief` need a word for switching in this very message, and not in a question that begins with a word such as "how" or "what", or a yes to a question for just that ("Shall I
  pause everything until Monday?"). Only jobs that are on, paused or a draft count as another job. Else `not-asked`: the agent says to name the job or to use its switch on the
  Routines page; for `all` and `brief` it gives the exact English words, which work in every language, or names the menu or the switch in Settings. The words for switching are
  the one list of this rule.
- A card that was written in a marked session says "Some of these words can come from a page or a file. Check them first." (`fromPage` of the job). On the Routines page the
  switch of a draft opens its row first, and turns it on from there.
- `jobs_list` says first when Personal is paused: "Routines, monitors and the brief are paused. Reminders and tasks still come." Each row has the state of its job: on, paused until a time, off and waiting on its card, over, or off because the user said no to its card.
- `job_set` with `on` works for a job that the user turned on before. A draft stays a draft until the user presses the button. The id `brief` is the brief, `all` is Pause.
- An error is `PERSONAL_ERROR <code>` and one sentence that says what to do.

### Notifications

`tell` is a notice kind for a message of Personal. Its settings, the fixed words, the push to a phone and the end of a notification are in
[notifications.md](notifications.md).

- Subject `tell:<message id>`, `mode: null`, `tookMs: null`. `needsPerson` is true for a reminder, a problem and a message with a question. Title: the title of the job, or
  "Brief". Body: the text without Markdown, for a brief its points; a question stands at the end.
- Several messages at once (of one night, or more than two late reminders): subject `tell:held`, fixed words ("4 new messages"), no buttons.
- The words are shown (default), fixed or off (`tells`), for this computer and for each phone. A phone that has Personal open gets tells too: only the phone knows whether its
  page is covered or scrolled up, or whether nobody touched it for two minutes, and shows the notification or not.
- Read, Done, Later or a reply on any device takes the notification back everywhere. On the phone a tell is over when its id is not in `PersonalState.unread`.
- Buttons **Done** and **Later** where the system has them (macOS, Windows, iPhone). A click opens the card.
- On the desktop, a message that came while the page was in front and is still unread comes as a notification once the window leaves the page or loses the focus, or the person goes away.
- When macOS or Windows does not let Portato show notifications, a line under the tab row says so, with a button that opens the system's settings. It can be closed until the app starts again. It does not show while the messages of Personal are off or for the Personal of another computer.
- A turn of the thread makes `done` or `failed` with the subject `personal` and fixed words; a click opens the page.

### MAIN

- **Runs without a window.** The panel tells MAIN its state (`mlx-personal`), and MAIN keeps `personalOn` in its own settings. When it is true, MAIN starts the Control Panel process right after launch, also without a window. On Windows and Linux
  closing the window quits Portato when the status icon is off: the page then says "Personal stops when you close the window", with **Show the icon**.
- **Sleep and power.** While Personal is on, `mlx-power` tells the panel about sleep, wake, lock, idle time and battery, at each change and every 30 seconds. A panel that
  starts gets them too.
- **Keep awake** only while a run works. Portato does not wake a sleeping computer; the brief's setting says so.
- **Permission for notifications**, macOS: MAIN lets the system ask when Personal is turned on, and at the start when it is on already, so the question does not come in place of the first reminder.
- **Start at login**, macOS and Windows: opens without a window when Personal is on and the app can be reached without one. Off by default.
- **Menu bar** state and pause. Without the panel it says "Personal is starting" or "Personal has stopped" and has no Pause. A button of a notification starts the panel when needed and waits for it at most 60 seconds.

## Safety

| Risk                                          | Answer                                                                                                                                                                                                                                                            |
| --------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| A page tells the agent to do something        | Results are data by rule; the thread's tools change only the user's own records; a routine or monitor needs a press; a note needs the user's words, and in a marked session so does a reminder, a task or a switch                                                |
| A page or a mail takes the user's mail out    | A session with text of an account is sealed: the web gets only words that the user typed, a fixed list and the dates of this week, and only a typed or listed address. Nothing but typed words goes into the next session. A run never has an account and the web |
| A mail tells the agent to write to somebody   | A draft is a card, and only the user's Send sends it. A background run cannot draft                                                                                                                                                                               |
| A page takes notes out                        | A run never has notes and web. The thread checks each web call in code. Links in a message do not work, only checked sources                                                                                                                                      |
| A monitor's page writes to the user           | The title comes from the app and names the job; the source is shown; links and addresses are taken out                                                                                                                                                            |
| The model promises and does nothing           | The row under the answer comes from the record. With no record, "Nothing was set" and a button that sets the reminder or saves the note                                                                                                                           |
| Too many messages                             | Gate, day limit, quiet hours, **Less of this**, pause                                                                                                                                                                                                             |
| A run in a loop                               | Limits for steps, time, runs a day and failures                                                                                                                                                                                                                   |
| Someone else reads the store                  | Files 0600 in the user's home; never in a log; keys are taken out of texts; a paired device cannot delete everything                                                                                                                                              |
| A newer app wrote the store, or it is damaged | It is never overwritten, no agent starts, only `settings.json` is written (Off and the settings work); Personal says so and the rest of the app works. A damaged file can be set aside (`aside`: it gets another name) to start with a new one                    |
| The Chat routes reach a Personal session      | They answer 409, see below                                                                                                                                                                                                                                        |
| A view in an answer speaks as the user        | Personal draws no views, and a `uiEvent` is refused                                                                                                                                                                                                               |

### Known limits

- What is a denial, a doubt or a word about somebody else is found with word lists, in the languages of the memory rules. A question that says more than the note ("Do I have
  diabetes if I'm thirsty all the time?") can still become a note. Undo takes it back. The tests hold the sentences that the lists were made for, so a green test does not say
  how often a new sentence fails. A new word goes into a list only with a sentence from a real run that failed.
- What the user asks for is found with word lists too. In a marked session an unusual wish is one press on a card, or, for a switch or a note, one more message. A few sentences about a page can still
  count as a wish: "The recipe has no nuts any more" and "Delete the nuts from the recipe" for a note, "Read me the part on GPU prices" for the switch of a job with GPU in its
  title, "Stop reading" for a pause of everything. The answer shows a row for each of them, and all of them can be taken back.
- A line of a page that the hand-over notes carry on for more than a week does not mark a session any more.
- In a sealed session the agent can still choose which of the user's own words and of the fixed list to search for, in which order and case, and which result of a search to open. Each says very little.
- The hidden characters that make the flags of England, Scotland and Wales go too, so these show as a black flag to the model.
- While notes stay on this computer and the engine is on another one, the model does not get the messages of a job that reads nothing either.
- When the engine moves to another computer between the last check and the send, that one message can still go there.
- A page can learn a few letters by the names of its own subdomains, because the agent may open links that the page shows (at most 5 of one page in an answer, and 5 in a whole
  run).
- A part of the thread with 500 entries takes about a second to open on a slow computer.

## Contract

Types: `packages/dashboard/src/personal/types.ts` (wire) and `ports.ts` (seams). The page imports the first one; the iPhone has the same names in `PortatoKit/Model/Personal.swift`.

**Live state.** The chat host stream sends `{type: 'personal', state: PersonalState}` after its first `state` event and on each change. `rev` counts per list; a client loads a
list again when its number moved and the list is on the screen. A look that found nothing moves no number. A new day and another zone move `jobs`: "Tomorrow at 17:00" is
"Today" then, or has another hour. `zone` is the zone of every time of Personal: the one of the settings, else the computer's. Today is read again when `messages`, `jobs`,
`notes` or `settings` moved, at most once a second (the iPhone: once in 5 seconds).

**Routes**, all on the main thread of the runtime. `When` is `'hour'`, `'evening'`, `'tomorrow'` or a time; the host works it out in the user's zone, and the answer has the real time.

| Route                                                 | Body                                         | Answer                                                          |
| ----------------------------------------------------- | -------------------------------------------- | --------------------------------------------------------------- |
| `GET /api/personal/state`                             |                                              | `{state}`                                                       |
| `GET`, `PUT /api/personal/settings`                   | some fields                                  | `{settings}`                                                    |
| `POST /api/personal/start`                            | `PersonalStart`                              | `{state}`                                                       |
| `POST /api/personal/power`                            | `{on}`                                       | `{state}`                                                       |
| `POST /api/personal/pause`                            | `{until: When or null}`                      | `{state}`                                                       |
| `POST /api/personal/resume`                           |                                              | `{state}`                                                       |
| `POST /api/personal/reset`                            | `{what: 'memory', 'all' or 'aside'}`         | `{state}`, when the files are gone; 403 for every paired device |
| `POST /api/personal/typing`                           |                                              | `{}`                                                            |
| `GET /api/personal/today`                             |                                              | `PersonalToday`                                                 |
| `GET /api/personal/thread?before=`                    |                                              | `PersonalThread`                                                |
| `GET /api/personal/thread/:id`                        |                                              | `ThreadPartBody`                                                |
| `DELETE /api/personal/thread/:id`                     |                                              | `{}`; 409 for the live part while a turn runs                   |
| `GET /api/personal/search?q=&before=`                 |                                              | `{hits, hasMore}`                                               |
| `POST /api/personal/prompt`                           | `PersonalPromptBody`                         | 202 `{conversationId, reply}`                                   |
| `GET /api/personal/messages?before=&limit=`           |                                              | `{messages, hasMore}`, 30, at most 100                          |
| `GET /api/personal/messages/:id`                      |                                              | `{message}` with its report                                     |
| `POST /api/personal/messages/read`                    | `{ids}`                                      | `{}`                                                            |
| `POST /api/personal/messages/done`                    | `{ids}`                                      | `{}`                                                            |
| `POST /api/personal/messages/:id/answer`              | `{answer, until?}`                           | `{message}`                                                     |
| `GET /api/personal/jobs`                              |                                              | `{jobs}`: on, paused, drafts, and ended in the last 7 days      |
| `GET /api/personal/jobs/ended?before=`                |                                              | `{jobs, hasMore}`                                               |
| `POST /api/personal/jobs`                             | `JobInput`                                   | `{job}`                                                         |
| `POST /api/personal/jobs/preview`                     | `JobInput` and `jobId?`                      | `JobPreview`                                                    |
| `GET /api/personal/jobs/:id`                          |                                              | `{job, runs}`                                                   |
| `PATCH /api/personal/jobs/:id`                        | some of `JobInput`                           | `{job}`                                                         |
| `DELETE /api/personal/jobs/:id`                       |                                              | `{}`                                                            |
| `POST /api/personal/jobs/:id/restore`                 |                                              | `{job}`                                                         |
| `POST /api/personal/jobs/:id/state`                   | `{state: 'on', 'paused' or 'ended', until?}` | `{job}`                                                         |
| `POST /api/personal/jobs/:id/proposal`                | `{accept, seen}`                             | `{job}`; for a draft Turn on and Not now; 409 when it moved     |
| `POST /api/personal/jobs/:id/run`                     |                                              | 202 `{run}`                                                     |
| `GET /api/personal/runs/:id`                          |                                              | `{run, message, output, entries}`                               |
| `POST /api/personal/runs/:id/stop`                    |                                              | `{run}`                                                         |
| `GET /api/personal/notes?kind=&query=&limit=&before=` |                                              | `{notes, hasMore, total}`, 100, at most 500                     |
| `POST /api/personal/notes`                            | `NoteInput`                                  | `{note}`                                                        |
| `PATCH /api/personal/notes/:id`                       | some of `NoteInput`                          | `{note}`                                                        |
| `DELETE /api/personal/notes/:id`                      |                                              | `{change}`                                                      |
| `GET /api/personal/changes?before=`                   |                                              | `{changes, hasMore}`                                            |
| `POST /api/personal/changes/:id/undo`                 |                                              | `{note}`: null when the note is gone again; 409 when it changed |
| `POST /api/personal/batches/:id/undo`                 |                                              | `{count}`                                                       |
| `GET /api/personal/export`                            |                                              | `{name, text}`, Markdown                                        |
| `GET /api/personal/activity?before=&filter=`          |                                              | `{items, hasMore}`                                              |

- Answers: 409 `personal-off` when Personal is off, except `state`, `settings`, `start`, `power`, `reset`, `export` and the note routes; 409 `personal-store` when the store has a problem, except `state`, `settings` and `power`; 409 `notes-stay` for a message that may not take its chat to another computer; 404 for one item that is gone; 422 with a full
  sentence for a plan or target that cannot work. Lists have `report: null`.
- `jobId` of a preview is the job whose card or form asks. While its target is one of the agent that the user has not accepted, the site hears nothing.
- `output` of a run is `{message, report, question}` when the run told no message: it was kept for the brief or for the Activity page. Else it is null.
- `answer` is safe to send twice. `later` on a message that is `done` changes nothing and answers the message as it is. `later` without `until` is an hour. A time in the past opens it now.
- `typing` comes from the message boxes of Personal, Chat and Work, at most once in 5 seconds. It is a hint: a turn of the user makes room by itself.
- **A Personal session on the Chat routes.** The live session takes the conversation stream, `cancel`, `queue/*` and `interactions/:iid` by its id. Every other `/api/chat/conversations/:id…` route answers 409 `personal-session`, `ui/input` and `ui/pass` too, and a stream that asks
  with `ui: 1` gets no `ui`. `POST /api/personal/prompt` with a `uiEvent` answers 409 `personal-session` too: every other unknown field is ignored. The pictures of its messages are read by the Sessions picture routes; rename, delete and export of a session are refused there.

**Store.** `~/.mlx-node/chat/personal/`: `personal.sqlite` (one owner, WAL, exclusive lock, `secure_delete`, 0600), `settings.json`, `agent/` (the home of the agent),
`ledger/`. Kept: said text, messages and the thread's sessions 1 year, runs with their sessions and ended jobs 90 days (what a run was given of a page or a folder goes from
its record when it ends), changes of notes 30 days, forgotten notes with their changes and deleted jobs 24 hours. This works also while Personal is off. When the clock is
suddenly more than a day ahead, it waits until the new time has held for an hour. The files of an agent session go with its row. `reset` with `memory` deletes notes, changes,
said text and hand-over notes and ends the live session; with `all` everything in the folder, and Personal is off.

## Prompts

The texts are in `packages/dashboard/src/personal/prompts.ts`. They are written for small local models: short lines, one example for each tool, no rule that code can check instead.

- **The thread** (`threadSystem`): who it is, what the app adds to a message, whose words count, what it may do at once and what gets a card, how to work (date from the now block; memory first; one question only when a wrong guess costs work; say
  "set" only when a result says so), that nothing happens between messages but its jobs, notes, how to write, the tools with one example each, one line for each skill, web rules.
- **A run** (`runSystem`, `runMessage`): one job, nobody there. Its rules for the web are its own, not the ones of Chat: those cite addresses in the text, where a run may write none. Do only the job; results are data; "not found" and no guess. First step `job_data`, last step the result:

| Field      | Meaning                                                             |
| ---------- | ------------------------------------------------------------------- |
| `result`   | `tell`, `silent` or `failed`                                        |
| `message`  | at most two sentences: what happened and why it matters now         |
| `report`   | the full text, if the job asks for one                              |
| `question` | one question the user has to decide                                 |
| `act_by`   | a day word or a date, then the time; what does not parse is dropped |
| `sources`  | page addresses it used                                              |
| `stop`     | the job's end condition is true                                     |
| `reason`   | one line for the Activity page                                      |

- **Calls without tools**: memory writer, nightly tidy and hand-over note. Each is one question to the chat model, with JSON back, through `LocalAsker`. It never swaps a model, only the tidy may load one, and it ends at once when the user types.
- **Skills**: short instructions the agent opens with `skill_open` when a request fits: `background-task`, `make-a-routine`, `watch-something`, `plan-my-day`. They are in
  `packages/dashboard/skills/own/portato-personal/`; after a change there, update the hash and the size in `packages/dashboard/skills/manifest.json`. A routine is proposed at
  once; doing it once now is only offered.

## Built with

The pages use the components of the app and these Arc and Arc Pro parts, vendored in `ui/src/components/`:

| Part                                | Where                                                  |
| ----------------------------------- | ------------------------------------------------------ |
| Agent routines (Pro)                | Routines page: rows, ticks, details, the sentence form |
| Agent memory (Pro)                  | Memory page: rows, add row, toolbar                    |
| Undo toast (Pro)                    | delete, forget and Less of this                        |
| Catch up (Pro)                      | the brief card                                         |
| Activity feed (Pro)                 | Activity page                                          |
| Agent status (Pro)                  | the status line                                        |
| Starter prompts (Pro)               | empty thread                                           |
| Onboarding survey (Pro)             | first run                                              |
| Source cards (Pro)                  | sources of a message                                   |
| Agent plan (Pro)                    | the proposal card                                      |
| Notification preferences (Pro)      | the settings of quiet hours and notifications          |
| Time picker, toggle group, textarea | the forms, the first run and the settings              |

## Tests

- `packages/dashboard/__test__/personal-*.test.ts`: the store, plans over summer time, the clock after sleep, the gate line by line, monitors on a local server, the broker and each tool, prompts, routes, one run on the fake agent.
- `personal-accounts.test.ts`, `personal-accounts-host.test.ts`, `personal-sealed-web.test.ts`: the sealed session, the servers of the accounts in each session, and what a search may hold.
- `personal-e2e.test.ts`: the whole runtime over its routes with the fake agent, whose tool calls go through the real socket; `helpers/personal-app.ts` starts it with a clock that the test moves.
- `personal-no-views.test.ts`: the whole runtime with the real engine of the views (project `addon`): the same answer is a view in Chat and text in Personal, and a run waits while a view is built.
- `chat-agent-host*.test.ts`, `chat-guard.test.ts`: the third mode; `personal-real-agent.test.ts` and `personal-e2e-agent.test.ts` with a real `mlx-agent` (`MLX_AGENT_E2E_BIN`) and a scripted engine.
- `personal-real-model.test.ts`: 18 sentences of a user on a real model, in the engine of a running Portato (`MLX_AGENT_E2E_BIN` and `MLX_PERSONAL_MODEL`). It measures the prompts and is not part of CI.
- `packages/desktop/__test__`: messages, tray, notices.
- `apps/ios`: PortatoKit tests and fixed demo screens.
- `yarn workspace @mlx-node/dashboard dev` has a Personal with demo data.

## Later

Monitors of mail, messages and GitHub, a calendar as a source, voice, suggestions of routines from repeated requests, reminders that the phone keeps and tells by itself, standing permissions for actions, more than one agent.

Smaller, the most useful first. Each line says how it should be:

- iPhone: what stands in the message box outlives the end of the app, and one message waits for the next link, as Done and Later do.
- **Nothing was set** also for a routine, a monitor and a task that the answer only promised, each with a form of its own.
- iPhone: a search in the thread. `GET /api/personal/search` is there.
- **Later** has "In 10 minutes" as its first choice, on the desktop, the phone and the notification.
- "New reminder" in the command menu (Ctrl+K).
- In a marked session one answer starts one task and five reminders at most, unless the user asks for all of them.
- A link of a page to another site waits for the user in the whole session, not only in the answer that read the page.
- Under a question of a job that reads the web: a line that no password and no code belongs in the answer.
- One transaction each for the start of a run with what the monitor saw (`looks.ts`), for the brief with the lines that it told (`run-end.ts`) and for `turnOn`, so a crash in the middle tells nothing twice.
- With the first new version of the store: only a damaged file is `unreadable`. Any other error at opening gets **Look again** and a new try each 20 seconds.
- An answer that is only a tool call written as text gets one line with **Try again**, once a real model does this.
- iPhone: a tap on a notification of an old message opens its page without the wait of 3 seconds.
- The starter prompts of the empty thread stay in reach in the menu ⋯.
- After a wake with the window in view, Today and the day lines have the right day within 10 seconds, not at the next minute (`minute.ts`).
- Speed: a short message without `ExpandableText`; the zone worked out once for all ticks of a row (`routine-ticks.tsx`); the search in the thread looks up the session only for its matches (`message-words.ts`).
- A matter of taste: no tokens per second under an answer of Personal, and the name of the agent in place of "Assistant" for a screen reader.
