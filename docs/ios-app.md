# iOS app

`apps/ios` is the Portato app for iPhone and iPad. It is a client of the desktop app's Remote access feature: it pairs
with a computer, and then shows that computer's Personal, Chat, Work, Images and engine. No model runs on the phone.

```
Portato (SwiftUI)          apps/ios/Portato            PortatoNotify  apps/ios/PortatoNotify
   │  views only                                          │  the words of one notification
PortatoKit (Swift package) apps/ios/PortatoKit            │
   ├─ Session    HostSession, ThreadStore, the event reducer, PersonalStore, ImagesStore, Uploads
   ├─ Model      wire types, read from loose JSON         │
   ├─ Code       the colors of code blocks: a scanner, no grammar files
   ├─ Pairing    Bonjour list, request to pair, codes     │
   ├─ Demo       the computer of "Try the demo": no network, no Keychain
   ├─ Push       the three switches, an address and a key for each computer
   │     └──────► PortatoPush ◄───────────────────────────┘  a second library of the package:
   │                                                         the push keys, opening the sealed words
   └─ Remote     pinned TLS, HTTP, RPC, relay, Keychain
        │
        │  TLS 1.3, X25519MLKEM768, pinned certificate
        ▼
packages/desktop/src/remote/gateway.ts  on the host
```

Both parts need iOS 26. CryptoKit has ML-DSA-65 from that version, and the system's TLS then offers X25519MLKEM768 by
itself. The host refuses any other key exchange. No public API reads the group that a connection used.

## How it connects

| Step           | Path                                                                                                |
| -------------- | --------------------------------------------------------------------------------------------------- |
| Find a host    | Bonjour `_portato._tcp`, an address, or a pairing code                                              |
| Check it       | `GET /remote/info`: the pin, the host id and the ML-DSA signature must agree                        |
| Pair           | `POST /remote/pair/request`, Approve on the host, then the PIN and the verification code            |
| Use it         | `WS /remote/rpc`: the dashboard's own routes and streams (`packages/dashboard/src/rpc/protocol.ts`) |
| Away from home | The Cloudflare relay. The same pinned TLS runs inside the relay stream                              |

The app always asks for Full control (`scope: "control"` and `deviceKind: "mobile"` in both pairing requests). Engine
only lends a computer's models to the agent on another computer, and a phone has no agent. So the host's dialog offers no
choice of access for such a request. The sharing mode Engine only limits computers only: a phone can still ask, its owner
approves it with Full control, and a later change to Engine only does not cut it off. Off cuts off every device.

The host keeps `mobile` from the pairing. It never takes it from a later call, so a paired computer cannot lift itself
over an Engine only setting. The kind is what the device says about itself: an owner who does not trust a device with
Full control must not approve it, and Forget ends its access. A PIN or a pairing code that the owner opened for Engine
only gives no more than that: a phone must send a request. An older host ignores `deviceKind`, and the app says what to
change there.

The host keeps one row for each device. Every pairing sends the app's device id (`deviceHostId`), and a new pairing ends
the older ones that have the same id. The id is only what the device says: it can end a pairing, and it never gives
access. Forget in the app sends `DELETE /remote/pair` with the device's own token, so the host removes the row at once.
A host that is away then keeps the row until the next pairing. The id is in the Keychain for this device only, so an
iPhone or iPad that got the app's data from a backup has its own id and its own row. An app that was deleted and
installed again has a new id too, so the owner revokes its old row by hand. A computer that forgets a host sends the
same request.

iOS tells an app only the model as the device name, unless Apple grants the entitlement
`com.apple.developer.device-information.user-assigned-device-name`. So the person types the name, on the pairing page or
in Settings. A changed name goes to every paired host at once, and with each new connection.

The person types the PIN. For a computer from the Nearby list, the app fills the verification code that it computed
from the certificate, and the person compares it with the code on the computer before Pair. A fake computer has another
code. The PIN proof is a fast HMAC, so a fake computer that gets one finds the PIN at once: this is why a full PIN does
not send itself here. For a typed address, the person types the code too, and the app compares the two codes.

The app uses Network.framework and not URLSession, because App Transport Security refuses a pinned self-signed
certificate on a host outside the local network.

The token and the relay key are in the Keychain, for this device only, in the app's own Keychain group. The notification
extension cannot read them.

## A key for Legato

[Legato](legato.md), the writing assistant on the same iPhone or iPad, can use the models of a computer that this app is
paired with. It needs no PIN: the person taps Allow here, and the computer gives a second key.

```
Legato        request (id, its device id, date)  ──►  Keychain, group ai.mlxnode.apps
              opens ai.mlxnode.ios://
Portato       the sheet: "Let Legato use the models on Studio Mac?"
              Allow ──► POST /remote/pair/app, with the token of Portato, directly or over the relay
              the new key  ──►  Keychain, group ai.mlxnode.apps
              opens ai.mlxnode.legato://
Legato        saves the key as its own, and removes the item
```

- The new key can use the models only: its scope is `inference`, and the computer takes only the calls that Legato needs
  ([the list](dashboard.md)). Legato never gets the token of Portato: with that one, an app can run commands on the
  computer. `LegatoAccess` refuses an answer with another scope or from another host.
- The computer lists Legato under this phone. Revoke there ends both keys, and Legato can be ended alone. Forget in this
  app ends both only when the computer answers: this app has no key any more to ask it again. Legato has its own Forget.
- A link has no data, because any app can open one. Portato looks for a request when it starts, when it comes to the
  front, when a link opens it, and after a pairing. A request counts for 10 minutes, and "Not now" removes it.
- The sheet has a window of its own above the app (`LegatoCare`). It closes nothing: a sheet below it can have a text that
  is not saved.
- When the computer gave a key and Legato cannot get it, the app ends that key with `DELETE /remote/pair` and the new
  token. This covers a Keychain that does not take it, a wrong answer, and "Not now" while the computer still answers.
- Only the two apps have the group. No extension can read it, and each item is for this device only. The Keychain
  outlives an app, so Legato takes only the answer to the request whose id is in its own defaults.

## Rules

- The host can be newer than the app. Read each field from `JSON` with a default, and draw nothing for an unknown kind.
- `ThreadState.apply` is the same reducer as `applyConversationEvent` in
  `packages/dashboard/ui/src/lib/chat-store.ts`. Change both together.
- The host checks request bodies for exact fields. A new field in `InteractionAnswer.body` or `NewConversation` must
  exist in `packages/dashboard/src/chat/route-input.ts` first. The routes of Personal leave out a field that they do not
  know (`packages/dashboard/src/personal/route-input.ts`).
- `ChatMode.personal` is there to read a conversation, and `ChatMode.listed` has the two modes with a list. The routes of
  Chat and Work refuse a session of Personal, except those of its stream, its cards and its queue.
- A new Work conversation sends a `draft` id and the permission mode that the screen showed. Without them the host
  starts it in Ask, whatever the default in its Settings is.
- A login card can be answered on the host only. The password never leaves it.

## How a person moves around

```
Sidebar (drag right, or the menu button)     Page
┌──────────────────────────┐                ┌──────────────────────────┐
│ Personal                 │                │ Personal, or             │
│ Chat · Work · Images ·   │   a tap on     │ the start page, or       │
│ Engine                   │   a row ──►    │ the conversation, or     │
│ conversations of Chat by │                │ the Images page, or      │
│ day, of Work by folder   │                │ the Engine page          │
│ New chat · search · ⚙    │   ◄── drag     │ message box              │
└──────────────────────────┘                └──────────────────────────┘
```

- `HostSession` keeps the transcript and the pictures of the last 5 conversations, so a return to one is instant. An
  older one loads again, and a message with files there can only be sent again without them.
- `App/Navigator.swift` has the state. Each mode keeps its own page, and each paired computer has its own navigator, so
  a change of mode or of computer loses no draft. A wide iPad shows the sidebar as a fixed column.
- The row of Personal has a number: how many things wait for the person. A dot says that a message came. The menu button
  has a dot too when something waits there and another page is open.
- The line "Connecting to …" or "… does not answer" comes only after 5 s without a link (`HostSession.tellsLinkIsDown`).
  The time in the background does not count, so a return to the app shows no line when the host answers in time. A
  problem that does not pass, such as "Sharing is off", shows at once.
- When the app goes to the background, the link ends the streams first, so that notifications come. Then it waits at most
  20 s for the answers of open calls that change something, and closes (`ControlChannel.finishChanges`). A return in that
  time keeps the link and reads the lists again.
- A tap on Chat or Work changes the list in the open sidebar. A second tap goes to the page.
- The sidebar is a solid panel that pushes the page, as on the desktop but with a faster spring (`Motion.glide`: 95% of
  the way in about 0.27 s). It follows the finger 1:1, keeps its speed, and a finger can take it in the middle of a move.
- The sidebar opens with a drag right from any point. Code and tables that are scrolled to the right keep the drag.
- A tap outside the field folds the keyboard, on each page and each sheet: one tap gesture on the window
  (`Design/KeyboardFold.swift`). A tap on a button does its work too. The message box, another field, a menu and an
  alert keep the keyboard; `keepsKeyboard()` marks such a box. A drag down to the keyboard also folds it.
- Work rows are grouped as on the desktop: newest folder first, 5 rows and the running ones, then "Show all".
  `ConversationGroup` in PortatoKit has the rules.
- The start page of Work has the folder and the branch under the message box, as the desktop has. The first folder is
  the one of the newest Work conversation.
- Return makes a new line in each field with several lines, on a hardware keyboard too, and it confirms the letters that
  Pinyin composes. SwiftUI alone would end the editing there and lose the letters (`Keyboard.returnMakesNewLine`).
- The rows of the search and of the list are in two lazy stacks. One stack uses a row again for the same conversation
  and then shows its old text. In the list, each section has its own rows for the same reason (`RowID`): a conversation
  that moves from "Needs you" to its folder would keep its dot.

## What a person can do with the agent

| Place on the phone                        | Actions                                                                                      |
| ----------------------------------------- | -------------------------------------------------------------------------------------------- |
| Activity button (Work)                    | Stop an agent, a run, a command or a monitor. Delete a schedule. Pause, resume, clear a goal |
| An agent's own page                       | Read its transcript as it grows, change the attempt, send it a message, stop it              |
| Long press on a message                   | Rewind to here, Fork with this answer, Copy, Select text                                     |
| The "…" menu                              | Compact now, Recap, Fork, Context, Rename, Delete                                            |
| Below an answer that did not end normally | Continue, Send again, Pick another model                                                     |
| The queue above the message box           | Edit, Send now (Work), Remove, Clear                                                         |
| "+" and `/` in the message box            | Photo, video (Work), file, folder (Work), web search, Gmail, plan, the host's commands       |
| Below the box of a new Work conversation  | The folder, or no folder, and the git branch of the folder                                   |
| Long press on a row in the sidebar        | Rename, Delete                                                                               |
| Long press on a page in the sidebar       | Remove from this iPhone                                                                      |
| Long press on a view in an answer         | Open as a page, and the menu of the answer                                                   |
| The permission sheet                      | The "never allow" rules                                                                      |
| An email draft, in Chat, Work, Personal   | Edit, Send, Discard                                                                          |
| Settings                                  | Max output tokens of the open computer, for Chat and Work                                    |
| Web search ("+" menu or Settings)         | The search provider, Firecrawl on or off, a new API key for Exa, DeepSeek, Brave, Firecrawl  |
| A card in Personal                        | Answer, Done, Later, Less of this, read the report. Turn on, Change or Not now a proposal    |
| Today in Personal                         | Mark all done. Read messages, switch, run, change, delete a routine, notes with Undo, Pause  |
| The "…" menu in Personal                  | New reminder, Pause, Export, Turn off                                                        |

- Max output tokens is the computer's own setting (`GET` and `PUT /api/chat/work/settings`, `maxAnswerTokens`), so the
  desktop app shows the same number. The menu has five numbers, and the computer's own one when it is another. A computer
  that answers without the number has an older Portato, and the row says so.
- Web search is the computer's own setting (`GET /api/providers`, `PUT /api/providers/selection`), on one page
  (`Settings/WebSearchPage.swift`) that the "+" sheet and Settings both open. A new key goes in the body of
  `PUT /api/providers/:id/key` over the pinned TLS link. The computer checks it with the provider before it keeps it,
  and a rejected key is not saved. A key that the provider could not check, or one of an account with no credit, is
  still saved over the old key, as on the desktop. A provider row with no key opens the key form, and a saved key then
  picks that provider in the same check. While a key is checked the page takes no other change, also after the sheet
  closes and opens again (`HostSession.keyChecks`). A lost answer keeps the provider in its check for 20 s, the longest
  a save takes on the host, and the list loads again after it. Remove and Check stay on the computer. A key linked from 1Password has no form: the host refuses to change
  it from a phone.
- An action that the host would refuse now stays visible, is off, and says why. The rules are in
  `History/HistoryRules.swift`.
- The app keeps Send of an email for 5 seconds with an Undo. Nothing goes to the host before that. When the card leaves
  the screen, or the phone sleeps through the end, the email does not go out and the draft stays.
- The host keeps what became of an email, and a conversation shares these records with all its forks.
- When Send had no answer, the card says so and offers no second Send before the person looked in Gmail.
- The files of a message have the host's limits (`packages/dashboard/src/chat/attachment-rule.ts`). The phone draws the
  pages of a PDF itself, 20 at most. It uses PDFKit: Core Graphics leaves out marks on a page, so text that a person
  covered would reach the model.
- A file that cannot go inside a message goes to the computer first. See "Files that go to the computer".
- `ThreadState.running`, `schedules` and `goal` (`Model/Background.swift`) follow `activity.ts` and `goal.ts` in
  `packages/dashboard/ui/src/lib`. Change both together.

## Personal

[personal-agent.md](personal-agent.md) has the design. This is the phone's side of it.

```
PersonalView ──► first run, off, "Update Portato", or the thread
    │
    ├─ PersonalThreadView   the sessions as one conversation, and the cards of messages between the turns
    ├─ PersonalBar          the queue, what the message is about, the message box
    └─ TodaySheet           today, then Messages, Routines and monitors, Memory
          │
PersonalStore ──► /api/personal/*  and the event `personal` of the computer
    ├─ PersonalThread       the parts, from the newest back; only the live one has a stream (ThreadStore)
    ├─ PersonalCopy         the last lists on this phone, for a computer that is away
    └─ TellOutbox           the answers that no computer took yet
```

- A page names the lists that it shows (`PersonalStore.use`). The store loads a list again only while a page shows it and
  its number in `PersonalState.rev` moved, Today at most once in 5 s.
- `PersonalRow` in PortatoKit places the cards, as `ui/src/lib/personal/place-cards.ts` does. A card stands before the
  first turn that began after it, so never inside a turn. Both sides test the same cases, and
  `packages/dashboard/__test__/personal-ios.test.ts` compares the two files: change them together.
- The row of a call that made a record comes from the first line of its result (`PersonalHead`), as
  `src/chat/personal/result-text.ts` writes it, and never from the words of the model. The newest proposal of a job that
  waits is a card with the whole plan. An older one on the page is a line, also from another part.
- A call that a rule of the app stopped is a quiet row and no failure: "Page not opened", and under it "The app did not
  run it" (`ToolCall.isRefusedByApp`). The agent writes there that the user refused, so the sheet of the call leaves that
  text out. Only in Personal: in Chat and Work the same text means the person.
- A note that a rule kept out is a quiet row too: "No note was saved" with the reason (`PersonalCall.NoNote`, the codes of
  `noNoteWhy` on the desktop). The same refusal is one row in a turn, and the row goes when a later try of the turn saves
  a note (`PersonalCall.idle`).
- The line of a job that is over says "Done" when its last run told the person and ended it (`PersonalJob.didItsWork`),
  else "It has ended".
- "Nothing was set" has one button, by `notSet.wish`: "Set a reminder" opens the form, "Save a note" saves the words as a
  fact, or opens the note editor with them when they are longer than a note.
- Turn on sends `seen`, the time of the version on the card. When the job changed meanwhile, the computer refuses, and the
  card shows the new one. A plan with a value that this app does not know has no Turn on: the card says to update the
  app.
- The words of the person and of Personal go through `PlainText.words`, which keeps emoji and special spaces. An address,
  a folder and a search of a monitor go through `PlainText.visible`, which shows them as codes.
- A message has `pasted`: the parts that the person did not type. iOS does not say how a text came into the field, so
  `PastedParts` compares each change with the text before it. More than 80 characters at once are pasted, but not a
  dictation that repeats most of the words it replaces. The computer takes notes only from typed words.
- What a routine does at a time is on the clock of the computer, whose zone is in `PersonalState.zone`. When the phone's
  clock shows another time then, it stands behind it: "Friday 16:00 (10:00 here)" (`PersonalTimes.planned`). The phone
  writes a plan itself (`PersonalTimes.when`), with the sentences of `planWords` on the computer, so a plan and its next
  time have one clock style, the phone's. Only a plan that this app does not know has the computer's words. The time of a
  message is the phone's own. The numbers of a date are of the Gregorian calendar, whatever calendar the phone has.
- `PersonalPhrases` and `JobPlace` in PortatoKit have the rules for the sentences that the desktop makes too, for example
  "When it rains" from the condition of a routine.
- The editor and a proposal ask the computer for the next three times, and name the stored job (`jobId`). They show only
  for a plan that repeats. A proposal asks again when its one time passes, and then it cannot be turned on. The computer
  does not look at what an agent wrote and nobody turned on yet.
- A look of a monitor that found nothing moves no number of `rev`. While a page shows a monitor whose next look is over,
  or Today counts one, the phone reads that list again once a minute (`PersonalStore.lookAgain`).
- While Personal is paused, a routine and a monitor say so in place of their next time (`PersonalStore.next`). Reminders
  and tasks still come and keep theirs.
- A message that did not go comes back to the box. When the next one is in the box already, it stays above it with Try
  again and Discard, until it goes or the person throws it away.
- Each message that the person sends moves the thread to its end (`PersonalStore.sends`), also from an old card far up. For a second after that only a finger takes the page away from its end (`EndScroll`).
- A message on its way shows in the thread at once (`PersonalStore.sending`), because the first one of a session waits until its agent runs. It goes when the live part has it, not with the answer of the request. One that comes during an answer shows in the queue only.
- The line "To: …" above a message has the words of the computer (`about` of a part). Until they come, the phone shows its own.
- What the person typed in the small editor stays when a notification closes it, until they save, cancel, or the job
  changes. A time that passed meanwhile becomes the next full hour.
- A new time turns a job on that ended. When its one time is over, its page has "Set a new time" in place of Turn on.
- Done and Later work without a link. `TellOutbox` keeps 50 answers for a day, the newest one for each message, and "in
  an hour" counts from the press. "This evening" and "tomorrow" are those of the computer's clock
  (`PersonalTimes.hostCalendar`). They go with the next link or the next state of the computer, and the card shows them
  until then. An answer that the computer can never take, because the message is gone, is dropped.
- The copy has the state and the first page of each list, no transcript and no report of a message: its page says that
  the report comes with the link. Of the settings it has only whether the brief is on and the model of Personal. It is
  closed while the phone is locked and in no backup. Every page says from when it is, and the search in Memory looks at
  the saved notes. Under the saved cards the thread says "Loading your conversation", or that it comes with the link, and
  no card counts as read while it loads. A note that the person deletes leaves the copy at once. Forget deletes the copy
  and the file of the last export.
- An answer that comes after a delete, a new start or a change of the search counts for nothing (`round` and `filter` in
  the stores), so it brings nothing back.
- A card counts as read after one second on the screen, not under a sheet, the sidebar or a kept page, and not after two
  minutes in which nobody touched the phone (`Presence`). VoiceOver and Switch Control count as somebody.
- VoiceOver says a card that comes while the page is open. The hand feels it at the end of the thread, where no
  notification shows.
- The computer sends no end of an answer to a phone that reads the stream of the live part. So the page ends the stream
  while Today covers the thread.
- Personal draws no views: a button of a view speaks as the person, and here only the person's own words count. So its
  stream does not ask for views (`ThreadStore.hasViews`), its rows have no `UiAct`, and a `ui` fence is a code block that
  Copy keeps.
- The computer can have trouble with the data of Personal. The page then says it, and Turn off still works.
- Personal's `gmail_draft` is the same card as in Chat, and a `mlx_github` call is a tool row with the GitHub mark. A
  draft of iMessage has no card on the phone, and its row says to send it on the computer. What a job reads (mail, messages, GitHub too) shows in words; the phone
  has no control to change it.
- `GET /api/personal/state` answers 404 on an older computer, and the page says to update Portato there.
- What the phone does not have: the settings of Personal, the Activity page, a search in the thread, new routines,
  monitors and tasks without words, and Delete everything, which the computer refuses to every paired device. A new
  reminder has a form, in the menu of the thread: it needs no model, so it works when none can answer.

## Files that go to the computer

The agent of Work opens files on its own computer, and the phone's files are not there. So the phone sends such a file
first, and the message then has its path.

| The picked file                                         | In Work    | In Chat                    |
| ------------------------------------------------------- | ---------- | -------------------------- |
| Picture, PDF up to 20 pages, text up to 20 KB           | In message | In message                 |
| Any other file, such as a video or an archive           | Goes up    | Stays, with "Open in Work" |
| Text over 20 KB, PDF over 20 pages, anything over 50 MB | Goes up    | Stays, with "Open in Work" |
| Picture or short PDF, and the model cannot see images   | Not added  | Not added                  |
| Empty file, locked or damaged PDF, file over 4 GB       | Not added  | Not added                  |

```
pick a file ──► UploadFile    open where it is, or a copy of a video from Photos
                    │
Attachment.read ────┤ fits      ──► in the message
                    └ does not  ──► Upload: the chip with its progress
                                       │ Uploads.start, in Work only
                                       ▼
                    PUT /api/chat/work/uploads/<id>   one part, then the next
                                       │ the last part answers with the path
                                       ▼
                    Send: { kind: "path", path, bytes }
```

- The upload starts when the file is picked. Send is off until it is done, and the box says so. Each upload is one of the
  4 files of a message.
- The host answers each part with the bytes that it has, and the phone always goes on from there. This covers a lost
  answer, a lost link and a host that started again.
- Without a link the upload waits and goes on by itself. Only a refusal of the host ends it, or a file that changed
  meanwhile, and the box shows why. A host without the route answers with 404, and the box says to update Portato on
  that computer.
- A part starts with 128 KB. It doubles up to 1 MB while a part takes less than 1 second, and halves down to 64 KB when one
  takes more than 3 seconds.
- ✕ stops an upload and sends a `DELETE`, also for a finished file that is in the box again after a failed Send. The host
  keeps a file that a message used. Without a link the `DELETE` waits too.
- `Uploads` belongs to one computer, as `ImagesStore` does. After a change of computer its uploads wait, and they go on
  when that computer is open again. They end with the app.
- iOS stops the app soon after the device locks, so the screen stays on while a file goes up. After 2 minutes without a
  link the screen can turn off again.
- Photos offers videos in Work only. A video is a file and never in memory, and the phone removes its copy after the
  upload. A copy that is left when iOS ends the app goes at the next start.
- "Open in Work" takes the text and the files to the box of a new Work conversation, after what is there. Files over the
  limit of 4 stay in Chat.

## Images

The page makes, changes and combines pictures on the computer. The computer has the models, the queue and the files
(`packages/dashboard/src/images`), and the phone shows them.

```
ImagesView ──► setup         no model yet: what to download, and the progress
           ├─► start page    no picture yet: a question and some ideas
           ├─► gallery       one tile for each family of versions, by day
           └─► ImagePage     one picture: versions, Vary, Compare, zoom, Save, Share, Delete
                   │
ImageBar  the same box on each page: words, added pictures, shape, speed, Send or Stop
                   │
ImagesStore ──► /api/images/*  and the stream { kind: "images" }
```

- An event of the stream has all the runs, and all the pictures when their list changed, so the store replaces what it
  has. The stream is open only while a page of Images is, or while a run is active.
- The stream also has the small previews of each step. The phone asks for the preview of a picture, and for the whole
  file only for zoom, share and save. On a direct link the open picture gets its whole file too.
- `ImageDraft` is the box of one page, and each picture has its own. When a run starts or ends, the page goes to another
  picture, so the store moves the words that the person types meanwhile (`ImagesStore.show`).
- While the computer draws a change, the next change waits with "Next" and starts by itself.
- A host without the Images page answers `/api/images/state` with 404, and the page says to update Portato on the
  computer. Such a host ends the link at an unknown stream, so the stream opens only after a good answer.
- The words are those of `packages/dashboard/ui/src/lib/images/strings.ts`, and the rows of the gallery come from
  `ImageGallery` in PortatoKit. The phone cannot delete the model files.

## Notifications

[notifications.md](notifications.md) has the design: when a push comes, what the service and Apple see, the sealed words.
This is the phone's side of it.

```
Settings, or the line         PushRegistration ──► portato.si/push/register      token ► address
above the message box  ──►      (PortatoKit)   ──► PUT /remote/push              address + key + switches, to each computer
                                      ▲
                                      └── the `push` field of every ping: compare, correct

a push ──► PortatoNotify ──► iOS ──► Notifications (App/Notifications.swift): on screen? tap, clean up
            opens the words
```

- Settings has three rows: Needs you, Finished, and Messages of Personal with their words, without them, or off. A
  registration has `tells`, also `off`, for each computer whose ping has it: without the field such a computer takes the
  app for one from before Personal. An older computer refuses the field.
- A message of Personal has the buttons Done and Later (in an hour), from the category `tell`. iOS starts the app for
  them without a window, and `TellOutbox.press` opens a connection of its own for at most 20 s. An answer that does not go
  waits for the next link. Several messages of a night have the category `tells` and no buttons.
- Everything is off until the person turns a switch on. The first switch asks iOS. The line above the message box offers
  it once, after the first message from this phone; in Personal it says that the notification shows the words of a message.
  A reminder says when this phone does not notify, with the button that changes it: on its page, in the editor, and in
  the thread under the newest one that was set there. The demo never registers.
- A reminder on time has only a title. Its notification says "A reminder is due" under it.
- `PushRegistration` has the rules: a new address for each computer, after 7 days, with another token, after a new
  pairing, and when the computer lost it. The computer gets the new address first, and then the old one ends. After the
  service gave no answer, it rests until the app starts or comes back, or until a switch changes.
- Addresses that the service did not end yet wait in the defaults, also those of a forgotten computer. An app whose data
  came from a backup of another device starts with both switches off, and it leaves that device's addresses alone.
- `PortatoNotify` keeps the generic words when anything fails. iOS gives it 24 MB of memory, so it links only
  `PortatoPush`.
- While the app is on the screen, the open conversation shows nothing, a request of another one shows a banner with
  sound, and an end goes only to the list. The computer sends every message of Personal, also while the phone shows its
  thread, and `PushNotice.showing` decides: nothing when the end of the thread of that computer is on the screen,
  nothing covers it and somebody is there (`Presence`), else a banner with sound. A reminder, a problem or a question
  has its sound also there.
- A tap opens the computer and the page, also over Settings or the pairing sheet. A finished download opens the Engine
  page. A computer that was forgotten meanwhile opens nothing.
- The app removes a notification when its conversation is open, when the computer says that it no longer waits, when its
  computer is not paired any more, and when a `clear` comes. One message of Personal goes when its card
  was read. iOS does not start the app for a `clear` when the person
  closed it in the app switcher or turned off Background App Refresh. Then the next start cleans up.

| Entitlement                                            | App                                                       | `PortatoNotify`              |
| ------------------------------------------------------ | --------------------------------------------------------- | ---------------------------- |
| `keychain-access-groups`                               | `<team>.ai.mlxnode.ios`, then the two shared groups       | `<team>.ai.mlxnode.ios.push` |
| `aps-environment`                                      | `development`; a build for the App Store has `production` | none                         |
| `com.apple.developer.usernotifications.time-sensitive` | yes                                                       | none                         |

The app's own group must stay the first one: a new Keychain item goes there, and the pairing secrets must not reach the
extension. Only the push keys are in the group with the extension, readable after the first unlock. The other shared
group, `<team>.ai.mlxnode.apps`, is the one with Legato. `KeychainGroup` finds the team's prefix at run time, because an
unsigned archive has no build setting for it.

## The demo

"Try the demo" on the pairing page opens a computer that is not there. It is for Apple's reviewers, who have no paired
computer, and for a new user who wants to look around. It is in the release build.

```
PairView ── Try the demo ──► Portato.openDemo ──► HostSession(isDemo) ──► DemoChannel
    ▲                                                     │                scripted events
    └────────── Leave (the line on each page, ────────────┘                and answers
                the computer menu, Settings)
```

- `DemoChannel` takes the place of `ControlChannel`, so the views, the reducer and the event stream are the real ones.
- The button is only there while no computer is paired, and the demo is never in `HostVault`. It opens no connection, and
  it writes nothing to the Keychain or the defaults: its navigator and its model colors stay in memory. The end of the
  app ends the demo.
- Each page shows the line "This is a demo. Nothing here is real." with Leave. A view that needs to know reads
  `@Environment(\.isDemo)`.
- The answers say that no model read the message. Do not write an answer that looks like a real one to the person's own
  words.
- An action that the demo does not have ends in `DemoChannel.refuse`, and the view shows "The demo cannot do this." So a
  new host route fails there with words until the demo has it.

| File in `PortatoKit/Demo` | What it has                                                                  |
| ------------------------- | ---------------------------------------------------------------------------- |
| `DemoThreads.swift`       | The conversations that are there at the start                                |
| `DemoScript.swift`        | The answers to the person's own messages                                     |
| `DemoThread.swift`        | One conversation, and the steps that its answer still has to do              |
| `DemoEngine.swift`        | The readings of the Engine page: the same minute again and again             |
| `DemoPersonal.swift`      | The messages, jobs and notes of Personal, and what its routes do to them     |
| `DemoImages.swift`        | The pictures, runs and downloads of the Images page                          |
| `DemoPainter.swift`       | Draws the demo's pictures: paper hills, and no model                         |
| `DemoChannel.swift`       | The host's routes and streams on this data                                   |
| `Debug/`                  | Debug builds only: the fixed screens of `-demo`, which look like a real host |

## Design

The app has the desktop app's design system. The values are copies, so change both sides together.

| On the phone                                         | Comes from (`packages/dashboard/ui/src`)                |
| ---------------------------------------------------- | ------------------------------------------------------- |
| `Design/Theme.swift`: colors, tones, series, corners | `components/arc/foundation.css`, `styles/tokens.css`    |
| `Design/Type.swift`: Inter, Geist, Geist Mono        | the same files; the fonts are the same npm packages     |
| `Design/ModelMark.swift`, `Assets.xcassets/Models`   | `components/arc-x/model-badge/model-logos.tsx`          |
| `Theme.code`, `CodeLanguage` in PortatoKit           | `lib/code-theme.ts`, `lib/code-lang.ts`                 |
| `EngineHistory` in PortatoKit                        | `stackPoints` and `engineState` in `lib/engine-view.ts` |
| `Engine/EngineCharts.swift`                          | the charts of the Engine page                           |

- Views take a color from `Theme` or `Tone` and a font from `.ui`, `.display` or `.code`, never a raw one. Each font
  follows Dynamic Type.
- A hue means a state, a phase or a series. A progress bar, a link and a button have none.
- Decode, prefill, other and waiting have the same color on every chart and badge.
- A speed of nil means that nothing ran. The chart leaves a gap there and never draws a zero.
- The model sheet has the steps of the desktop's picker: a model, then its build (`ModelSheet`, `HostState.families`). The
  host marks one build of a recommended model (`recommendedBuild`, from the memory of the computer that runs the engine)
  and gives the default model; the phone computes neither.
- The model sheet speaks to people who do not know LLMs: "Ready" for a loaded model, "versions" for quantizations, and
  the context window in words (`Formats.words`, the desktop's `wordsText`).
- The color of a model comes from the order in which this phone first saw the models. The desktop keeps its own order,
  so the same model can have another color there.
- Muted text is darker than on the desktop in light mode, to keep 4.5:1 on a gray surface.
- The system parts stay: SF Symbols, sheets, menus and Liquid Glass.
- A code block that names a language has the desktop's colors. The desktop reads TextMate grammars with Shiki; the phone
  has `CodeHighlighter`, a scanner that reads one line at a time and keeps what is still open. So an answer that grows
  colors only its new lines. A rare construct can have another color than on the desktop.

The font files in `apps/ios/Portato/Fonts` come from the npm packages. Make them again after an update of a package:

```bash
uv run --with fonttools --with brotli python apps/ios/scripts/make-fonts.py \
  node_modules/@fontsource-variable apps/ios/Portato/Fonts
```

## Build and try it

Open `apps/ios/Portato.xcodeproj` in Xcode 27, or use the command line:

```bash
xcodebuild -project apps/ios/Portato.xcodeproj -scheme Portato \
  -destination 'generic/platform=iOS Simulator' -derivedDataPath apps/ios/build build
```

The folders `apps/ios/Portato` and `apps/ios/PortatoNotify` are synchronized with the project, so a new file needs no
project change. Set your own signing team in Xcode for both targets for a real device; the repository has none. The team
needs the paid program: a free one has no push notifications.

```bash
swift test --package-path apps/ios/PortatoKit
```

Run the package tests in the simulator too after a change in `Remote/`. Network.framework differs there: the simulator
does not keep `requiredLocalEndpoint`, and a listener with `acceptLocalOnly` refuses every connection.

```bash
(cd apps/ios/PortatoKit && xcodebuild test -scheme PortatoKit-Package \
  -destination 'platform=iOS Simulator,name=iPhone 18 Pro' -derivedDataPath ../build)
```

### TestFlight

`.github/workflows/ios-testflight.yml` sends the app to TestFlight. Each merge to `main` that changes `apps/ios` makes a
build. A manual run on `main` makes one too.

```
pull request   test → archive
main           test → archive (no signature) → put the entitlements in → export → check → upload → App Store Connect
                                                (ad hoc signature)         │       │                → internal testers
                                                                           │       └ stops here when one is lost
                                                                           └ the API key of `desktop-release`,
                                                                             Apple's cloud certificate
```

An archive without a signature has no entitlements, and the export takes them only from the archive. So the job signs the
extension and then the app ad hoc with their entitlement files and the team's id. The export replaces these signatures.
Before the upload, the job reads the entitlements of the `.ipa`. A new entitlement needs a line in that check.

What it needs at Apple:

| Where                       | Value                                                                                                                       |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| App ID of the app           | `ai.mlxnode.ios`, with Push Notifications and Time Sensitive Notifications. Nobody can change the id after the first upload |
| App ID of the extension     | `ai.mlxnode.ios.notify`, with no capability                                                                                 |
| App Store Connect           | "Portato: Your Own AI" (Apple ID 6848149991). Another developer has the name "Portato"                                      |
| TestFlight group            | "Internal", with automatic distribution. Its testers must be users of App Store Connect                                     |
| API key (`APPLE_API_KEY_*`) | The access Admin. Apple refuses cloud signing to a key with a lower one, such as App Manager                                |

Nobody can give an existing key more access: make a new key, and change `APPLE_API_KEY_P8` and `APPLE_API_KEY_ID` in the
`desktop-release` environment. The Mac app's notarization uses the same key.

Apple processes a build for some minutes after the upload. Then TestFlight offers it to the group.

- The version is `MARKETING_VERSION` in the project, apart from the desktop app's version. The build number is
  `<run number>.<attempt>` of the workflow, so a build leads back to its commit.
- `ITSAppUsesNonExemptEncryption` is false in `Info.plist`, because the app only uses the encryption of iOS (CryptoKit,
  Network.framework, Keychain). Change it before the app gets a cipher of its own or a crypto library.
- `PrivacyInfo.xcprivacy` gives the reason for `UserDefaults`. App Store Connect refuses a build that uses another
  [API of Apple's list](https://developer.apple.com/documentation/bundleresources/describing-use-of-required-reason-api)
  with no reason there.

#### Outside testers

People without access to App Store Connect need an external group, and Apple's review of the build (Beta App Review; App
Store Connect calls it TestFlight App Review). The reviewer has no paired computer and sees only the pairing page, so
**the review notes must point to "Try the demo"**. Someone with the role Admin or App Manager does this in App Store
Connect, in the TestFlight tab of the app:

1. Click "+" next to External Testing, and give the group a name.
2. Open Test Information. Enter the description, the feedback email, the contact for the review, and the review notes.
   Sign-in is not required.
3. Open the group, click Add Builds, and pick a build that has the demo. Write what to test.
4. Click Submit Review. The first build of a version gets a full review. A later one of the same version often does not.
5. After the approval, invite people in the group: Create Public Link, or "+" next to Testers for emails.

The website, its guide and the README give the public link to everyone. A new link must replace the old one in
`website/src/data/links.ts` (`TESTFLIGHT`), `website/pages/docs/portato.md` and `README.md`.

Review notes to copy:

> Portato is a client for the Portato desktop app, and it needs a paired computer. To review it without one, tap "Try the
> demo" at the end of the first page. The demo has the personal agent with its messages, reminders and notes (Personal),
> conversations, an approval request (Work > Fix the watering reminder), the Images page with pictures that the app draws
> itself, and the Engine page. It uses no account and no network. "Leave" at the top goes back to the pairing page. Notifications come only from a paired computer, so the demo sends none.

The workflow sends builds to the internal group only. Add each build for outside testers to the external group by hand.

### A host to try it with

`dev:remote-host` puts the real gateway in front of the dashboard's fixture data and its scripted agent. It uses a
temporary home folder, so it never reads or changes the real Portato data.

```bash
yarn workspace @mlx-node/desktop dev:remote-host --auto-approve
```

It listens on port 18443, shows itself over Bonjour as "Dev host", and prints the PIN and the verification code. The
iOS Simulator reaches it at `127.0.0.1`. Useful flags: `--scope inference` (a phone still gets Full control), `--pin` (prints a whole pairing code),
`--relay` and `--relay-only`. While it runs, it takes commands such as `off`, `control`, `devices`, `forget`, `forget apps` (only Legato on each phone) and `drop` to try a lost link.

Some words in a prompt start a scripted scene: `run`, `edit`, `plan`, `question`, `mcp`, `slow`, `long`, `diff`,
`background`, `agentview`, `twoagents`, `picture`, `leftpad`, `genui`, `genui-broken`, `/goal <text>`.
`packages/dashboard/scripts/dev-dashboard.ts` lists them all. `genui` and `genui-broken` also work in the demo, where
they play an answer with views that the engine recorded.
The host has no Gmail, so only `-demoScreen chat-mail` shows the email draft.

The live tests pair with such a host by themselves:

```bash
PORTATO_LIVE=1 swift test --package-path apps/ios/PortatoKit --filter LiveHostTests
```

`everyAction` there uses each action of the table above, except the email, and reads the host's answer. `pictures` goes
through the Images page. `aKeyForLegato` gets a key for Legato, directly and over the relay, sees that it may not control,
and that it ends alone and with the phone. `uploadAndSend` breaks the link in the middle of an upload, directly and over the relay, and
compares the file on the host.

#### Pushes in the Simulator

`--push` runs a fake push service on port + 2, and `--push-simulator` also hands each push to a Simulator:

```bash
xcrun simctl list devices booted      # the id of the Simulator
yarn workspace @mlx-node/desktop dev:remote-host --auto-approve --push-simulator <id>
xcrun simctl spawn <id> defaults write ai.mlxnode.ios pushService http://127.0.0.1:18445
```

Only Debug builds read `pushService`. The launch argument `-pushService <url>` does the same for one start, but a tap on a
notification starts the app without arguments. Pair with the host, turn the switches on, send `run` in a new Work
conversation, and leave the app at once: a request that is on the screen sends no push. The command `push` prints the
switches of each phone.

`simctl push` does not go through Apple, and that changes three things:

- It never starts `PortatoNotify`, so the notification keeps the generic words. The app opens the words itself after a
  tap. To see the words of the computer, push a payload as the extension leaves it: `title` and `body` in `aps.alert`,
  `category` (`request`, `end`, `tell` or `tells`) and `thread-id` (the host id) in `aps`, and `host`, `subject`, `id`,
  `kind` and `mode`
  beside `aps`.
- It has no collapse id, so a later push of a conversation does not replace the older one.
- It does not give a `clear` to the app. The app removes the old notification when it opens.

The extension and the `clear` need a real push: an iPhone with a build from Xcode or TestFlight, and the deployed
service. Builds from Xcode use Apple's sandbox, and the service needs its sandbox key for them.

#### Fixed pictures and screens

The pictures of this host are fake, and `MLX_DEV_IMAGES` picks what the Images page starts with: `gallery` (the default),
`empty`, `setup`, `edit-missing`, `engine-off`, `busy`, `fail`, `unsupported` or `off`.

Debug builds also have fixed screens without any host: start the app with `-demo`, and with `-demoScreen <name>` for one
screen, such as `work-queue`, `chat-code`, `images-setup` or `pair-codes` (`Portato/Debug/Demo.swift`). `work-upload` has one
finished upload and one that runs, and `chat-upload` has a video that only Work can open. `chat-ui` shows answers with
views, settled; `chat-ui-live` plays one while it streams; `chat-ui-broken` has views that did not draw. `sidebar-offline` opens the
sidebar with kept pages while the computer does not answer. They look like
a real paired computer. They are not the demo that people open with "Try the demo".

The question of Legato has `legato` and `legato-several` (more than one computer), each also with `-working` and `-away`
(no answer), then `legato-off`, `legato-unpaired`, `legato-old`, `legato-keychain` and `legato-refused` for the problems,
and `legato-done` for a Legato that cannot be opened.

Personal has these screens:

| `-demoScreen`                                                             | What it shows                                                |
| ------------------------------------------------------------------------- | ------------------------------------------------------------ |
| `personal`                                                                | The thread with cards, a proposal and a monitor that runs    |
| `personal-first`, `personal-off`, `personal-old`                          | The first run, Personal that is off, a computer without it   |
| `personal-empty`                                                          | The first message, and things to say                         |
| `personal-draft`, `personal-unset`, `personal-paused`                     | A change that waits, "Nothing was set", the pause            |
| `personal-today`, `personal-messages`, `personal-jobs`, `personal-memory` | The sheet and its lists                                      |
| `personal-job`, `personal-editor`                                         | One monitor with its last runs, the editor of a new reminder |

The views come from the engine's recordings in `crates/mlx-genui/fixtures`. After they change, run
`oxnode packages/dashboard/scripts/dev/ui-fixtures.ts`: it writes the event lists of
`PortatoKit/Sources/PortatoKit/Demo/Fixtures/ui-*.json`, and `packages/dashboard/__test__/genui-fixtures.test.ts`
fails while the two differ.
