# Legato for Mac

`apps/legato/LegatoMac` is the menu bar app of [Legato](legato.md): select text in any app, and translate, explain or
rewrite it. The model is the person's own choice: Portato on the same Mac, a paired computer, or an API key for Claude,
OpenAI or Gemini. It has no account and no server of its own.

```
LegatoMac (app)     apps/legato/LegatoMac         pill, panel, screen overlay, settings, first run
      │
      ├─ Shared      views and runs of the iPhone app that fit a Mac (ActionRun, CheckRun, DiffText, ProblemWords …)
      ├─ Design      apps/ios/Portato/Design, with Mac sizes
      │
LegatoKit (package) apps/legato/LegatoKit
   ├─ LegatoKit      engine, prompts, providers, settings, keys, natural voice
   └─ LegatoDesk     macOS only, no views: selection, replace, shortcuts, screen text, system voice, permissions
```

Native Swift, macOS 26 or newer, Developer ID, not in the App Store: a sandboxed app cannot read the selection of
another app. Bundle id `ai.mlxnode.legato.mac`, `LSUIElement`.

## The ways in

| Way                                | Permission                           | Result goes back           |
| ---------------------------------- | ------------------------------------ | -------------------------- |
| Pill beside a new selection        | Control of that app                  | Replace, Copy              |
| Shortcut on the selection (`⌃⌥L`)  | Control of that app, else none: `⌘C` | Replace, Copy              |
| `⌘C` twice (off until switched on) | none                                 | Copy; Replace with control |
| Services menu, "Open in Legato"    | none                                 | Copy; Replace with control |
| Menu bar window: type, paste, drop | none                                 | Copy                       |
| Text from the screen (`⌃⌥O`)       | Screen Recording                     | Copy                       |
| A picture dropped or pasted        | none                                 | Copy                       |

**Three levels, and the first one is a whole app.** From macOS 27.3 a person allows single apps ("Choose Apps") or all
of them ("Override System Protections", after warnings). Legato never says that it needs the second one.

| Level         | What works                                                             |
| ------------- | ---------------------------------------------------------------------- |
| No permission | Services, menu bar window, `⌘C` twice, pictures, shortcut after a `⌘C` |
| Some apps     | Also pill, shortcut and Replace in these apps                          |
| All apps      | Pill, shortcut and Replace everywhere                                  |

- Ask per app with `kAXTrustedCheckOptionTargetBundleIdentifier` on 27.3, with `AXIsProcessTrusted()` before. Never keep
  the answer. Poll once a second, and only while a page that shows it is open.
- On 27.3 the first call to an app that is on "Ask First" brings a system alert. So nothing automatic talks to an app that
  is not allowed yet. Only the shortcut and Replace, which the person starts, may do that.
- A permission says "Not allowed", "Waits for you" after a click on its button (for two minutes), or "Allowed". The page
  and the first steps share it (`PermissionState`).

## The selection

```
excluded app? ─► password field or secure input? ─► allowed? ─► Accessibility ─► (when the person asks:) Copy, and put
   stop                    stop                       say so       text, frame,        the clipboard back
                                                                   editable?
```

| Field                     | Where the selection is               | The text                     |
| ------------------------- | ------------------------------------ | ---------------------------- |
| Native                    | `AXSelectedText`, `AXBoundsForRange` | The same                     |
| Web page: Safari, Chrome  | The text marker attributes           | A Copy, when the person asks |
| Web page in Electron      | The same, after a switch (see below) | A Copy, when the person asks |
| Another one, says nothing | Not known                            | A Copy, when the person asks |

- Noticed on mouse up after a drag, a double click or a Shift click, and after a selection with the keyboard. Wait 80 ms
  (keyboard: 350 ms), read, and show no pill for the same selection again until the app says that its selection changed.
  A double click is always a new one. The pill leaves when the person types, scrolls, clicks elsewhere or changes the
  app.
- "When the person asks" is the shortcut, or a tap on the pill (`complete`). A web page says its text without the line
  breaks, and an editor in it can shorten it, so without that Copy the text is only for reading.
- Electron makes its pages readable after `AXManualAccessibility`. It gets that once for each run of the app: while Legato
  waits for selections, or after the first text that the person takes there. A second one tells VS Code that a screen
  reader is there, so Legato keeps the list also when it starts again. `AXEnhancedUserInterface` never: window managers
  break with it.
- An app that only starts does not answer yet, and Electron then refuses the switch. So Legato asks again each 0.3 s, for
  20 s, while the app stays in front. Before the first answer it sends no switch.
- The place of a web text comes from `AXBoundsForTextMarkerRange` when `AXBoundsForRange` gives an empty frame, as Claude
  does for a text over more than one line.
- Accessibility calls block, so they run off the main thread, with a short timeout.
- An app that does not answer, or that Legato may not control: the shortcut takes what the person copied there with `⌘C`
  in the last two minutes.
- A text of the Services menu or of `⌘C` twice gets its place when the same text is selected there now. White space and
  the bullets of a list do not count in this comparison.
- A Copy saves every item of the clipboard, waits 0.4 s for the change, and puts the clipboard back only when nobody else
  wrote to it. A Copy that comes later is undone only when it is the text that Accessibility told. For a web text Legato
  looks at the selection once more right before `⌘C`: another one was not asked for, so nothing is copied.
- `⌘C` and `⌘V` go only to the app of the text (`postToPid`), never to the whole system: a screen recorder that shows the
  keys, such as CleanShot, would show a key that nobody pressed.
- A clipboard that could not come back is left alone, so there is no Copy and no paste: a secret, a promise of a file, more
  than 20 MB, or an app that does not give what it copied within a second.
- With no selection, VS Code and its relatives copy the line of the caret, and mark that Copy. Legato takes no text from
  it, and the panel opens empty. Limit: other editors, such as Sublime Text, copy that line too and do not say so. The
  panel then has it. The same is true for VS Code with more than one caret.
- Accepted: a change of the clipboard in these 0.4 s counts as the Copy, because the clipboard does not say who wrote to
  it. It also does not say that an item was only for this Mac, so a saved item comes back as a usual one.
- Longer than 20,000 characters: Legato takes nothing and says so.

| No Replace for                                       | Because                                           |
| ---------------------------------------------------- | ------------------------------------------------- |
| A web text that a pinned panel took by itself        | Nobody asked for a Copy. The shortcut on it helps |
| A web text, when Legato cannot save the clipboard    | Legato could not put that back. The panel says so |
| The first text of an Electron app, with the pill off | Its pages are readable from the next one on       |
| A field that does not say where its selection is     | Nobody could check the place before the write     |
| Explain, Define and other notes                      | The answer is about the text                      |

**Replace** writes only when the same words are still selected in the same place of the same field. It looks before the
write, and again right before `⌘V`.

1. `AXSelectedText`, when a native field lets it be set. Then read back.
2. Else paste: the panel gives up the keys, Legato puts the answer on the clipboard (marked transient), posts `⌘V` to the
   app, and puts the clipboard back after 1 s, or after up to 5 s while the old text stands there or the app is busy.
   Accepted: a paste of the person into another app in this time gets the answer too. An earlier end would give a busy app
   the old clipboard.
3. Not sure that it worked: "Pasted", without a claim, and Copy stays. Never a second try: it can write twice.
4. The selection is another one now, or the text cannot be changed: nothing is written, and the panel says so with Copy.

## The pill

```
 Bring a warm coat, because the wind is strong
 ┌───────────────────────────────────────────┐
 │  Translate    Explain    Improve    ···   │   ··· all other actions, "Not in Safari", settings
 └───────────────────────────────────────────┘
```

- Three places that the person fills with any action. Translate, Explain, Improve are there first.
- For one word or a short name, Explain becomes Define: one place, the right question.
- It stands 8 pt under the end of the selection, or over it when there is no room, and never covers the selected line.
- Delay 0, 0.5 or 1 s. Color or one tone. Names or icons only.
- It is a panel that never takes the keys. It comes with a fade and a 4 pt rise. A tap opens the panel out of it.
- The whole text of a page can need a moment after the tap. When the person selects another text meanwhile, that text
  has the pill, and the late one opens nothing (`LatestWay`).

## The panel

One view for all ways in, on one solid ground with lines between its parts. From the menu bar the text field is open and
empty; from a selection it is folded to one line.

```
┌───────────────────────────────────────────────┐
│ Translate ⌄             last texts   pin   ×  │  the actions, ⌘1 to ⌘9
│ Bring a warm coat, because the win…   speak   │  a click opens the text to change it
├───────────────────────────────────────────────┤
│ Detected English ⌄   ⇄   Japanese ⌄           │  only for Translate
│ 上のデッキは風が強いので、暖かいコートを      │  streams, the text can be selected
│ 持ってきてください。                          │
│ speak · copy · try again    Portato, this Mac │
├───────────────────────────────────────────────┤
│ 上部デッキは風が強いため…    Claude Sonnet 5.6 │  compare: up to three more models
├───────────────────────────────────────────────┤
│ Compare                        Copy  Replace  │
└───────────────────────────────────────────────┘
```

| Keys                       | What                                                      |
| -------------------------- | --------------------------------------------------------- |
| `⌘C`                       | The answer, or the marked part of it                      |
| `⌘R`                       | Replace                                                   |
| `⌘T`                       | Try again                                                 |
| `⌘.`                       | Stop                                                      |
| `⌘+` `⌘-` `⌘0`             | Text size: 12 to 27 pt, 15 at first                       |
| `⌘1` … `⌘9`                | Another action: those of the pill, Check, then the others |
| `↩` in the text            | Start. `⇧↩` makes a new line                              |
| `esc`, also `⌘W` `⌘Q` `⌘H` | Close                                                     |

- 440 pt wide, as high as its text, up to two thirds of the screen; then the text scrolls.
- It opens beside the selection and stays on the screen. A click outside closes it. Pinned, it stays, and the next selection
  opens in it.
- An answer never moves the buttons under the pointer: the panel grows downward, and near the bottom of the screen upward.
- Each answer names its model. That is also where the text went.
- "Try again" and another action keep the old answer, paler, until the first new word. It cannot be copied or put in the
  place of the text then.
- A changed text is a new text. Copy, Replace and Compare wait until it has an answer.
- An answer that was stopped can be copied, and not put in the place of the text.
- **Compare** asks the picked models at once, each in its own row with Copy and Replace. The button is for the text that
  is there now, and a new one begins with "Compare each answer" of the settings. A model with a problem says it in its
  row, and the good answers of the others stay when the first one is asked again. One computer has one model in it, so a
  second model of the same computer cannot be picked.
- **Check** is an action too: the corrections of `check`, as a text with its changes, with the reasons under it.
- **Last texts** has 20 texts with their answers, in memory only. A text that got no answer is there too when the person
  wrote it here, read it from the screen, or goes to the settings because of the model. A click on it asks again.
- A text that was read from the screen or changed here, and not started, is there as "Not sent yet". A click puts it in
  the field with its action, and it waits for `↩`.

The keys work while the panel has them, and only then a help tag names them. A pinned panel that took a new selection
leaves them with the app. The menu bar shows the app under the panel, so `⌘Q` there does not end Legato, and `⌘H` does
not hide it.

## Menus

The menus of the panel and of the pill are Legato's own (`DeskMenu`), each in a window of its own over the panel. Only
the menu of the mark in the menu bar is one of the system.

```
DeskMenu (trigger) ──► MenuCenter (one open menu, its window, keys and clicks) ──► MenuList (rows)
                                                                                  MenuGround (VoiceOver)
Menu/Model   what a menu decides without a view: its place, the next row, type to find, search
```

| Keys in an open menu  | What                                                    |
| --------------------- | ------------------------------------------------------- |
| `↑` `↓`, `↖` `↘`      | The next row, the first and the last one                |
| `↩` or space          | Picks the row                                           |
| Letters               | The next row that begins with them, or the search field |
| `esc`, `⌘W` `⌘Q` `⌘H` | Closes only the menu                                    |

- It hangs under its trigger, or over it when there is no room, and scrolls when it is higher than the screen. In the
  settings it is at least as wide as its field, and ends where the field ends.
- `look` is the trigger: `.field` with the value and an arrow (`SelectField`), `.main` for the one filled button, `.quiet`,
  or `.part` of the pill. `.deskContextMenu` opens the same menu with a right click or `⌃` click, at the pointer.
- It opens when the mouse goes down. Drag to a row and let go: that picks it. A click leaves the menu open.
- `MenuPad` stands over the trigger, but only a press of the mouse finds it. Hover, the wheel and drops go to what is
  below, and the keys and VoiceOver use the button of SwiftUI.
- From nine rows on, a menu with `search` has a field, such as the languages.
- `looking` is for rows that come later, such as the installed apps. The menu says that it still looks, has its whole size
  and its field from the start, and puts the new rows under the ones that are there.
- The questions before something is lost (Delete, Forget, Remove a key, Save) are alerts of the system.
- A click outside closes the menu and nothing else: the panel stays.
- A menu window is a child of the window of its trigger, and the key and click monitors of the panel ask `MenuCenter`
  first. A new monitor must do that too.

**An open menu has all keys** (`MenuKeyboard`), as a menu of the system. A key that goes past it writes in the app under
it, and Return would put a new line in the place of the selection.

| The window of the trigger               | The keys while the menu is open                 | After it                 |
| --------------------------------------- | ----------------------------------------------- | ------------------------ |
| Has the keys, and the menu has no field | Stay there, and the menu hears them first       | Stay there               |
| Has the keys, and the menu has a field  | In the window of the menu                       | Back in that window      |
| Has none, such as the pill              | In the window of the menu, also without a field | Back in the app under it |

- The app under the pill stays in front and keeps its selection. It has the keys again a few milliseconds after the menu,
  so WaysIn waits 60 ms before it asks that app for the whole text.
- When another window gets the keys, such as the overlay for "Read text from the screen", the menu closes and gives
  nothing back. Keys of other windows are never for the menu.

## Look and motion

| Part               | Where                                                                                        |
| ------------------ | -------------------------------------------------------------------------------------------- |
| Colors and corners | `Theme` in `apps/ios/Portato/Design`, with values for the Mac: `raised…`, `hover`, `focus`   |
| Windows            | `DeskPanel` with a `DeskGround`: how they come, grow and leave                               |
| Highlight          | `GlideArea`: buttons near each other share one, and it goes with the pointer                 |
| Focus              | `focusRing`: Legato draws it, and only after Tab or an arrow key. The system ring is off     |
| Buttons            | `.plainButton()`, never `.buttonStyle(.plain)` alone: that one has the ring of the system    |
| Icons              | `LegatoIcon` in `Shared`, by the name of an SF Symbol, because the saved actions have those  |
| Choices            | `SelectField` for many, `Segments` for a few short ones, `ChoiceRow` with a dot for the rest |
| Settings           | A `RowGroup` card for each group. A page fades in and rises, the picked ground slides        |

- The icons are paths in `IconTable`: some drawn for Legato, the others from [Lucide](https://lucide.dev). A name without
  a drawing shows its SF Symbol. In the head, the icon of a new action draws itself. The license of Lucide
  (`Shared/Lucide-ISC.txt`) is in General › Licenses, and on the iPhone in Settings › Licenses.
- A page goes before the next one comes (`.page`), so no text stands over another.
- From the pill, the window grows from the frame of the pill to that of the panel in 0.42 s, and the picked action goes
  to the head. The content has its last size from the start, so nothing is laid out again on the way.
- The request starts before the first frame, and the window takes keys and clicks at once.
- New words fade in for 0.14 s. That is a color of the layout manager, so a long text is not laid out again.
- `DeskPanel.fit` and a window that still comes share one `target`. Any other change of the frame must go through
  `stand(at:)`, else the two fight.
- With "Reduce motion" the windows and the pages only fade.
- Nothing runs while the panel waits for the person.

## Languages

Translate goes to the first language. A text that is in it already goes to the second one. The person can turn that off,
and pick both. In the panel each side can be picked for this text; the swap puts the answer in the place of the text. The
lists begin with the languages used last.

## Text from the screen

```
shortcut ─► picture of each display ─► overlay with that picture ─► drag a frame ─► ImageAnalyzer ─► panel beside the frame
```

- The picture is taken first, so an open menu stays in it, and the overlay never is.
- VisionKit `ImageAnalyzer` reads it on the Mac. The accurate mode of Vision takes 25 s at its first call.
- Limit: when macOS cannot start its own model for text, the analyzer gives an empty text and no error, and Legato says
  that there is no text. Seen on a virtual Mac with macOS 27.0.
- The picture never goes to a model or to a file. The prompt says that the line breaks can be wrong.
- "Copy the text at once" is a switch. When the person copied something else while the picture was read, that stays, and
  the panel opens with the text. No model gets it before the person starts.
- Without the permission the overlay does not come, and the panel says what to do.

## Voice

| Voice   | Where                                                | Speed                                 |
| ------- | ---------------------------------------------------- | ------------------------------------- |
| Mac     | `AVSpeechSynthesizer`                                | slow, normal, fast, faster            |
| Natural | Gemini `gemini-3.8-flash-lite-tts`, the person's key | the same, with `AVAudioUnitTimePitch` |

- `zh-Hant` alone gives the voice of the mainland: ask for `zh-TW` or `zh-HK`.
- OpenAI ends its speech API on 2027-01-06, and names a conversation model that can say other words in its place. Claude has
  no voice. So neither is offered.
- The natural voice asks for the consent of Gemini like a text does, before each part of a long text. When that, the key
  or the network is missing, the panel says so and offers the Mac voice.

## Portato on this Mac

Portato writes the address and the token of its engine to `~/.mlx-node/desktop/inference.json` for programs of the same
person. Legato takes it when the person picks "Portato on this Mac": no pairing, no code.

- `provider` stays `portato`, and `hostId` is `this-mac`. A real id has 32 hex digits.
- The reader wants a real file of this user that nobody else can read, `http://127.0.0.1:<port>`, and a process that lives.
  It reads the file again for each request. A refused connection or a 401 gets one more read and one more try, before the
  first byte. The token is never stored and never in a log.
- Portato can use the engine of another computer. The file then has `remote.name`, and Legato says "Portato, by way of
  Studio Mac" in the place of "on this Mac". Portato up to 0.0.38 does not write it: then a model with a path under
  `/remote/` shows it, and Legato says "another computer".
- With no model loaded, `startModel` in the file names the one that the person starts chats with.
- Portato closed: "Open Portato" starts it without taking the front, and Legato waits for the file. Then the answer to a
  text that was started comes by itself. A text that is only typed, or was changed since then, waits for `↩`.
- An engine that starts is asked again every 3 s, only for the same text, and only while the same computer is picked. Stop
  ends that too. The answer after "Open Portato" follows the same rule.
- A text stays with the computer that the person saw at its start. When Portato changes to another one, the request ends
  with a message. Accepted: two computers with the same name count as one.
- A paired computer works as on the iPhone, with "Engine only" access. The Mac says that it is a computer.

## Reading prompts

The rewrite prompt knows a text that the person is about to send. A person who explains or defines a text only reads it, so
`explain` and `define` have a frame of their own: the text is something that they read, the answer is for them, in their
language, short. Both are notes (`result: .note`), so an older version of the settings still opens.

| Action  | Answer                                                                                          |
| ------- | ----------------------------------------------------------------------------------------------- |
| Explain | What it means, at most 90 words: the point first, then the words, names or hints that need help |
| Define  | The word as it is meant here, how to say it, the kind of word, the meaning, two examples        |

A note of a person's own action, or of a copy, has a neutral frame: nobody knows if the person reads the text or wrote
it. Only "How it sounds" takes the text for one that they are about to send.

On the iPhone, Explain and Define are in Translate and in the share sheet, and not in the keyboard and on the write page,
where the person writes.

## What is stored

| What                      | Where                                                                       |
| ------------------------- | --------------------------------------------------------------------------- |
| API keys, computer tokens | The login keychain. It needs no provisioning profile for a Developer ID app |
| Settings, actions, words  | `~/Library/Application Support/Legato/settings.json`                        |
| Electron apps with switch | The defaults of the app: process number and start time, no text             |
| Updates on or off         | The defaults of the app, by Sparkle, with the time of the last look         |
| Texts, answers, pictures  | Nowhere. The last texts are in memory                                       |

## Build and test

The Mac app needs Xcode 27.3 or newer: the question about a single app came with the SDK of macOS 27.3.

```bash
xcodebuild -project apps/legato/Legato.xcodeproj -scheme LegatoMac -derivedDataPath <folder> build
swift test --package-path apps/legato/LegatoKit            # engine, prompts, and LegatoDesk with a system of its own
swift test --package-path apps/legato/LegatoMacTests       # what the panel and the settings decide without a view
swift test --package-path apps/legato/LegatoKeyboardTests  # what the keyboard of the iPhone decides without a view
Legato.app/Contents/MacOS/Legato -shots <folder>           # every view as a picture, light and dark, without a window
Legato.app/Contents/MacOS/Legato -frames <folder>          # each motion as pictures at several times
```

`-only <word>` after one of them takes only those with this word in their name. The texts, the apps and the computers in
the pictures are invented. Both also print a line for each picture with a control that the system would give its own focus
ring; a good run prints none. A debug build has more arguments
(`LegatoMac/Debug/DebugArguments.swift`): `-demo` runs on invented texts, and `-selfTest` sends one text through the panel
to a test engine. No test can prove what needs a permission: a selection, Replace and the screen in real apps.

When the pill does not come in an app, `-lookAt` prints what Legato can read there, as roles and lengths and never a text.
`-switch` asks an Electron app for its pages first.

```bash
open -n -W --stdout <file> Legato.app --args -lookAt <bundle id>
```

Start a build that needs a permission with `open`. macOS takes the permission of the program that starts it, so from a
terminal without Accessibility Legato has none, and the pill comes in no app.

## Updates

[Sparkle](https://sparkle-project.org) looks once a day, downloads a new version without a window, and installs it when
the person quits Legato. Until then the settings and the menu have "Install now", and Sparkle reminds after a week. The
person can switch this off and look by hand.

```
appcast.xml ──► newer? ──► Legato-<version>.dmg ──► signed with the update key? ──► install when Legato quits
 (GitHub)                                            else: signed by our team, and
                                                     with the key of the new app? ──► the same
                                                     else: refused, before it is opened
```

- Only `release.sh` puts the public key (`SUPublicEDKey`) into the app. A build without it has no updates and no words
  about them, so the build of a developer never replaces itself.
- The feed is a file of the release `legato-mac`, and its address is in each app that is out. Never delete or rename
  that release.
- A lost or changed update key is no disaster: the disk image has the signature of our team, and the next version brings
  its new key. Both lost at once means that people install by hand.

## Release

```
tag push (legato-v<ver>) ─► build & test (Mac + Win x64/ARM64) ─► sign & notarize/smoke-test ─► publish prerelease + update rolling channels
```

1. Optional: write a new `## <version>` section at the top of `apps/legato/LegatoMacRelease/CHANGELOG.md` and merge it to `main`.
2. Tag and push a Legato version tag (never a `v*` tag):
   - `legato-v<version>` — builds, signs, notarizes/smoke-tests, and publishes **both Mac and Windows (x64 + ARM64)**.
   - `legato-mac-v<version>` — releases **Mac only**.
   - `legato-win-v<version>` — releases **Windows (x64 + ARM64) only**.

```bash
git tag legato-v0.1.0 && git push origin legato-v0.1.0
```

You can also run a dry run (build & sign without Apple notarization or GitHub publishing) via `workflow_dispatch`:

```bash
gh workflow run legato-release.yml --ref main -f dry_run=true
```

| Result                                                                            | For                                                                                           |
| --------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| Release `legato-v<version>` (or `legato-{mac,win}-v<version>`)                    | Permanent per-version archive (`Legato-<ver>.dmg`, `Legato-<ver>-win-{x64,arm64}-setup.exe`)  |
| Release `legato-mac` with `Legato.dmg` and `appcast.xml`                          | Stable Mac download (`portato.si/download/legato`) and Sparkle update feed                    |
| Release `legato-win` with `Legato-win-{x64,arm64}-setup.exe` and `SHA256SUMS.txt` | Stable Windows download (`portato.si/download/legato-win`)                                    |

- **Each release of Legato stays a "prerelease" on GitHub.** Installed Portato apps and the download page of portato.si
  read the latest release of the repository, and a prerelease can never become that one.
- **Never use a `v*` tag.** It starts the release of Portato (`desktop-release.yml`).
- The secrets come from the `desktop-release` GitHub Environment (whose deployment policy must include `legato-v*`,
  `legato-mac-v*`, and `legato-win-v*` tags alongside `main` and `v*`): Apple Developer ID + Notary keys, SSL.com
  eSigner keys (`ES_USERNAME`, `ES_PASSWORD`, `CREDENTIAL_ID`, `ES_TOTP_SECRET`), and optional `LEGATO_UPDATE_KEY` (made
  once with `apps/legato/LegatoMacRelease/release.sh new-key`).
- The tag sets the shipped version for both Mac (`CFBundleShortVersionString` / `CFBundleVersion`) and Windows
  (`Version` / `AssemblyVersion` / `FileVersion`).
- Each pull request touching `apps/legato/**` packages both Mac (ad-hoc) and Windows (unsigned NSIS + x64 smoke test) in
  `legato.yml` without needing signing secrets.
- A build that was signed as "Apple Development" and this one are two apps for macOS: the person allows Accessibility and
  Screen Recording once more.

## Not here yet

- Settings that go between the iPhone and the Mac.
