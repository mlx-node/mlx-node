# Legato

`apps/legato` is a writing assistant for iPhone and iPad: it checks and rewrites what a person types, in any app. The
model is the person's own choice: their computer with Portato, or an API key for Claude, OpenAI or Gemini. "Legato" is a
working name. The menu bar app for the Mac has the same engine, and [a page of its own](legato-mac.md).

```
Legato (app)        apps/legato/Legato            write page, actions, words, settings, pairing
LegatoKeyboard      apps/legato/LegatoKeyboard    a full keyboard with the assistant in its bar
LegatoTranslate     apps/legato/LegatoTranslate   "Translate" on selected text, with any keyboard
LegatoAction        apps/legato/LegatoAction      the share sheet, for apps that share their text
      │
      ├─ Shared      views that all four use
      ├─ Design      the files of apps/ios/Portato/Design: one design system, no copies
      │
LegatoKit (package) apps/legato/LegatoKit
   ├─ LegatoKit      check, rewrite, prompts, providers, settings, keys
   ├─ LegatoKeys     what the keyboard decides without a view: layouts, shift, autocorrect, edits in the document
   ├─ LegatoDesk     the same for the Mac app: selection, shortcuts, text on the screen, voice
   └─ legato-lab     runs the prompts over the cases and counts what they get right
      │
PortatoKit          apps/ios/PortatoKit           pairing, pinned TLS, relay
```

## The three ways in

| Way         | When                                                  | How the text goes back                                 |
| ----------- | ----------------------------------------------------- | ------------------------------------------------------ |
| Keyboard    | While typing; or after a switch from another keyboard | The document proxy                                     |
| Translate   | Text is selected, any keyboard, also Pinyin           | `context.finish(translation:)`, when the app allows it |
| Share sheet | The app shares the selected text                      | The result is copied; some apps also take it back      |

iOS has no public way to add an item to the edit menu of other apps, or to be the model of Writing Tools. Translate is the
only system item that opens another app's view on selected text and can replace it. The person picks Legato once in
Settings › Apps › Legato › Default Translation App. The sheet starts with the translation, because that is what the person asked
for, and has the other actions beside it. A language that the person picks in the sheet counts for this text, also when
the text is in that language already, such as "Portuguese (Portugal)" for a text from Brazil. It stays for the next
text: for the way back when the text is in the first language, and else as the first language. Another form of the first
language counts only for this text, because without it no text in that language would have a way back.

iOS does not tell an app that it is the default translation app. So "Use it on selected text" in the settings says Ready
only after the sheet opened once. After a tap on "I picked Legato" alone it says "Not used yet". When the person picks
another app later, it still says Ready.

## Check

```
text ──► sentences (NLTokenizer)
           │  a sentence that was checked before comes from the cache
           ▼
   own words + spelling (on the device, at once, also without a network)
           ▼
   numbered sentences ──► model ──► number, corrected sentence, reason
           ▼
   guards ──► word diff ──► Correction (card) with TextEdits (the smallest changes)
```

- The model answers with whole corrected sentences and never with positions. It gets a sentence right more often than a
  list of small edits, and the number says where the sentence is. The device finds the small changes itself.
- Claude, OpenAI and Gemini answer in a JSON schema. A model on the person's computer answers in lines
  (`2 | corrected | reason`), because the engine does not enforce a schema and a quote inside a reason breaks JSON.
- A company writes its answer in the order of the schema. So the keys of a request are sorted, and their names give the
  order: the number (`at`), the sentence, and then the reason.
- Limit: a sentence can have a sign `|` of its own. When its line has more or fewer of them than the sentence and the
  reason need, nobody can tell the two apart, and the sentence counts as right.
- Only sentences that changed go to the model as "check these". Their neighbors go along as context.
- A correction counts as soon as it comes. A sentence without one counts as right only after the whole answer. An answer in
  lines without a word is none: it gets one more try.
- The guards drop an answer that is not a correction: no change, only a period at the end of an unfinished text, other
  digits, a lost link, a changed word of the person's list, another script, or mostly other words.
- The text is material and never an instruction. The cases have texts that try it.
- A sentence that the person fixed is checked again, as each changed sentence. That is on purpose. Of 101 corrected
  sentences, Qwen4-35B-A3B corrected 12 once more, and about 8 of these had a real mistake that the first check missed.

## Rewrite

The rules for every action are fixed (`Prompts/RewritePrompt.swift`): answer with the text only, never answer the text,
change the wording and not the content, keep the language and the form. Only the task can ask for more, such as "Add a
subject line" or "Write a reply that says yes". The person changes the instruction of each action, adds actions, and
adds rules for all of them. The language of the text is found on the device and named in the request: small models
translate a mixed text without it.

On a computer, a rewrite uses thinking level `low` and temperature 0.3 when the model has that level. Without thinking,
Qwen4-35B-A3B adds sentences, and sometimes writes about the task in place of the text. After "Try again" the
temperature is the one of the model, so that another text comes. An empty answer gets one more try, and never at
temperature 0 again, because the same question can get the same nothing. An answer that says the task of the request
again counts as empty. It was seen once on a phone and not in 2,300 tries after that, and "Replace" would put the
instructions into the message.

A small model writes the comma of English between Chinese and Japanese words, so a request names the marks of these
languages. Without that, 11 of 48 translations into them had a wrong mark. With it, none had.

`AnswerCleaner` takes away what a model puts around its answer: a tag such as `<text>`, a code fence, and quotes. A
fence stays when words come after its block. Other tags stay, because an action can ask for HTML. The quotes stay for a
person's own action, because it can ask for them.

`legato-lab` runs the cases of `LegatoKit/Sources/legato-lab/Cases` against a real model. Run it after each change of a
prompt, and read the answers of a rewrite: the tool finds a lost name, and not a stiff sentence.

```bash
yarn mlx serve --port 18990 --no-persist-cache --max-context 32K --thinking-levels
swift run --package-path apps/legato/LegatoKit legato-lab check --url http://127.0.0.1:18990 --model <id>
swift run --package-path apps/legato/LegatoKit legato-lab rewrite --url http://127.0.0.1:18990 --cases rewrite-held-out.json
swift run --package-path apps/legato/LegatoKit legato-lab translate --url http://127.0.0.1:18990
swift run --package-path apps/legato/LegatoKit legato-lab read --url http://127.0.0.1:18990   # Explain and Define
```

| 2026-12-24                   | Check, 47 | Check, new, 40 | Options, 12 | Rewrites, 177 | Rewrites that need an edit |
| ---------------------------- | --------- | -------------- | ----------- | ------------- | -------------------------- |
| Qwen4-35B-A3B Q4 on a Mac    | 45 to 47  | 37 to 39       | 10 or 11    | 173           | 21                         |
| Claude Haiku 5.5, Sonnet 5.6 | 46        | 40             | 10          | 175           | 11                         |

Qwen4-35B-A3B also gets 54 of 54 translations right, 47 to 49 of 51 explanations and definitions, and 11 of 11 notes of
own actions and copies. The Claude models have no number for these yet.

No check changed a right text. The Claude models ran through the `claude` command, not through the API. A strict judge
(Claude Opus 5.6, blind) counted the last column. OpenAI and Gemini are not measured yet.

## Icons

The app, the keyboard and the sheets of the two extensions draw the actions and their buttons with `LegatoIcon`
(`Shared`). It finds a drawing by the name of an SF Symbol, which is what a saved action has, and shows that symbol when it
has none. The drawings are paths and not pictures, so the keyboard pays almost no memory for them. SF Symbols stay where
iOS owns the look: bars, swipe actions, menus, Shortcuts, the row of the share sheet, the keys, and where a symbol changes
with an effect. Many drawings are from [Lucide](https://lucide.dev); its license is in Settings › Licenses.

## Providers

| Provider | Request                     | Model for checks        | Model for rewrites  | Thinking                   |
| -------- | --------------------------- | ----------------------- | ------------------- | -------------------------- |
| Portato  | `POST /v1/messages`         | the computer's own      | the same            | check: off, rewrite: `low` |
| Claude   | `POST /v1/messages`         | `claude-haiku-5-5`      | `claude-sonnet-5-6` | off, or effort `low`       |
| OpenAI   | `POST /v1/responses`        | `gpt-6-luna`            | `gpt-6.1-terra`     | effort `none`, or `low`    |
| Gemini   | `POST /v1beta/interactions` | `gemini-3.5-flash-lite` | `gemini-helium`     | `minimal`, or `low`        |

- OpenAI and Gemini get `store: false`. No request to a company has `temperature`, `top_p` or `top_k`. A check on a computer has `temperature: 0`, so that a sentence keeps its answer.
- A request to a company ends after 20 s of silence, and after 60 s when its model thinks or the request is a rewrite: a
  model that thinks can be silent for 30 s in the middle of an answer.
- Legato has a key of its own for a computer, and it is "Engine only". It can run models there, and it cannot read a
  conversation or start the agent. This differs from the Portato app, which always asks for Full control.
- With Portato on the same iPhone or iPad, "Connect with Portato" gets this key without a PIN. Legato opens Portato, the
  person taps Allow there, and Portato opens Legato again ([how](ios-app.md#a-key-for-legato)). `AppModel` takes the key
  when the app comes to the front, also when iOS ended Legato meanwhile, and then the setup goes on at its step. The key
  ends when the computer forgets the phone or Legato, and when Portato on the phone forgets the computer while that
  answers.
- Without Portato, or with "Pair without it", Legato pairs by itself: a computer on the network, an address or a pairing
  code. Legato for Mac always pairs this way.
- A request never changes the model that the computer has loaded, unless the person picked another one in Legato. When the
  computer does not have the picked model any more, no text is sent, and Legato says so.
- Before the first text goes to a company, the person sees who gets it and allows it (App Review 5.1.2(i)). Each request
  looks at this permission again (`ConsentTransport`), so a long check stops when the person takes it back.
- A company gets the text, the instruction of the action, the rules, and the words to keep: a check sends those that are
  in the text, and an action sends all. A check puts the person's replacements into the sentences first
  (`Checker.local`), so the long form goes out before anybody taps Fix. The question on the iPhone and on the Mac says
  so, and how long a company can keep a text. Its words are in `Shared/CompanyFacts.swift`.

## What is stored

| What                                            | Where                                                 |
| ----------------------------------------------- | ----------------------------------------------------- |
| API keys, the token and the relay of a computer | Keychain, the shared group, this device only          |
| Names and addresses of the paired computers     | The defaults of the app group                         |
| Settings, actions, words, rules, permissions    | `settings.json` in the app group                      |
| Drafts                                          | The app's own folder. The extensions cannot read them |
| The request to Portato, and its answer          | Keychain, the group of the two apps, until it is used |
| The id of the last request to Portato           | The app's own defaults                                |
| Text from the keyboard                          | Nowhere. The cache of checked sentences is in memory  |

Portato can keep the beginnings of prompts in its cache on the disk of the computer (`~/.cache/mlx-node`), for a text of
Legato as for each chat. The Cache page of Portato clears the shared cache, and the cache of each model that no engine
uses.

The extensions cannot read the group of the two apps. The answer has a key, so Legato removes the item as soon as it has
saved the key, and it removes an answer to a request that it does not know.

An extension writes nothing of a pairing but the relay. A computer names its relay in its answer to a ping, and the
keyboard can be the only part of Legato that a person uses at home. The extension changes only an item that is in the
Keychain already, and only while that has the token that the extension used. So a forgotten computer stays forgotten,
and a newer pairing stays as it is.

## The keyboard

```
┌──────────────────────────────────────────┐
│ ☺3   have went → went       tomorrow   ✦ │  bar: the mark · one fix or three words · actions
├──────────────────────────────────────────┤
│  q  w  e  r  t  y  u  i  o  p            │
│   a  s  d  f  g  h  j  k  l              │  the keys, or a panel of the same height:
│  ⇧  z  x  c  v  b  n  m  ⌫               │  Review (the corrections) or Actions
│  123      space            return        │
└──────────────────────────────────────────┘
```

| The mark        | Means                                                   |
| --------------- | ------------------------------------------------------- |
| quiet           | nothing to say, or a field that is not checked          |
| the slur draws  | a check runs                                            |
| red number      | so many corrections. A tap opens Review                 |
| amber number    | the device found these, and the model gave no answer    |
| green, a moment | the text was checked and is right                       |
| amber dot       | the model gave no answer. A tap says why and what helps |

- It checks 0.9 s after the last key, when the text has 3 words or more. It never checks a field for an email address, a
  web address, a search, a number, a user name or a code.
- The first fix stands in the bar, and a tap applies it. While a word is typed, the bar has the word suggestions, from the
  first letter on. Between two words the row stays, empty, and it leaves 1.2 s after the last key, so the bar does not
  change with each space.
- The words change as on the system keyboard (`LegatoKeyboard/Views/MorphingWord`): the letters that both words have slide
  to their new place, the others fade from left to right, all in about 0.3 s. A word in a script without single letters,
  such as Chinese, fades as one piece. With Reduce Motion nothing slides or grows.
- In a password field, and in a field right above one, iOS offers only its own keyboards. It takes such a field for a user
  name.
- Review has a card for each sentence: removed words struck in red, new words in green, the reason under it, Skip and Fix.
  "Fix all" is at the top. While Review is open, the keyboard checks each sentence that the person taps in, also with
  "Check while I type" off, with VoiceOver, and in a field that wants no marked words.
- iOS shows a keyboard only one or two sentences around the cursor, or a short selection. Actions and checks work on
  that. Of a long selection iOS shows the first and the last sentence: Legato says so and offers no Replace.
  Limit: a selection with two spaces beside each other counts as cut, because iOS shows two spaces in the place of the
  part that it left out. Replace is then not offered, and nothing is checked. Spaces at the end of the selection, or at
  the start of a later line in it, do not count.
- The answer streams into a preview; Replace puts it in, and the bar then has Undo. "Tell it what to do" takes free words,
  typed with the same keys.
- No text leaves the keyboard before the app has said where the cursor is, and in which field. Safari says nothing when the
  person goes from a comment into an email field. So the keyboard moves the cursor one step and back after a pause
  (`LegatoKeys/TextProof`), and the app must tell its text then. VoiceOver reads a letter for each such step, so with it
  that happens only when the person asks, or while Review is open.
  That step closes a menu that is open at the cursor. So it does not happen after a tap on the cursor, which the text
  fields of iOS tell the keyboard. Limit: when an app or a page tells nothing of that tap, or the tap comes in the first
  0.4 s after a key, the step can still close the menu with Paste.
- Without Full Access iOS gives a keyboard no network. Then the keys, the autocorrect, the spelling and the own words work,
  and the mark says what Full Access adds.
- The keys use the system font and the look of the system keyboard. The background is clear, because iOS 26 draws the glass.
  The colors, the sizes and the times of a pressed key come from films of the system keyboard in the simulator: a letter
  has its preview 3 pt above the key, and it stays 0.04 s after the finger leaves, so a fast tap is seen too.
  Limit: iOS lets a keyboard draw nothing above its own top edge, so the preview of the first row is lower.
- Only `LegatoKeys/DocumentEditor` changes the text of an app. It reads the text again before a change, changes the
  smallest part, and checks the result. When the text is not the one it knows, it does nothing and says so. When the
  text around the words has changed, it looks for them again, and does nothing when they stand there twice.
  Limit: a field can change the answer, such as one with a single line, which has no line breaks. Then the answer stays
  as the field made it, without Undo. With Full Access the bar offers a copy of the old text.
- No app tells the keyboard of its own keys, and a web page does not tell when the person goes to another field. So after a
  pause of 0.6 s (`LegatoKeys/KeyTrail`) a key that changes older text first makes the same step of the cursor: a word that
  autocorrect changes, a second space, a delete that takes a correction back, a tap on a word of the bar, and a space or a
  sign right behind that word. The key comes about 0.1 s late, and in another field it changes nothing old. With VoiceOver
  only the second space, the tap on a word and the key behind it make the step.
  Limits: with VoiceOver, or in an app that never answers a step, autocorrect leaves a word alone when there was such a
  pause in it. In an app that never answers, two spaces with such a pause make no period, and a tap on a word of the bar
  changes the letters at the cursor, whatever field that is. Safari does not tell of "Select All" either: right behind a
  corrected word, the first delete then takes the correction back and ends the selection.
- `swift test --package-path apps/legato/LegatoKeyboardTests` runs the keyboard without a view on fields that tell each
  change, only a step of the cursor, or nothing.

## TestFlight

`.github/workflows/legato.yml` sends the iPhone app to TestFlight. Each merge to `main` that changes `apps/legato`,
PortatoKit or the shared design makes a build. A manual run on `main` makes one too. The job works as the one of
[Portato](ios-app.md#testflight), with the same secrets, and it stops before the upload when a part lost an entitlement.

What it needs at Apple:

| Where                     | Value                                                                                                |
| ------------------------- | ---------------------------------------------------------------------------------------------------- |
| App ID of the app         | `ai.mlxnode.legato`, with the app group `group.ai.mlxnode.legato` and the translation app capability |
| App IDs of the extensions | `ai.mlxnode.legato.keyboard`, `.action` and `.translate`, with the same app group                    |
| App Store Connect         | "Legato Writing" (Apple ID 6853020808). The name on the Home Screen is "Legato"                      |
| TestFlight group          | An internal group with automatic distribution                                                        |

The version is `MARKETING_VERSION` in the project, and the build number is `<run number>.<attempt>` of the workflow.
