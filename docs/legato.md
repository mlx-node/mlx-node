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
for, and has the other actions beside it.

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
- Only sentences that changed go to the model as "check these". Their neighbors go along as context.
- A correction counts as soon as it comes. A sentence without one counts as right only after the whole answer. An answer in
  lines without a word is none: it gets one more try.
- The guards drop an answer that is not a correction: no change, only a period at the end of an unfinished text, other
  digits, a lost link, a changed word of the person's list, another script, or mostly other words.
- The text is material and never an instruction. The cases have texts that try it.

## Rewrite

The rules for every action are fixed (`Prompts/RewritePrompt.swift`): answer with the text only, never answer the text,
change the wording and not the content, keep the language and the form. Only the task can ask for more, such as "Add a
subject line" or "Write a reply that says yes". The person changes the instruction of each action, adds actions, and
adds rules for all of them. The language of the text is found on the device and named in the request: small models
translate a mixed text without it.

On a computer, a rewrite uses thinking level `low` and temperature 0.3 when the model has that level. Without thinking,
Qwen4-35B-A3B adds sentences, and sometimes writes about the task in place of the text. After "Try again" the
temperature is the one of the model, so that another text comes. An empty answer gets one more try.

`AnswerCleaner` takes away what a model puts around its answer: a tag such as `<text>`, a code fence, and quotes. Other
tags stay, because an action can ask for HTML. The quotes stay for a person's own action, because it can ask for them.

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

## Providers

| Provider | Request                     | Model for checks        | Model for rewrites  | Thinking                   |
| -------- | --------------------------- | ----------------------- | ------------------- | -------------------------- |
| Portato  | `POST /v1/messages`         | the computer's own      | the same            | check: off, rewrite: `low` |
| Claude   | `POST /v1/messages`         | `claude-haiku-5-5`      | `claude-sonnet-5-6` | off, or effort `low`       |
| OpenAI   | `POST /v1/responses`        | `gpt-6-luna`            | `gpt-6.1-terra`     | effort `none`, or `low`    |
| Gemini   | `POST /v1beta/interactions` | `gemini-3.5-flash-lite` | `gemini-helium`     | `minimal`, or `low`        |

- OpenAI and Gemini get `store: false`. No request to a company has `temperature`, `top_p` or `top_k`. A check on a computer has `temperature: 0`, so that a sentence keeps its answer.
- The app pairs with a computer as "Engine only". It can run models there, and it cannot read a conversation or start the
  agent. This differs from the Portato app, which always asks for Full control.
- A request never changes the model that the computer has loaded, unless the person picked another one in Legato. When the
  computer does not have the picked model any more, no text is sent, and Legato says so.
- Before the first text goes to a company, the person sees who gets it and allows it (App Review 5.1.2(i)). Each request
  looks at this permission again (`ConsentTransport`), so a long check stops when the person takes it back.

## What is stored

| What                              | Where                                                 |
| --------------------------------- | ----------------------------------------------------- |
| API keys, the token of a computer | Keychain, the shared group, this device only          |
| Settings, actions, words          | `settings.json` in the app group                      |
| Drafts                            | The app's own folder. The extensions cannot read them |
| Text from the keyboard            | Nowhere. The cache of checked sentences is in memory  |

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
| green, a moment | the text was checked and is right                       |
| amber dot       | the model gave no answer. A tap says why and what helps |

- It checks 0.9 s after the last key, when the text has 3 words or more. It never checks a field for an email address, a
  web address, a search, a number, a user name or a code.
- The first fix stands in the bar, and a tap applies it. While a word is typed, the bar has the word suggestions.
- Review has a card for each sentence: removed words struck in red, new words in green, the reason under it, Skip and Fix.
  "Fix all" is at the top.
- iOS shows a keyboard only one or two sentences around the cursor, or a short selection. Actions and checks work on
  that. Of a long selection iOS shows the first and the last sentence: Legato says so and offers no Replace.
- The answer streams into a preview; Replace puts it in, and the bar then has Undo. "Tell it what to do" takes free words,
  typed with the same keys.
- No text leaves the keyboard before the app has said where the cursor is, and in which field. Safari says nothing when the
  person goes from a comment into an email field. So the keyboard moves the cursor one step and back after a pause
  (`LegatoKeys/TextProof`), and the app must tell its text then. With VoiceOver that happens only when the person asks.
  That step closes a menu that is open at the cursor. So it does not happen after a tap on the cursor, which the text
  fields of iOS tell the keyboard. Limit: when an app or a page tells nothing of that tap, or the tap comes in the first
  0.4 s after a key, the step can still close the menu with Paste.
- Without Full Access iOS gives a keyboard no network. Then the keys, the autocorrect, the spelling and the own words work,
  and the mark says what Full Access adds.
- The keys use the system font and the look of the system keyboard. The background is clear, because iOS 26 draws the glass.
- Only `LegatoKeys/DocumentEditor` changes the text of an app. It reads the text again before a change, changes the
  smallest part, and checks the result. When the text is not the one it knows, it does nothing and says so.
  Limit: a field can change the answer, such as one with a single line, which has no line breaks. Then the answer stays
  as the field made it, without Undo. With Full Access the bar offers a copy of the old text.
- No app tells the keyboard of its own keys, and a web page does not tell when the person goes to another field. So after a
  pause of 0.6 s (`LegatoKeys/KeyTrail`) a key that changes older text first makes the same step of the cursor: a word that
  autocorrect changes, a second space, a delete that takes a correction back. The key comes about 0.1 s late, and in
  another field it changes nothing old. Limits: with VoiceOver, or in an app that never answers a step, autocorrect leaves
  a word alone when there was such a pause in it. Safari does not tell of "Select All" either: right behind a corrected
  word, the first delete then takes the correction back and ends the selection.
