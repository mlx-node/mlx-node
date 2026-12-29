# Gmail in Portato

The local model searches, reads and drafts mail; only the person sends. Mail and tokens go only between this computer
and Google (`accounts.google.com` in the system browser, `oauth2.googleapis.com`, `gmail.googleapis.com`). There is no
Portato server. Portato holds up to 5 accounts ([Accounts](#accounts)).

## Flow

```
Connect / Add (page) ─▶ POST /api/gmail/connect      (5 accounts: accounts-full, no browser)
                  │ store probe: write + delete mlx-node / gmail-probe ── fails: keychain-unavailable, no browser
                  │ PKCE S256 + state, one-time listener on 127.0.0.1:<random>/callback
                  │ MAIN opens the system browser (mlx-gmail open) ── or the page does, when opened:false
                  ▼
Google consent (gmail.readonly + gmail.send, offline, prompt=consent select_account; Allow sending and sign in
                  again ask the same two with login_hint and prompt=consent)
                  │ browser ─▶ http://127.0.0.1:<port>/callback?code&state
                  ▼
token exchange ─▶ profile (email, lowercased = account id) ─▶ OS store (mlx-node / gmail:<email> = refresh token)
               ─▶ gmail.json (the account: scopes, switches); access token in memory only
               ─▶ callback page "Gmail is connected to Portato" ─▶ MAIN brings the window up (mlx-gmail focus)
               ─▶ both agent hosts restart when idle: new Chat/Work sessions get mlx_gmail

Chat / Work session ─▶ mlx_gmail (stdio MCP, same rules as mlx_web, no token)
                         │ one connection per call: {"v":1,"key":<session key>,"request":{…}}\n
                         ▼
                     host endpoint (gmail-account/broker.ts, in the Control Panel)
                         │ live key? an account on for the mode? ─ no: GMAIL_ERROR needs-token
                         │ the accounts the call may reach, as they are now (below)
                         ▼
                     GET gmail.googleapis.com with each account's token in memory ─▶ {"text":<result text>}\n
Send button (after the page's 5 s Undo) ─▶ POST …/drafts/:call/send {account,…} ─▶ record "unknown"
                     ─▶ messages.send with that account's token ─▶ "sent"
```

- Refresh, per account: every 50 minutes while the account is on for Chat or Work, and before a session starts or
  loads when less than 10 minutes are left (bounded to 10 s for all); a read for `mlx_gmail` refreshes first when less
  than 2 minutes are left. `invalid_grant` → that account is `access-ended`: off, its Keychain item deleted, the keys
  of a mode no account is on for any more revoked. The other accounts go on.
- No file holds a Google token. Each refresh token is only in the OS store ("Keychain" in the code on every platform)
  and in memory; the access tokens only in memory. Every token (current and replaced), every live session key and the
  client secret are redaction needles for everything sent to the page and for Export for debug.
- Quit (`runtime.close()`): the endpoint closes first (every key revoked, every connection ended, the socket node
  removed); then every request to Google (refresh, token exchange, revoke, Send, the reads of `mlx_gmail`) is
  aborted; then the queue, the routes and the draft writes end. Nothing of Gmail writes after it resolves. A stalled
  refresh no longer holds quit for Google's 20 s.
- Disconnect (one account): it turns off and `gmail.json` says so (its entry gets `cleanup: true`) first, and no call
  reaches it any more; then revoke at `oauth2.googleapis.com/revoke`, then its Keychain item is deleted, then the entry
  goes. What fails stays pending (`cleanupPending` in the state; the refresh token stays in the Keychain, unused, until
  Google ended the grant) and is tried again at start, on the next Disconnect or Add, and by Retry on the page's
  notice (`POST /api/gmail/disconnect` with no body: only the pending cleanups run; no connected account and no open
  sign-in is touched, and with none pending nothing changes). An Add refuses
  (`cleanup-pending`) while one cannot finish: the new sign-in may be the same account, and the old revoke would end
  its new grant. Conversations keep the mail they show.
- Cancel (and the dialog's close) ends the sign-in at once and aborts its token exchange and profile read; the commit
  step writes no credential for a sign-in that is no longer current. Only once the Keychain and settings writes began
  does a Cancel wait for them.
- Allow sending (one account) asks `gmail.readonly` + `gmail.send` again (Google has no incremental authorization for
  installed apps), reads the profile with the new token, and replaces that account's credentials only when it is that
  account; else `wrong-account` (or `refused` when the new grant cannot read), and nothing changes. Sign in again
  (`{account}`, for an account whose access ended) works the same way. Granted scopes are always read from Google's
  answer.
- A grant a sign-in does not keep is revoked only when it is not an account Portato holds: revoking ends the whole
  grant of this client and Google account. When the profile is not known yet it is read first; a grant whose account
  cannot be told is left alone while any account is held.

## Accounts

- Up to 5 (`GMAIL_ACCOUNTS_MAX`). The account id is the lowercased address of `users.getProfile`. An Add that comes
  back as an account Portato holds replaces its tokens and scopes (a sign-in again) and adds no copy; at 5 accounts the
  route refuses with `accounts-full` before the browser opens. One sign-in at a time.
- `~/.mlx-node/chat/gmail.json` (0600, no token):
  `{version: 2, askBeforeWeb, accounts: [{email, scopes, checkedAt, useInChat, useInWork, useInPersonal, ended, cleanup, addedAt}]}`
  in add order. `useInPersonal` missing in a file means off; an account that is added gets all three on. An entry with `cleanup: true` is only a pending Disconnect, not an account.
- A version 1 file (the single-account build; Gmail had not shipped) is not carried over: at start Portato revokes the
  token of the old item `mlx-node / gmail` at Google and deletes the item, each once and best effort, and writes the
  empty v2 file. Nothing of it is tried again.
- Which accounts a session reaches is decided at each call, not at session start: an account must be connected, hold
  a token, have `gmail.readonly`, and be on for the session's mode. An account turned off, ended or disconnected is
  never reached, also when the model names it.
- The prompt names the accounts on for the mode when the session starts or loads (`gmailChatRules`,
  `gmailWorkRules`). A change of that list (Add, Disconnect, a switch, end of access) revokes the keys of a mode no
  account is on for, and both agent hosts restart when idle, so sessions load again with a new prompt. Until then a
  running session learns from its results: a search lists the accounts it covered, and an account error lists the
  accounts that are on now.

## How `mlx_gmail` reads mail

`mlx_gmail` holds no Google token and reaches no Google host. The Control Panel listens on one local endpoint per run
and makes the Google calls itself (`gmail-account/broker.ts` + `reader.ts`).

| Part     | What                                                                                                                                                                                                                                                                                                                                                                             |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Endpoint | macOS / Linux: Unix socket `~/.mlx-node/chat/gmail/g-<16 hex>.sock` (folder 0700, node 0600). Past the 103-byte `sun_path` limit: a fresh 0700 `mlxg-*` folder under the temp folder, removed at quit. Windows: named pipe `\\.\pipe\mlx-gmail-<16 hex>`. Started on the first session that gets Gmail; a socket node a killed run left is removed when nothing listens on it.   |
| Key      | 32 random bytes (64 hex) per session that gets `mlx_gmail`, in its env as `MLX_GMAIL_KEY` with `MLX_GMAIL_ENDPOINT`; read once and scrubbed. The host keeps the key's SHA-256 and the session's mode.                                                                                                                                                                            |
| Revoked  | the session is deleted, loads again (a new key), or its agent exits; no account is on for its mode any more; quit. A read that was under way when its key went, or whose account went, gets `needs-token`, not the mail. The host keeps, per key, the account of each thread its searches and reads found (at most 2,000), for drafts.                                           |
| Requests | exactly `gmail_search {query, max, account}`, `gmail_read {threadId, account}` or `gmail_draft {threadId, from}` (`account` / `from`: a lowercased address or null), no other field. Anything else is `bad-request` and calls nothing. No request sends or changes mail; a draft asks only which account it goes out from and makes no Google call; Send stays the page's route. |
| Framing  | one request per connection, one JSON line each way. Request at most 64 KiB (past it the host closes with no reply), 5 s to arrive. Reply: the tool's result text (thread text capped at 24,000 characters). At most 16 reads at once.                                                                                                                                            |
| Time     | the host gives a read 60 s and aborts its Google calls when the client goes, the time is up, or the app quits; `mlx_gmail` waits 75 s.                                                                                                                                                                                                                                           |

Threat model: a process of the same user can read a session key (`ps eww`, the agent's own files) and connect to the
endpoint. It can then search and read mail while that key is live, which the tools allow already, and nothing more:
no token, no Send, no change to the mailbox. On Windows the pipe has libuv's default security, so the key is the guard
there (not yet tried on Windows). While Gmail is on for Work, the Work agent's tools and shell commands can read mail
through Portato this way.

More accounts change none of this: a key reaches the accounts on for its mode, and nothing more. The key of a background
run of Personal reads, and `gmail_draft` answers `bad-request` to it.

Chat and Work (`mlx_web` and `mlx_browser`): mail text leaves the computer through `mlx_web` or an `mlx_browser`
`browser_open` / `browser_type` call only after the person allows that call on its card
([below](#web-calls-after-a-mail-read)), or after the person turned **Ask before web search** off. In Work, shell
commands and other tools still follow the Work permission mode.

Personal opens no card. A conversation of it that read mail is sealed instead: a web search takes only words that the
user typed ([personal-agent.md](personal-agent.md#mail-messages-and-github)). **Ask before web search** does not change
that.

## Platforms

|         | Refresh token store (`gmail-account/secrets.ts`)                                                                         | `mlx_gmail` endpoint                            | Browser and back to the app                                                              |
| ------- | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------- | ---------------------------------------------------------------------------------------- |
| macOS   | login Keychain, one item per account `mlx-node` / `gmail:<address>`                                                      | Unix socket in `~/.mlx-node/chat/gmail/` (0700) | `shell.openExternal`; `app.focus({steal:true})`                                          |
| Windows | Credential Manager, generic credential `gmail:<address>.mlx-node` (Enterprise persistence: roams with a roaming profile) | named pipe `\\.\pipe\mlx-gmail-<16 hex>`        | `shell.openExternal`; `show` + `focus`, which Windows may turn into a taskbar flash      |
| Linux   | Secret Service over D-Bus (gnome-keyring, KWallet, KeePassXC), default collection                                        | as macOS                                        | `shell.openExternal` (`xdg-open`); `show` + `focus`, which the window manager may refuse |

- Linux pins the Secret Service (`{linux: {store: 'secret-service'}}`). `@napi-rs/keyring`'s default falls back to the
  kernel keyring, which forgets the token at reboot; it is never used, and there is no file fallback.
- Connect, Add, sign in again and Allow sending first write and delete a probe item (8 s bound). With no Secret Service on the session bus,
  a missing default collection, a store that is locked and stays locked, or any other failure, the call fails with
  `keychain-unavailable` (E_UNAVAILABLE), `lastSignIn` becomes `keychain`, and the browser never opens. A locked
  collection asks for its password during the probe.
- The page names the store from the renderer's own OS (`hostOs()` in `ui/src/lib/platform.ts`): "macOS Keychain",
  "Windows Credential Manager", "system keyring". The `keychain-unavailable` sentence of the API names it the same way.
- The callback page and the loopback URL (`http://127.0.0.1:<port>/callback`) are the same on every platform.

## The Google client ID and secret

Never committed. The app reads two env vars, `PORTATO_GOOGLE_CLIENT_ID` and `PORTATO_GOOGLE_CLIENT_SECRET`. With
either missing, Gmail reads as `unavailable` and nothing else changes.

- Dev: set both in the shell that starts the app (or the dev harness); the Control Panel inherits them.
- Packaged build: each packager writes `google-oauth.json` into the app's resources folder (`process.resourcesPath`)
  from the same two vars of the build (`bundleGoogleClient` in `google-client.ts`): `package.ts` into
  `Contents/Resources/` before signing, `package-windows.ts` into `resources\` in the `--app-only` phase (before the
  PE files are signed and setup.exe / MSIX are built from that folder), `package-linux.ts` into `resources/` before
  the `.deb`. MAIN reads that file and hands the two values to the Control Panel as the same vars. A build without
  them (local packaging, PR CI) ships without the file. The file is not secret from the user: a desktop OAuth
  client's secret is not confidential.
- Release CI: both are repository secrets (`secrets.PORTATO_GOOGLE_CLIENT_ID`, `secrets.PORTATO_GOOGLE_CLIENT_SECRET`),
  so the `linux` job, which has no environment, can read them. Only three steps of
  `.github/workflows/desktop-release.yml` get them: Windows "Package the Windows ARM64 app", macOS "Package and sign",
  Linux "Package Linux ARM64 (.deb)". A Linux dry run from a branch bundles them too. `ci.yml` never sees them
  (`desktop-release-workflow.test.ts` checks both).
- Both vars are removed from the Work agent's env and from `mlx_gmail`'s env. Chat's agent env is built from nothing.

## Files

| Where                                          | What                                                                                                                                                                                                                                                                 |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `packages/dashboard/src/chat/gmail/`           | `mlx_gmail` server: `server.ts`, `mcp.ts`, `tools.ts`, `broker-client.ts`, `broker-wire.ts` (shared with the host, no imports), `result-text.ts` (writer + parser, no imports); used only by the host: `http.ts`, `message.ts` (MIME walk, HTML to text, quote trim) |
| `packages/dashboard/src/chat/gmail-account/`   | host side: `service.ts`, `broker.ts` (the endpoint), `reader.ts` (search, read), `oauth.ts`, `loopback.ts`, `mime.ts` (RFC 2822 build), `secrets.ts`, `settings.ts`, `drafts.ts`, `types.ts` (wire shapes)                                                           |
| `packages/dashboard/src/api/handlers/gmail.ts` | the routes below                                                                                                                                                                                                                                                     |
| `packages/dashboard/ui/src/lib/gmail-types.ts` | the page's copy of `types.ts`, pinned equal in `chat-store.test.ts`                                                                                                                                                                                                  |
| `packages/desktop/src/google-client.ts`        | the bundled client file                                                                                                                                                                                                                                              |
| `packages/desktop/src/main/broker.ts`          | `mlx-gmail` messages: `open` (only `https://accounts.google.com/o/oauth2/v2/auth`) and `focus`                                                                                                                                                                       |

## API (wire shapes in `gmail-account/types.ts`)

`GmailState` is the reply of most routes and `gmail` of the Chat host state (pushed on every change, so the page
sees `connecting → connected` with no polling):

```ts
{
  status: 'unavailable' | 'not-connected' | 'connecting' | 'connected' | 'access-ended' | 'keychain-error';
  accounts: Array<{ email: string; status: 'connected' | 'access-ended' | 'keychain-error';
    canRead: boolean; canSend: boolean; checkedAt: number | null; useInChat: boolean; useInWork: boolean;
    useInPersonal: boolean; addedAt: number }>;   // add order
  askBeforeWeb: boolean;
  signIn: { purpose: 'connect' | 'allow-send'; account: string | null; authUrl: string; startedAt: number;
    expiresAt: number } | null;   // account: null for an Add
  cleanupPending: boolean; sendsEnded: number;
  lastSignIn: { purpose; outcome: 'connected' | 'send-allowed' | 'refused' | 'blocked' | 'timed-out' | 'cancelled'
    | 'wrong-account' | 'keychain' | 'failed'; account: string | null; at: number } | null;
}
// status: connected while any account is; else connecting during a sign-in; else keychain-error or access-ended
// when an account is; else not-connected.
```

| Route                                                     | Body                                                                | Reply                                        |
| --------------------------------------------------------- | ------------------------------------------------------------------- | -------------------------------------------- |
| `GET /api/gmail`                                          | none                                                                | `GmailState`                                 |
| `POST /api/gmail/connect` (Add; `account`: sign in again) | none, or `{account}`                                                | `{authUrl, opened, gmail}`                   |
| `POST /api/gmail/connect/open` (Open again)               | none                                                                | `{authUrl, opened, gmail}`                   |
| `POST /api/gmail/connect/cancel`                          | none                                                                | `GmailState`                                 |
| `POST /api/gmail/allow-send` (asks both scopes again)     | `{account}`                                                         | `{authUrl, opened, gmail}`                   |
| `PUT /api/gmail/switches` (no `account`: every account)   | `{account?, useInChat?, useInWork?, useInPersonal?, askBeforeWeb?}` | `GmailState`                                 |
| `POST /api/gmail/disconnect` (none: Finish disconnecting) | `{account}`, or none                                                | `GmailState`                                 |
| `GET /api/gmail/conversations/:id/drafts`                 | none                                                                | `{drafts: {[toolCallId]: GmailDraftRecord}}` |
| `POST /api/gmail/conversations/:id/drafts/:call/send`     | `{account, to, cc?, subject, body, threadId?}`                      | `{draft, gmail}`                             |
| `POST /api/gmail/conversations/:id/drafts/:call/discard`  | none                                                                | `{draft, gmail}`                             |
| `POST /api/gmail/conversations/:id/drafts/:call/not-sent` | none                                                                | `{gmail}`                                    |

- A paired device may call `PUT /api/gmail/switches`, for Personal as for Chat and Work. Connect and Allow sending stay on the host, and so do the switches of GitHub and iMessage.
- `opened: false` means no desktop app (dev harness): the page opens `authUrl` itself. Copy link copies `authUrl`.
- `GmailDraftRecord`: `{state: 'sent', account, messageId, threadId, to, cc?, subject?, body?, at}`,
  `{state: 'unknown', account, to, cc?, subject?, body?, at}`, `{state: 'discarded', at}`, or (only in a reply, never on disk)
  `{state: 'sending', at}` while a Send of this run holds the draft. `unknown` is written before `messages.send` goes
  and stays when no answer says Gmail took the message (lost reply, 5xx, timeout) or the `sent` record could not be
  saved; Send and Discard refuse it (`delivery-unknown`). The card shows "Not confirmed" with Check in Gmail (Sent mail)
  and Mark as not sent, which calls `not-sent` and opens the draft again. Gmail's 400/401/403/404/413/429 answers say
  it did not take the message: the record goes and the draft is open again. A sent record keeps To, Cc, Subject and body exactly as the send route got them, so a
  reload shows what was sent, not the model's draft. The file of a conversation stays under 8 MiB: past it, the oldest
  sent records lose `cc`, `subject` and `body` (never their state and ids), and the card shows the model's draft for
  them. No record is ever dropped: a conversation keeps at most 500, and past that a draft with no record
  is not sent or discarded (`drafts-full`); Mark as not sent frees one. Only a missing file reads as no records. A file
  that does not read whole (not a file, past 16 MiB, bad JSON, one entry that does not read) is never written over:
  the drafts route, Send (before any call to Google), Discard and Mark as not sent are refused (`drafts-unreadable`),
  and the cards say so with Send and Discard off. Deleting the conversation still removes the file. A reload reads the records with the drafts route, and reads them again when `sendsEnded` (Sends of this run that
  ended) changes, so a card that read `sending` shows how the Send ended. Gmail's "Open in Gmail" link:
  `https://mail.google.com/mail/u/0/#all/<messageId>`.
- Send, Discard and Mark as not sent of one draft hold it one at a time; the hold is taken before anything is awaited,
  so of two that race one runs and the other is refused (`sending`, `discarding`).
- A refused Send or Discard is an `ApiError` whose `reason` is a `GmailSendFailure` (`read-only`, `already-sent`,
  `discarded`, `sending`, `discarding`, `delivery-unknown`, `bad-address`, `not-connected`, `access-ended`, `keychain-unavailable`, `refused`,
  `rate-limited`, `unreachable`, `gmail-unavailable`, `drafts-full`, `drafts-unreadable`) and whose message is a fixed sentence ("Not sent: {message}").
  Other routes: `send-allowed` / `no-sign-in` / `accounts-full` / `not-connected` / `sign-in-failed` /
  `cleanup-pending` (`E_CONFLICT` / `E_UNAVAILABLE`).
- Send goes out from `account` with its token (`From:` is the account); an account without `gmail.send` is
  `read-only` (Allow sending for that account). It replies in the thread (`threadId`, `In-Reply-To`, `References` from
  the thread's last message) when `threadId` names a thread that account can read; else the mail goes out as a new
  one.

## Tool calls in the transcript

The tool entry's `name` is `use_tool` (Chat, and Work when tools are deferred) with
`input = {"variant":"UseTool","tool_name":"mlx_gmail__gmail_…","tool_input":{…}}`, or the direct name
`mlx_gmail__gmail_search` / `mlx_gmail__gmail_read` / `mlx_gmail__gmail_draft` with
`{"variant":"MCPTool","tool_name":…,"tool_input":{…}}` (read them like `parseWebCall` in `ui/src/lib/web-tools.ts`).

| Tool           | `tool_input`                                     | `output` (parse with `parseGmailResultText`)                                                                                                                                                                                                                                                              |
| -------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gmail_search` | `{query, max?, account?}` (max 1-25, default 10) | `GMAIL_SEARCH results=N` / `query: …`, with several accounts on `accounts: a, b` and, when one failed, `not searched: a (<code>)`; then blocks `[n] thread=<id> id=<id>[ unread]`, with several accounts on `account: <address>`, `from:`, `to:`, `date:` (`YYYY-MM-DD HH:MM`), `subject:`, `snippet:`    |
| `gmail_read`   | `{threadId, account?}`                           | `GMAIL_THREAD thread=<id> messages=N`, `subject:`, with several accounts on `account:`, optional `note:` (cut), the untrusted-text note, then per message `--- message n of N id=<id>`, `from:`, `to:`, `cc:`, `date:`, `attachments:`, blank line, text. At most 24,000 characters, newest messages kept |
| `gmail_draft`  | `{to, cc?, subject, body, threadId?, from?}`     | `GMAIL_DRAFT shown`, `from: <address>` when the host chose the account, then "The draft is shown to the user. Only the user can send it." The draft card renders from `tool_input` and that line; the tool call id keys the draft record                                                                  |
| any            |                                                  | `GMAIL_ERROR <code>` + a fixed sentence: `needs-token`, `no-access`, `rate-limited`, `offline`, `timeout`, `not-found`, `bad-request`, `gmail-error`, `needs-account`, `unknown-account`, `other-account`; the last three add `accounts: a, b`                                                            |

Account rules (host, `GmailService.answer`; "on" = on for the session's mode now):

| Call   | Rule                                                                                                                                                                                                                                                          |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| search | `account` named: only it (`unknown-account` when it is not on). Else every account on, each asked for `ceil(max / n)`, merged newest first, cut to `max`.                                                                                                     |
| read   | `account` named: only it. None named: the only account on, else `needs-account`.                                                                                                                                                                              |
| draft  | Reply (`threadId`): the account this session found the thread in (`other-account` when `from` names another); unknown: `from`, else the only account on, else `needs-account`. New: `from`, else the only account on, else no `from:` line and the card asks. |
| any    | Results name the account only when more than one account is on.                                                                                                                                                                                               |

There is no send tool. Reads and drafts need no click: Chat approves them like the web tools, and Work allows them
with no card for a session that has `mlx_gmail` (`workGmailAnswer` in `permissions.ts`).

## Web calls after a mail read

An email is untrusted text. A prompt injection in it can make the model put mail text into a search query or a page
address, and `mlx_web` would then send it to the search or crawl provider. So once a Chat or Work conversation has Gmail
search or read results in its context, of any account (approved in this run, or found in the entries it was loaded with;
a rewind reads the kept entries again), each of its `mlx_web` calls waits for the person while **Ask before web search**
is on (the default):

```
session/request_permission (web_search / web_fetch)
  │ Chat — decideChatPermission: rows 1-4, row 8 (fetch text unreadable), then row 9:
  │   mail read + askBeforeWeb + the provider of the tool is set
  │   input not an object, or longer than 100,000 characters ─▶ refused (arguments-unreadable), no card
  │   no reject-once offered ─▶ cancelled, session/cancel (row 2)
  │ Work — decideWorkWebPermission (runs before Ask / Auto / Bypass):
  │   mail read + askBeforeWeb + the provider of the tool is set
  │   malformed call, unreadable/oversized input, or missing allow-once / reject-once ─▶ rejected/cancelled, no card
  ▼
host: Chat increments approvals + 1 (same cap as web calls);
  │ card { kind: 'web' } in session.interactions, owned by the typed turn (Chat) or the calling owner —
  │ typed turn, wake, or workflow run (Work, including subagent calls)
  │ pushed to the page: onInteraction ─▶ the conversation stream (`interaction`), and in the snapshot
  ▼
POST /api/chat/conversations/:id/interactions/:iid  { web: 'allow' | 'always' | 'deny' }
  allow  ─▶ allow-once (the mlx_web ledger still checks a fetch address)
  always ─▶ gmail.json askBeforeWeb = false (saved first; a failed save leaves the card open), then allow-once
  deny   ─▶ reject-once + _meta.followup_message = the "did not allow" note; the turn goes on
```

- The card shows every value the tool receives, whole: the query (search) or the address (fetch), then every other
  argument; the provider; for a fetch the site host. Values are what `use_tool` reads from a text input, not the
  model's raw text. Keys are redacted, hidden characters are shown as `\u{…}`.
- The notes the model gets: "The user did not allow this web search. Do not try it again. Answer without it." and
  "The user did not allow opening this page. …" (`WEB_SEARCH_DENIED_NOTE`, `WEB_FETCH_DENIED_NOTE`). The agent stores
  them as the user's message; the thread shows the web row as not sent, with no row for the note.
- Nothing allows a call by default. Stop, the turn's 10 minute cap (Chat), the conversation's session going, the agent
  stopping (app quit, restart) and the agent no longer waiting withdraw the card (`cancelled`). No window on the host
  stream for 60 s denies it with the note. Two calls open two cards; each needs its own answer.
- No card, as before the mail read: the setting is off, or the tool's provider is not set (the tool sends nothing).
- **Ask before web search** is in Settings › Integrations › Gmail (one switch for all accounts) and in
  `GmailState.askBeforeWeb`. Always allow on a card turns it off for every Chat and Work conversation. The first account
  added, the last one disconnected, the end of access of the last connected one, and the v1 reset set it on again. The
  model has no way to change it: only the switch (`PUT /api/gmail/switches {askBeforeWeb}`) and the card route do.
- With the setting off, a harmful email can make the model send mail text to the search or crawl provider. The
  person accepts that risk when they turn it off; the card and the switch say so.

In Work, `mlx_web` calls are protected by **Ask before web search** in every permission mode (Ask, Auto, and Bypass
alike; switching to Bypass also leaves open web cards waiting for approval). The Gmail broker tracks mail reads per
session key before replying to `mlx_gmail`, switches that session's fail-closed `MLX_WEB_GATE` file
(`web-ledger/work-<uuid>.gate`) to `ask` (failing closed with `GMAIL_ERROR gmail-error` if the gate file can neither be
updated nor removed), and adds only that session and its subagents to the Work guard plugin's per-session `ask-web`
matcher so unrelated Work sessions stay silent and user `PreToolUse` hooks keep working. Reloading or rewinding a Work
session also scans referenced subagent transcripts (bounded BFS) so subagent-only mail reads restore `ask` and `ask-web`
before `session/load`. Approving a Work web card writes one single-use SHA-256 digest grant (no plaintext query or URL on
disk) into the session's gate file before settling `allow-once`, revokes it as soon as the call finishes, cancels, its
turn/wake/run ends, or `mlx_web` is lost, and `mlx_web` itself rejects any unapproved, replayed, or unreadable-gate call
with `WEB_ERROR blocked`.

`mlx_browser` calls are gated the same way once a conversation has read mail while **Ask before web search** is on:
every `mlx_browser__browser_open` and `mlx_browser__browser_type` call waits on a browser approval card showing the
exact address or typed text (with hidden characters shown and secrets redacted) before the host mints its single-use
broker grant. This holds in both Chat and Work, for both the main agent and helper subagents, and in every Work
permission mode including Bypass (`decideBrowserPermission` evaluates `mailAsk` before Bypass, and the Work guard's
third `PreToolUse` hook forces every `mlx_browser` call through the host so saved allow rules cannot skip consent).
Denying returns `BROWSER_OPEN_DENIED_NOTE` / `BROWSER_TYPE_DENIED_NOTE` to the model. Work shell commands, user MCP
servers, and other tools still follow the Work permission mode the person picked.
