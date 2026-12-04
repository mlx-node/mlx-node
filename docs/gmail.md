# Gmail in Portato

The local model searches, reads and drafts mail; only the person sends. Mail and tokens go only between this computer
and Google (`accounts.google.com` in the system browser, `oauth2.googleapis.com`, `gmail.googleapis.com`). There is no
Portato server.

## Flow

```
Connect (page) ─▶ POST /api/gmail/connect
                  │ store probe: write + delete mlx-node / gmail-probe ── fails: keychain-unavailable, no browser
                  │ PKCE S256 + state, one-time listener on 127.0.0.1:<random>/callback
                  │ MAIN opens the system browser (mlx-gmail open) ── or the page does, when opened:false
                  ▼
Google consent (gmail.readonly + gmail.send, offline, prompt=consent, include_granted_scopes)
                  │ browser ─▶ http://127.0.0.1:<port>/callback?code&state
                  ▼
token exchange ─▶ profile (email) ─▶ OS store (mlx-node / gmail = refresh token)
               ─▶ gmail.json (email, scopes, switches) ─▶ access token file (0600)
               ─▶ callback page "Gmail is connected to Portato" ─▶ MAIN brings the window up (mlx-gmail focus)
               ─▶ both agent hosts restart when idle: new Chat/Work sessions get mlx_gmail

Chat / Work session ─▶ mlx_gmail (stdio MCP, same rules as mlx_web) ─▶ reads the token file at every call
Send button (after the page's 5 s Undo) ─▶ POST …/drafts/:call/send ─▶ messages.send ─▶ gmail-drafts/<conv>.json
```

- Refresh: every 50 minutes while Gmail is on for Chat or Work, and before a session starts or loads when less than
  10 minutes are left (bounded to 10 s). `invalid_grant` → `access-ended`: Gmail off, Keychain item and token file
  deleted.
- The token file (`~/.mlx-node/chat/gmail/access-token`) holds only the access token, written by temp file + rename,
  and exists only while Gmail is on for a mode. It is deleted on Disconnect, when both switches are off, and on quit.
- The refresh token is only in the OS store ("Keychain" in the code on every platform) and in memory. Every token
  (current and replaced) and the client secret are redaction needles for everything sent to the page and for Export
  for debug.
- Quit (`runtime.close()`): the Gmail service waits for its queued steps and for a Send or Discard in flight, then
  deletes the token file; nothing of Gmail writes after it resolves.
- Disconnect: revoke at `oauth2.googleapis.com/revoke`, delete the Keychain item, the token file and the settings.
  Conversations keep the mail they show.
- Work: the agent's shell can read the token file (one-hour token). The Work rules tell the model not to.

## Platforms

|         | Refresh token store (`gmail-account/secrets.ts`)                                                               | Token file folder                                                                                                                          | Browser and back to the app                                                              |
| ------- | -------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| macOS   | login Keychain, item `mlx-node` / `gmail`                                                                      | `~/.mlx-node/chat/gmail/`, 0700, file 0600                                                                                                 | `shell.openExternal`; `app.focus({steal:true})`                                          |
| Windows | Credential Manager, generic credential `gmail.mlx-node` (Enterprise persistence: roams with a roaming profile) | `%USERPROFILE%\.mlx-node\chat\gmail\`; mode bits do nothing, the profile folder's ACL (the user, SYSTEM, Administrators) is the only guard | `shell.openExternal`; `show` + `focus`, which Windows may turn into a taskbar flash      |
| Linux   | Secret Service over D-Bus (gnome-keyring, KWallet, KeePassXC), default collection                              | as macOS                                                                                                                                   | `shell.openExternal` (`xdg-open`); `show` + `focus`, which the window manager may refuse |

- Linux pins the Secret Service (`{linux: {store: 'secret-service'}}`). `@napi-rs/keyring`'s default falls back to the
  kernel keyring, which forgets the token at reboot; it is never used, and there is no file fallback.
- Connect and Allow sending first write and delete a probe item (8 s bound). With no Secret Service on the session bus,
  a missing default collection, a store that is locked and stays locked, or any other failure, the call fails with
  `keychain-unavailable` (E_UNAVAILABLE), `lastSignIn` becomes `keychain`, and the browser never opens. A locked
  collection asks for its password during the probe.
- The token file is replaced by temp file + `rename` (libuv on Windows: `MoveFileExW(…, MOVEFILE_REPLACE_EXISTING)`;
  Node opens files with `FILE_SHARE_DELETE`, so `mlx_gmail` reading it does not block it). A failed write is tried 3
  times, 100 and 200 ms apart, for a scanner that holds the new file for a moment.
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

| Where                                          | What                                                                                                                                                                                  |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `packages/dashboard/src/chat/gmail/`           | `mlx_gmail` server: `server.ts`, `mcp.ts`, `tools.ts`, `http.ts`, `message.ts` (MIME walk, HTML to text, quote trim), `result-text.ts` (writer + parser, no imports), `token-file.ts` |
| `packages/dashboard/src/chat/gmail-account/`   | host side: `service.ts`, `oauth.ts`, `loopback.ts`, `mime.ts` (RFC 2822 build), `secrets.ts`, `settings.ts`, `drafts.ts`, `types.ts` (wire shapes)                                    |
| `packages/dashboard/src/api/handlers/gmail.ts` | the routes below                                                                                                                                                                      |
| `packages/dashboard/ui/src/lib/gmail-types.ts` | the page's copy of `types.ts`, pinned equal in `chat-store.test.ts`                                                                                                                   |
| `packages/desktop/src/google-client.ts`        | the bundled client file                                                                                                                                                               |
| `packages/desktop/src/main/broker.ts`          | `mlx-gmail` messages: `open` (only `https://accounts.google.com/o/oauth2/v2/auth`) and `focus`                                                                                        |

## API (wire shapes in `gmail-account/types.ts`)

`GmailState` is the reply of most routes and `gmail` of the Chat host state (pushed on every change, so the page
sees `connecting → connected` with no polling):

```ts
{
  status: 'unavailable' | 'not-connected' | 'connecting' | 'connected' | 'access-ended' | 'keychain-error';
  email: string | null; canRead: boolean; canSend: boolean; checkedAt: number | null;
  useInChat: boolean; useInWork: boolean;
  signIn: { purpose: 'connect' | 'allow-send'; authUrl: string; startedAt: number; expiresAt: number } | null;
  lastSignIn: { purpose; outcome: 'connected' | 'send-allowed' | 'refused' | 'blocked' | 'timed-out' | 'cancelled'
    | 'wrong-account' | 'keychain' | 'failed'; at: number } | null;
}
```

| Route                                                    | Body                                     | Reply                                        |
| -------------------------------------------------------- | ---------------------------------------- | -------------------------------------------- |
| `GET /api/gmail`                                         | none                                     | `GmailState`                                 |
| `POST /api/gmail/connect`                                | none                                     | `{authUrl, opened, gmail}`                   |
| `POST /api/gmail/connect/open` (Open again)              | none                                     | `{authUrl, opened, gmail}`                   |
| `POST /api/gmail/connect/cancel`                         | none                                     | `GmailState`                                 |
| `POST /api/gmail/allow-send` (asks `gmail.send` only)    | none                                     | `{authUrl, opened, gmail}`                   |
| `PUT /api/gmail/switches`                                | `{useInChat?, useInWork?}`, at least one | `GmailState`                                 |
| `POST /api/gmail/disconnect`                             | none                                     | `GmailState`                                 |
| `GET /api/gmail/conversations/:id/drafts`                | none                                     | `{drafts: {[toolCallId]: GmailDraftRecord}}` |
| `POST /api/gmail/conversations/:id/drafts/:call/send`    | `{to, cc?, subject, body, threadId?}`    | `{draft, gmail}`                             |
| `POST /api/gmail/conversations/:id/drafts/:call/discard` | none                                     | `{draft, gmail}`                             |

- `opened: false` means no desktop app (dev harness): the page opens `authUrl` itself. Copy link copies `authUrl`.
- `GmailDraftRecord`: `{state: 'sent', messageId, threadId, to, cc?, subject?, body?, at}` or
  `{state: 'discarded', at}`. A sent record keeps To, Cc, Subject and body exactly as the send route got them, so a
  reload shows what was sent, not the model's draft. The file of a conversation stays under 8 MiB: past it, the oldest
  sent records lose `cc`, `subject` and `body` (never their state and ids), and the card shows the model's draft for
  them. A reload reads the records with the drafts route. Gmail's "Open in Gmail" link:
  `https://mail.google.com/mail/u/0/#all/<messageId>`.
- A refused Send or Discard is an `ApiError` whose `reason` is a `GmailSendFailure` (`read-only`, `already-sent`,
  `discarded`, `sending`, `bad-address`, `not-connected`, `access-ended`, `keychain-unavailable`, `refused`,
  `rate-limited`, `unreachable`, `gmail-unavailable`) and whose message is a fixed sentence ("Not sent: {message}").
  Other routes: `connected` / `send-allowed` / `no-sign-in` / `sign-in-failed` (`E_CONFLICT` / `E_UNAVAILABLE`).
- Send replies in the thread (`threadId`, `In-Reply-To`, `References` from the thread's last message) when `threadId`
  names a thread Portato can read; else the mail goes out as a new one.

## Tool calls in the transcript

The tool entry's `name` is `use_tool` (Chat, and Work when tools are deferred) with
`input = {"variant":"UseTool","tool_name":"mlx_gmail__gmail_…","tool_input":{…}}`, or the direct name
`mlx_gmail__gmail_search` / `mlx_gmail__gmail_read` / `mlx_gmail__gmail_draft` with
`{"variant":"MCPTool","tool_name":…,"tool_input":{…}}` (read them like `parseWebCall` in `ui/src/lib/web-tools.ts`).

| Tool           | `tool_input`                           | `output` (parse with `parseGmailResultText`)                                                                                                                                                                                                                         |
| -------------- | -------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `gmail_search` | `{query, max?}` (max 1-25, default 10) | `GMAIL_SEARCH results=N` / `query: …`, then blocks `[n] thread=<id> id=<id>[ unread]`, `from:`, `to:`, `date:` (`YYYY-MM-DD HH:MM`), `subject:`, `snippet:`                                                                                                          |
| `gmail_read`   | `{threadId}`                           | `GMAIL_THREAD thread=<id> messages=N`, `subject:`, optional `note:` (cut), the untrusted-text note, then per message `--- message n of N id=<id>`, `from:`, `to:`, `cc:`, `date:`, `attachments:`, blank line, text. At most 24,000 characters, newest messages kept |
| `gmail_draft`  | `{to, cc?, subject, body, threadId?}`  | `GMAIL_DRAFT shown` + "The draft is shown to the user. Only the user can send it." The draft card renders from `tool_input`; the tool call id keys the draft record                                                                                                  |
| any            |                                        | `GMAIL_ERROR <code>` + a fixed sentence: `needs-token`, `no-access`, `rate-limited`, `offline`, `timeout`, `not-found`, `bad-request`, `gmail-error`                                                                                                                 |

There is no send tool. Reads and drafts need no click: Chat approves them like the web tools, and Work allows them
with no card for a session that has `mlx_gmail` (`workGmailAnswer` in `permissions.ts`).
