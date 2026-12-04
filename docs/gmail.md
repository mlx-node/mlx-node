# Gmail in Portato

The local model searches, reads and drafts mail; only the person sends. Mail and tokens go only between this Mac and
Google (`accounts.google.com` in the system browser, `oauth2.googleapis.com`, `gmail.googleapis.com`). There is no
Portato server.

## Flow

```
Connect (page) ─▶ POST /api/gmail/connect
                  │ PKCE S256 + state, one-time listener on 127.0.0.1:<random>/callback
                  │ MAIN opens the system browser (mlx-gmail open) ── or the page does, when opened:false
                  ▼
Google consent (gmail.readonly + gmail.send, offline, prompt=consent, include_granted_scopes)
                  │ browser ─▶ http://127.0.0.1:<port>/callback?code&state
                  ▼
token exchange ─▶ profile (email) ─▶ Keychain (mlx-node / gmail = refresh token)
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
- The refresh token is only in the Keychain and in memory. Every token (current and replaced) and the client secret
  are redaction needles for everything sent to the page and for Export for debug.
- Disconnect: revoke at `oauth2.googleapis.com/revoke`, delete the Keychain item, the token file and the settings.
  Conversations keep the mail they show.
- Work: the agent's shell can read the token file (one-hour token). The Work rules tell the model not to.

## The Google client ID and secret

Never committed. The app reads two env vars, `PORTATO_GOOGLE_CLIENT_ID` and `PORTATO_GOOGLE_CLIENT_SECRET`. With
either missing, Gmail reads as `unavailable` and nothing else changes.

- Dev: set both in the shell that starts the app (or the dev harness); the Control Panel inherits them.
- Packaged build: `packages/desktop/scripts/package.ts` writes `Contents/Resources/google-oauth.json` from the same two
  vars of the build, before signing; MAIN reads that file and hands the two values to the Control Panel as the same
  vars. A build without them (local `package`, PR CI) ships without the file.
- Release CI: the `desktop-release` environment holds both secrets; only the macOS "Package and sign" step of
  `.github/workflows/desktop-release.yml` gets them.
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
- `GmailDraftRecord`: `{state: 'sent', messageId, threadId, to, at}` or `{state: 'discarded', at}`. A reload reads them
  with the drafts route. Gmail's "Open in Gmail" link: `https://mail.google.com/mail/u/0/#all/<messageId>`.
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
