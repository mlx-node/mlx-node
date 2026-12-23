# Notifications

Portato tells the person three things: the agent needs them, the work ended, or [Personal](personal-agent.md) has a
message for them. The desktop app shows a system notification. The iPhone app gets a push.

```
CONTROL PANEL process                      MAIN
ChatService, images, downloads, Personal   notices.ts (the router)
  └─ notices/tracker.ts, personal.ts         ├─ system notification (Electron)
       show · withdraw · viewers             └─ remote/push.ts ──► push service ──► APNs ──► iPhone
       └──── `mlx-notice` message ──────────►     encrypted for one phone       cannot read it
```

## When

| Moment                                                         | Kind                                                  | Needs the person |
| -------------------------------------------------------------- | ----------------------------------------------------- | ---------------- |
| A request opens that the rules and the mode did not answer     | permission, question, plan, form, web, browser, login | yes              |
| A goal or a workflow run paused, and only the person can go on | stuck                                                 | yes              |
| The work of a conversation ended                               | done, mail (a draft waits), goal                      | no               |
| It ended with a problem                                        | failed                                                | no               |
| The last picture of the line is ready                          | picture, or failed when one of them failed            | no               |
| A model download ended or failed                               | download                                              | no               |
| Personal has a message                                         | tell                                                  | see below        |
| A turn of Personal's thread ended                              | done, failed                                          | no               |

Never: the person's own Stop or Deny, a subagent, a background command, a monitor event, a round of a goal, a schedule
that goes on, a title, a recap, a compaction, tips and news.

"The work ended" means that nothing follows by itself. After a turn's end the tracker waits `SETTLE_MS`, and then looks:
a queued message, a due wake, an active goal, a live workflow run or a live helper holds the notice back until its own
end. A wake that a monitor event or a live schedule started tells nothing at its end, and the notice before it stays: the
person may not have seen it yet.

- A pause is told only when the rest of the work has settled too.
- `failed` is also an agent that crashed while its work went on, and a run that a change of the engine stopped.
- A background command or a monitor holds no end back. A run of a schedule is told only when the schedule is gone at its
  end.
- Of several open requests, the next one is told once the one before it closes, so a Stop tells none.
- Pictures: one notice for the whole line. A Stop that empties the line tells nothing.
- Downloads: one notice for each model, a build with its draft, or all files of the picture models. One failed part makes
  it a failure. With one part cancelled, or with a file of a picture model still missing, the model tells nothing.

A subject has one notice at most. A later one takes its place, and the same thing is never told twice.

### Personal

Personal decides itself when a message is told: its quiet hours and its limit for a day are not of this page.

| Subject             | What                                                             | Needs the person                          | Buttons     | A click opens |
| ------------------- | ---------------------------------------------------------------- | ----------------------------------------- | ----------- | ------------- |
| `tell:<message id>` | one message                                                      | a reminder, a problem and a question: yes | Done, Later | its card      |
| `tell:held`         | the messages of a night, or more than two late reminders, as one | no                                        | none        | the page      |
| `personal`          | the end of a turn in the thread                                  | no                                        | none        | the page      |

- A tell follows the table of the next section, with its own setting in place of the two switches. `MIN_WORK_MS` does not
  count for it.
- A tell that comes while the page of Personal is in front shows nothing here: the page marks its card as read, and that
  ends it. The card can be covered, scrolled away or without anybody, so a tell that is still unread when the window
  leaves the page or loses the focus, or when the person is `away`, comes then, once.
- A tell that the system did not show comes again when the window gets or loses the focus or goes to another page, or
  when the screen unlocks. The poll never tries it again.
- While a paired device has Personal open, this computer shows no tell, but every phone that wants tells gets it at
  once. The page on the phone can be covered, scrolled up or without anybody for two minutes, so the app there decides
  whether it shows the notification. For the end of a turn the table counts as for any work.
- It waits until it is over: read, Done, Later or answered, on any device. Then it leaves every device, the phones too,
  also when it needs nobody. `tell:held` ends with the first of its messages.
- It waits on Personal's page, so it stays when the Control Panel process ends, and the next process can still end it. When
  the app quits, it leaves this computer and stays on the phones.
- Done and Later are there on macOS and Windows. A press takes the notification away and goes to the Control Panel, which
  starts for it when it does not run. When none took it within 60 s, the notification comes back.

## Where

The router decides. `looking`: the window is on this computer's own app, visible and focused, the subject is open in it,
and the computer is in use. `away`: the screen is locked, or nobody touched the computer for `AWAY_IDLE_MS`. The first row
that fits counts, but a conversation that a paired device leads is told to the phone also while it is open here.

| Case                                       | This computer                                                 | A phone with notifications on                           |
| ------------------------------------------ | ------------------------------------------------------------- | ------------------------------------------------------- |
| The subject is open on a paired device     | nothing                                                       | nothing, but a tell now                                 |
| `looking`                                  | nothing                                                       | only a request, once `away`                             |
| A request, the computer in use             | now                                                           | after `PHONE_AFTER_MS`, or once `away`                  |
| A request, `away`                          | now                                                           | now                                                     |
| An end, the computer in use                | now, if the work took `MIN_WORK_MS`, failed, or is a download | once `away`, within `END_FRESH_MS`, if nobody opened it |
| An end, `away`                             | now                                                           | now                                                     |
| The conversation is led by a paired device | a request only                                                | now                                                     |

| Constant         | Value  | Why                                                                           |
| ---------------- | ------ | ----------------------------------------------------------------------------- |
| `SETTLE_MS`      | 500 ms | The next queued message or wake starts in this time                           |
| `MIN_WORK_MS`    | 10 s   | A short answer comes while the person still remembers the app                 |
| `AWAY_IDLE_MS`   | 2 min  | Nobody reads an approval without a touch of the mouse for so long             |
| `PHONE_AFTER_MS` | 3 min  | The person at the desk answers there first                                    |
| `END_FRESH_MS`   | 10 min | A person who left long after the answer was ready saw it, or does not need it |

A conversation is open where a screen reads its stream, on the phone also under the sidebar or the Settings: they
are short, and the person goes back to it. The pictures are open on the Images page: their stream is there on
every page, for the sidebar, so MAIN reads the route of the window. Every page shows the downloads. The messages of
Personal are open on its page, `/personal`, and on a phone that shows the thread.

A notice goes away when the request is answered or cancelled, when the person goes on with the conversation, and when they
open the subject on any device. A request that the person only looked at still waits: its notification here goes
away, the phone keeps its push until the answer, and once no device shows the request, the table counts again. A request
whose place an end took is taken back from each phone that does not get the end.

## What it says

The title is the conversation's title. The body is fixed words, at most with the name of a site or a server. It never
has a command, a path, an email address or words of the answer. Besides the title, the lock screen shows nothing
private, and an approval always needs a look at the card.

A tell is the one exception: its title is the title of the job, or "Brief", and its body is the text without Markdown,
for a brief its points; a question stands at the end. Each device can show fixed words in place of both. The title is
then "Personal", because a title can say what a job is about. The body is "A reminder is due", "A question for you" or
"Something for you". A message without words of its own, such as a reminder that is on time, has the same body under its own title. Both travel in the notice, and the router and the sender pick one for each device. A notice of
several messages at once, such as those of a night, always has fixed words: "4 new messages".

## Settings

| Setting (desktop: Settings › Notifications) | Default                     |
| ------------------------------------------- | --------------------------- |
| When Portato needs you                      | on                          |
| When work is finished                       | on                          |
| Messages of Personal                        | with their words            |
| Sound                                       | Only when Portato needs you |

The system can refuse the notifications whatever the settings say. macOS asks the person once: when they turn Personal on,
at the start when Personal is on already, else with the first notification. Electron cannot read the answer, so MAIN goes
by what became of the last notification (`notice-block.ts`). While the system refuses them, Settings › Notifications has a
row and the Personal page a line that can be closed, both with a button that opens the system's own settings. When the
person comes back to the window, MAIN tries one silent notification, "Notifications are on", and the row and the line go
once it came up.

The settings are for this computer: MAIN keeps them in `settings.json`, and a paired device cannot change them. Messages of
Personal come with their words, without them (fixed words) or not at all (`tells`: `words`, `fixed`, `off`). Each phone has its own
switches, which it sends with its push registration.

## The phone

iOS stops an app soon after the person leaves it, and no background mode of iOS waits for a remote computer. So a phone
gets a push from Apple (APNs). Only a server that has Portato's APNs key can send one: the push service, two routes of
the website's Worker.

```
TURN ON                                                SEND
phone ── APNs token ──► portato.si/push/register       computer ── address + sealed words ──► /push/send
phone ◄─ push address ──     (keeps no token)                                                    │ opens the address
phone ── address + key + switches ──► computer                                                   ▼
         PUT /remote/push, pinned TLS                  phone ◄── APNs ◄── generic words + sealed words
                                                       └─ PortatoNotify opens them with the key
```

| Who          | What it sees                                                                           |
| ------------ | -------------------------------------------------------------------------------------- |
| The computer | everything; it keeps an address and a key for each phone                               |
| The service  | the APNs token (only while it handles a call), the time, the IP, request or end, a tag |
| Apple        | the same, and the generic words                                                        |

The service keeps no token, no IP address and no words. It chooses the visible words itself, so nobody can send a text of
their own through it. Its database has the random ids of the addresses that ended, and the counts of this hour under
keyed hashes.

### Service

All bodies are JSON of at most 8 KiB with `v: 1` and exactly these fields. All text in base64 is base64url without `=`.
`expiresAt` is in milliseconds since 1970.

| Call                    | Body                                                           | Answer                              |
| ----------------------- | -------------------------------------------------------------- | ----------------------------------- |
| `POST /push/register`   | `token` (hex), `environment` (`production` \| `sandbox`)       | `{address, expiresAt}`              |
| `DELETE /push/register` | `address`                                                      | `{ok: true}`, also for an ended one |
| `POST /push/send`       | `address`, `op` (`show` \| `clear`), `urgent`, `tag`, `sealed` | `{ok: true}`                        |

| Status | `error`              | Why                                                                    | The computer                                |
| ------ | -------------------- | ---------------------------------------------------------------------- | ------------------------------------------- |
| 400    | `bad_request`        | a field is missing, unknown or over its limit                          | drops the push                              |
| 405    | `method_not_allowed` | another method                                                         | drops the push                              |
| 410    | `gone`               | see below                                                              | drops the push and the phone's registration |
| 429    | `too_many`           | over a limit of the table below, or APNs says so                       | drops the push                              |
| 502    | `apns`               | APNs gave no answer in 8 s, or refused for another reason              | tries again after 2 s and 10 s              |
| 503    | `unavailable`        | a key for the address's environment is missing, or the database failed | the same                                    |

- Limits: `token` has 64 to 512 hex digits, `tag` exactly 32 characters, `sealed` at most 3,000. The largest payload is
  then 3,156 bytes, under Apple's 4,096.
- Limits in a clock hour, counted in the database, so for all isolates together:

  | What                  | For each                                                       | Limit |
  | --------------------- | -------------------------------------------------------------- | ----- |
  | `POST /push/send`     | phone, over all its addresses. A `clear` and a failed call too | 120   |
  | `POST /push/register` | IPv4 address, or the first 64 bits of an IPv6 address          | 60    |

  Anyone who knows the token of a phone can make addresses for it, so a limit for each address would stop nobody. The id
  of a count is an HMAC, under a key of its own from `PUSH_SEAL_KEY`, of the hour and the token or the IP address.
  These limits are for pushes and addresses. A flood of calls still reaches the database, and only Cloudflare in front of
  the Worker can stop one.

- An address for which APNs says `gone` ends, so a made-up token costs APNs one call for each address. Calls that come
  before that end is written ask APNs too, up to the limit of the phone.
- Both `POST` routes remove the old rows, at most once an hour in each isolate: the counts of past hours, and the ended
  addresses after 90 days.
- An address is `p1.` + AES-256-GCM of `{id, token, environment, expiresAt}` with the service's own key. It lives 90
  days. The phone makes a new one for each computer, after 7 days, when its token changes, after a new pairing, and when the
  computer lost its registration.
- `gone`: the address ended, expired or is not readable, or APNs says `Unregistered`, `BadDeviceToken`,
  `DeviceTokenNotForTopic` or `ExpiredToken`.
- A missing key answers before the address is judged, so a service without its keys ends no registration.
- Secrets: `APNS_KEY_P8`, `APNS_KEY_ID`, `APNS_TEAM_ID`, `PUSH_SEAL_KEY` (32 bytes in base64), and for builds from Xcode
  `APNS_SANDBOX_KEY_P8` and `APNS_SANDBOX_KEY_ID`.
- APNs takes HTTP/2 only. The local dev server cannot speak it, so only the deployed Worker reaches APNs.
- To check a deployed service, register a made-up token of 64 hex digits and send to its address: 410 means that APNs took
  the key and did not know the token. 502 means that APNs was not reached or refused the key.

| APNs field         | request (`urgent`)                  | end                                             | `clear`                                  |
| ------------------ | ----------------------------------- | ----------------------------------------------- | ---------------------------------------- |
| title, body        | Portato, "Your computer needs you." | Portato, "Your computer has something for you." | Portato, "This no longer waits for you." |
| interruption level | `time-sensitive`                    | `active`                                        | `passive`                                |
| sound              | default                             | none                                            | none                                     |
| `apns-expiration`  | 12 h                                | 24 h                                            | 1 h                                      |
| also               |                                     |                                                 | `content-available: 1`                   |

All have `apns-push-type: alert`, `apns-priority: 10`, `apns-collapse-id: <tag>`, `mutable-content: 1`, the topic
`ai.mlxnode.ios`, and the sealed words in the field `p`.

### Sealed words

- The key has 32 random bytes. The phone makes one for each computer. It is not the pairing token.
- `tag` = the first 24 bytes of HMAC-SHA256(key, `portato-push-subject:` + subject). It is the collapse id, so a subject
  has one notification on the phone.
- The words are JSON, filled with spaces to a multiple of 1,024 bytes and at most 2,048, so that the length says little.
- `sealed` = nonce (12 random bytes) + AES-256-GCM ciphertext + tag (16 bytes), with the additional data
  `portato-push-1:` + host id.
- `show` has `v, op, id, subject, kind, mode, needsPerson, title, body, host, at`. `clear` has `v, op, id, subject, host`.
- `fixtures/push/vector.json` has one sealed example. The computer's test and the phone's test both read it.

`PortatoNotify`, the notification service extension, tries the key of each paired computer. It shows the title and the
body, and the computer's name when the phone has more than one computer. With no key that fits, or before the first unlock
after a restart, the generic words stay.

### Registration at the computer

- `GET /remote/ping` has `push`: whether the computer has a registration of this phone. No field: the computer's Portato
  is older and cannot send pushes.
- The ping also has `tells: true`: the computer takes `tells` in a registration. A phone sends it only to such a computer,
  because an older one refuses a field that it does not know.
- `PUT /remote/push` with `{v: 1, address, key, needsPerson, finished, tells}` and the phone's token: Full control only.
  `tells` is `words`, `fixed` or `off`, and a phone that knows Personal always sends it, also `off`. Without it, the app is
  from before Personal: it gets no message of Personal and no end of a turn there, since it cannot open the page. The call can answer 403
  `sharing_disabled`, `control_required` or `mobile_only`, and 503 `keychain_unavailable`: the computer keeps the
  registration sealed in the device's record, and never in plain text.
- `DELETE /remote/push` ends it. Forget, Revoke, a new pairing of the same phone and the answer `gone` end it too.
- While the computer shares nothing, it sends nothing, not even a `clear`.
- The switches count at each try, so a notice that waits does not leave after its switch went off.
- The phone's Settings name a computer that answered `keychain_unavailable`, and one that is away and still has the
  earlier switches. With both switches off and no messages of Personal its address at the service ends at once.
- The phone compares its own switches with `push` at each connection and corrects the computer. `push` does not tell the
  switches themselves, so the phone remembers which ones the computer took. When the computer is
  away, the phone ends the address at the service, so a forgotten computer reaches it no more.

### Taking a push back

A request that was answered elsewhere gets a `clear`: the notification becomes a quiet "This no longer waits for you."
and iOS wakes the app to remove it. iOS allows only a few such wakes an hour, and none after the person closed the app in
the app switcher or turned off Background App Refresh, so the app also cleans up when it opens. It removes what no key
opens, what its computer no longer waits for, and the notification of the subject that the person opens there.
An end is not taken back. A message of Personal is, once it is over, also when it needs nobody. The phone keeps one for as
long as its id is in the computer's list of unread messages.

When the app quits, its open requests end too. The computer sends those last `clear` calls once each, for at most
`PUSH_QUIT_LIMIT_MS` (3 s).

### A request with nobody at the computer

Without a window or a phone on the host stream for 60 seconds, the host denies open requests. A phone whose registration
has `needsPerson` on counts as somebody who can answer, so its requests stay open.

## Testing

`vp run dev:remote-host --push` runs a host with a scripted agent and a fake push service. "Pushes in the Simulator" in
[ios-app.md](ios-app.md) tells how to see its pushes, and what only a real iPhone and APNs can show.
