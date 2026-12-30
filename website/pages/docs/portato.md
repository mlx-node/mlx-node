---
title: 'Portato guide'
description: 'Install Portato, pick a model, and learn Chat, Work and the Control Panel.'
---

## Install {#install}

**macOS.** You need Apple Silicon and macOS 26.2 or newer. Download the DMG from the [latest release](https://github.com/mlx-node/mlx-node/releases/latest), open it and drag Portato to Applications. The build is signed and notarized.

**Windows.** A preview build for Windows 11 (24H2 or newer) on ARM64 with an NVIDIA RTX Spark GPU is in the [Microsoft Store](https://apps.microsoft.com/detail/9NR38V5FCX2N). The same release page also has a setup program, which installs for the current user. Both bring their own CUDA libraries. You need an NVIDIA driver of version R615 or newer. The build is for inference only.

**Linux.** A preview build for NVIDIA DGX Spark (Linux arm64, DGX OS based on Ubuntu 24.04) is on the same release page as a `.deb` file. Install it with `apt`:

```bash
sudo apt install ./Portato-<version>-linux-arm64.deb
```

It uses the CUDA 13 and cuDNN 9 libraries of the system, which DGX OS ships. The build is for inference only.

## First run

Open Portato. The first screen asks you to pick a model and downloads it. The list is the same as in the CLI: Qwen4-35B-A3B on machines with 32 GiB of RAM or more, Inkling-2-Mini, Qwen3.8-27B and, on machines with 96 GiB of RAM or more, Qwen3.8-Flash-Next and Hy4.1-flash. Qwen4-35B-A3B is the default where it is offered, and Inkling-2-Mini elsewhere. When the download ends you can start a chat.

Already have model files on disk? **Models**, then **Locate**, reuses them without a new download.

Once a model is installed, the engine starts by itself when the app launches. Start and stop it on the **Engine** page.

## Chat

Chat talks to a local model. It has no shell and no file access. It sees what you attach, web results when you turn on a provider, mail if you connect Gmail, and the web pages it opens in its browser tab.

- Attach text files, pictures and PDFs of up to 20 pages with ⌘U, paste or drop. Pictures and PDFs need a model that takes images.
- Code in an answer is colored by language.
- Pick the thinking level (Off, Low, Medium, High) in the model picker, for models that have one.
- Set how long one answer can be, in Chat and in Work, with **Max output tokens** under **Settings › Coding › Answers**, or in **Settings** in Portato on your iPhone (65,536 by default, thinking not counted). The model's context window still limits an answer.
- Click the context ring in the composer and set **Auto-compact at** to choose when a conversation is summarized. **Auto** is 85% of the model's window. A lower limit keeps replies fast. Each model has its own limit, shared by all its quants and conversations.
- Web search is off until you choose a provider under **Web Search** (DuckDuckGo needs no key; other providers use your own key).
- Chat can open, click, type and read web pages in an isolated browser tab in **Peek** while you watch.

## Work {#work}

Work runs the same agent in a folder you choose. There it can read and edit files, run commands and use your MCP servers. If you do not pick a folder, Work makes a new one under `~/Portato`.

- The agent can propose a plan first. You approve it or send feedback.
- Each edit is shown as a diff.
- You can queue messages while an answer is running.
- Web search uses the same provider as Chat; API keys stay out of the shell.
- Work can open your `localhost` dev server or web pages in **Peek** to test UI changes while you watch.

## Peek and browser use

**Peek** (`⌥⌘B` on macOS, `Ctrl+Alt+B` on Linux and Windows) is a side pane beside your conversation for links, `localhost` dev servers, HTML and SVG code-block previews, and agent browser tabs.

- **Links:** choose whether a plain click opens links in Peek or your default browser under **Settings › Appearance › Links**. `⇧`-click always peeks; `⌘`-click (`Ctrl`-click on Linux and Windows) always opens your default browser.
- **Agent browser tabs:** in both Chat and Work, the agent can open, click, type, press keys, scroll, go back, read text and (with a vision model) take screenshots in a tab while you watch. The bar under the toolbar lets you **Take over** (use the page while the agent waits), **Hand back** (the agent continues from the current page) or **Stop** (end browsing for this turn).
- **Isolation:** each conversation's agent tab runs in its own in-memory browser session, cleared when the tab closes or the conversation is deleted. File uploads and downloads are blocked, page OK/Cancel dialogs are always answered Cancel, and `browser_open` only opens HTTPS URLs you wrote, search results listed, or links read from a page (plus `http://localhost:<port>` dev servers in Work).

## Integrations

Connect optional apps under **Settings › Integrations**. Each integration talks directly from your computer, with no Portato server between.

- **Gmail:** connect up to 5 Google accounts directly with Google (OAuth with PKCE). Toggle **Use in Chat** and **Use in Work** per account. The model can search, read and draft mail, while only you can send a draft (with a 5-second Undo). **Ask before web search** (on by default) gates every web search, page read, `browser_open` and `browser_type` after a mail read, in every permission mode including Bypass.
- **1Password:** connect the 1Password desktop app (turn on **Integrate with 1Password SDKs** in 1Password › Settings › Developer) and choose which logins appear in your **Password book**. Passwords stay in 1Password and never reach the model. **Sign in from Peek** (`⌥⌘L` / `Ctrl+Alt+L`) fills logins and one-time codes into Peek tabs you opened, and can save new logins or generate strong passwords. **Agents can ask to sign in** (off by default) lets Chat and Work ask to fill a Password book login into a sign-in form you opened in Peek — never into an agent browser tab — with your approval on every fill. You can also link web search API keys and remote server tokens from 1Password.

## Permission modes

A card shows the exact command, file or tool input and waits until you deny or allow it. Reading, listing and searching files never shows a card, in any mode. In a browser tab, reading, scrolling and going back run without a card; the first click, typing or key on a site in a turn asks once (Bypass skips that first-act card). After a conversation reads Gmail with **Ask before web search** on, every web search, page fetch, `browser_open` and `browser_type` waits for your approval in Chat and Work, even in Bypass.

<!-- caption: What shows a card in each permission mode -->

| Mode   | A card waits for you                                                                                                                              | Runs without a card                                                                                                                                                                                   |
| ------ | ------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ask    | Each shell command, plan, and first browser click/type/key on a site per turn. File edits, MCP tool calls and other requests unless covered       | Reading, listing and searching files; browser reads/scroll/back. Edits after **Allow all edits in this conversation**. Tools with **Always allow**. Calls an allow rule covers, yours or the folder's |
| Auto   | Everything else, such as MCP tool calls, first browser click/type/key on a site per turn, edits outside the folder and `/tmp`, unchecked commands | Commands the app knows, written plainly, and edits that land inside the folder or in `/tmp`, up to 100 per answer; browser reads/scroll/back                                                          |
| Bypass | A plan, and (after a Gmail read with **Ask before web search** on) every web search, page fetch, `browser_open` and `browser_type`                | Every other request, anywhere                                                                                                                                                                         |

A new conversation starts in Ask by default, unless you choose another default in **Settings › Coding**. Moving up a mode asks you to confirm. Per-conversation changes return to your default when the Control Panel restarts. On a Mac, Auto also covers `/tmp`, and the confirm before Auto names it.

### What Ask does not cover

- An edit card offers **Allow all edits in this conversation**. After that, edits in the conversation run without a card, also outside the folder.
- An MCP tool card, and the card of another request, offers **Always allow**. The agent saves that grant in `~/.mlx-agent` for the folder's project (its git repository, or the folder when it has none). After it, that tool runs without a card in Work conversations there. A shell command card offers **Always allow this command** as well, but in Work that command still gets its card.
- Allow rules also let a file edit or tool call run without a card. The agent reads them from `~/.mlx-agent/config.toml` and `~/.claude/settings.json`, and from the folder's own `.mlx-agent/config.toml` and `.claude/settings.json` up to its git root, so a folder you did not write can carry them. A `defaultMode` of `acceptEdits` there allows every edit except to protected paths (such as `.git/hooks` and `.ssh` folders), and `bypassPermissions` every call. A shell command still gets its card.
- The card before a shell command comes from a hook Portato adds to the agent. If your agent settings allow only managed hooks, or the hook fails to run, the agent's own short list of commands (such as `ls`, `cat`, `grep` and read-only `git`), and every command an allow rule or saved grant covers, run without a card.
- A command you allow runs as you, with your files and keys. Work is not a sandbox.

## The status icon

| Item                     | What it does                                                 |
| ------------------------ | ------------------------------------------------------------ |
| Status line              | Shows whether inference is stopped, starting or running      |
| Open Control Panel       | Opens the window                                             |
| Copy Claude Code Command | Copies a command that points Claude Code at the local engine |
| Copy Codex Command       | The same for Codex                                           |
| Show in Dock             | macOS only. Off by default                                   |

Portato also has this small icon in the menu bar of macOS or in the system tray. The table lists its menu.

## iPhone {#iphone}

Portato for iPhone uses the Portato on your computer: its Chat, its Work with your folders, and its engine. No model runs on the phone. The app is a beta for iOS 26. It is not on the App Store yet: [install it with TestFlight](https://testflight.apple.com/join/1NSyRSWV), Apple's free app for betas. You can also [build it with Xcode](https://github.com/mlx-node/mlx-node/blob/main/docs/ios-app.md#build-and-try-it).

1. On the computer, open **Settings › Remote** and pick a **Sharing mode**.
2. On the phone, open Portato and tap **Pair** beside the computer. Both must be on the same network.
3. On the computer, click **Approve**. The dialog shows a PIN and a verification code for 2 minutes.
4. On the phone, check that the verification code is the same. Then type the PIN and tap **Pair**.

### What you can do from the phone

| Page   | Actions                                                                                                   |
| ------ | --------------------------------------------------------------------------------------------------------- |
| Chat   | Pick a model, attach photos and files, read the answer as it comes in, stop it                            |
| Work   | Pick a folder and a branch, allow or deny a command or an edit, see the diffs, stop an agent or a command |
| Engine | See the speed, the lanes and the memory, start or stop the engine                                         |

A phone always gets Full control of the computer it pairs with, so approve only your own phone. You can revoke it on the computer at any time. The connection, the PIN and the relay through your own Cloudflare account work as for [Remote](#remote-security).

## Notifications {#notifications}

Portato notifies you in two cases.

<!-- caption: When Portato notifies you -->

| Case              | Examples                                                                                           |
| ----------------- | -------------------------------------------------------------------------------------------------- |
| Portato needs you | A command or an edit waits for your approval, the agent has a question or a plan, or a goal paused |
| Work is finished  | An answer, a goal, a picture or a model download is ready, or it failed                            |

It stays quiet about what you already look at, and when you stop the work yourself. A notification names the conversation and says in a few words what happened. It never shows a command, a path or words of the answer.

**On the computer.** Notifications are on. Turn each case on or off in **Settings › Notifications**, and pick when there is a **Sound**. A click on a notification opens the conversation.

**On the iPhone.** Notifications are off until you turn them on in **Settings** in Portato on your iPhone. The phone has its own two switches for the same cases. It gets a notification:

- at once, when your computer is locked or nobody touched it for 2 minutes
- after 3 minutes, when Portato needs you and you do not answer at the computer
- at once, for a conversation that you lead from the phone

Your computer must be on and online. It sends each notification, encrypted for your phone, through Portato's push service and Apple. Neither can read the words. The [privacy policy](/privacy#notifications) tells what they see.

## Remote {#remote}

Your laptop can use the engine of a bigger device, or its whole Portato. Remote works between Macs, RTX Spark and DGX Spark, in any mix. Portato names each one by its kind; any other computer shows as a device. Both devices must be on the same network, or reachable by address. Away from home, they can also meet through your own Cloudflare account.

1. On the device that shares, open **Settings › Remote**. Under **Sharing mode**, pick **Engine only** or **Full control**.
2. On your other device, open **Settings › Remote** and click **Pair** beside the device under **Nearby devices**. For a device that is not listed, for example over Tailscale, click **Pair with an address**, type its address and port (8443 unless you changed it), and click **Send request**.
3. On the device that shares, a dialog asks to pair, on any page. With Full control sharing, pick the access for the new device: **Full control** or **Engine only**. Click **Approve**. The dialog shows a PIN and a verification code for 2 minutes.
4. On your other device, type the PIN and the verification code. Pairing starts when both are complete. If the verification code does not match the one on the device that shares, do not pair.
5. Pick **Use its engine** to run models on the paired device, or **Control** and the device's name to use its whole Portato (Full control only), and click **Connect**. Later, click the host pill in the title bar and pick **Engine**, **Control**, or **This Mac** (**This RTX Spark**, **This DGX Spark**) to go back. If the engine of the other device is off, click **Start engine and connect**. To download a model to the other device, open **Models** while you use its engine, and pick the device's name at the top.

To pair without a request, for example when the other device cannot reach this one first: on the device that shares, click **Show a PIN instead** under **Pair a device**, then **Copy pairing code**. On your other device, click **Pair with an address**, then **Paste a pairing code**, paste it and click **Pair**. The pairing code holds the address, the access and the PIN, so send it to your other device only in a private way, for example with AirDrop.

macOS asks once to let Portato find devices on your local network (Local Network permission). In a Remote control session the host's Remote settings and Gmail sign-in can be changed only on the host.

### Away from home (Cloudflare) {#remote-cloudflare}

Portato can reach the device that shares from anywhere through a small relay in your own free Cloudflare account. You need no domain and no other app.

1. On the device that shares, open **Settings › Remote**. Under **Reach this Mac from anywhere** (**this RTX Spark**, **this DGX Spark**), click **Set up** beside **Cloudflare**.
2. Your browser opens Cloudflare. Sign in, pick the account and allow access, then go back to Portato. If your sign-in reaches more than one account, the row asks which one gets the relay. The row reads **Ready** when the relay works. A new address can take a few minutes the first time.
3. Pair your other devices as usual. Paired devices learn the relay when they next connect, and use it on their own when they are away from your network. Their saved host then reads **Connected through Cloudflare**.

To pair a device that is already away, click **Copy address** on the device that shares, and send the address only in a private way: it holds the relay's access key. On the other device, click **Pair with an address**, paste it in **Address** and click **Send request**. On the device that shares, the pair request shows an address like **203.0.113.7 through Cloudflare**.

On your network, paired devices connect directly and skip Cloudflare. Away from home, Cloudflare carries only the TLS 1.3 connection that Portato already encrypts end to end between the two devices, with a post-quantum key exchange, so Cloudflare cannot read it. It sees the IP addresses of both devices, when they connect and how many bytes pass. No Portato server is between them. If Cloudflare's free daily limit is used up, the row says when it resets (00:00 UTC). **Details**, then **Turn off**, deletes the relay from your Cloudflare account. Paired devices can still connect on your network.

### Two modes

| Mode         | What a paired device can do                                                                                                                                                                                                                                                                                                |
| ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Engine only  | Use this device's engine, start and stop it, and download models to this device. Chat and Work on the paired device run on it, and Work edits files on the paired device. Its Engine and Overview pages show this device's live speed, turns and history. It cannot see this device's chats or files, or delete its models |
| Full control | All of the above, and use this device's Chat, Work and Control Panel, with this device's folders                                                                                                                                                                                                                           |

Sharing is off until you pick a mode. The title bar pill reads **This Mac · Sharing** (**This RTX Spark · Sharing**, **This DGX Spark · Sharing**) while this device shares, and **Studio · Engine** or **Studio · Remote** while you use a device named Studio.

### Security {#remote-security}

| What              | How                                                                                                                                                                                                                                                     |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Connection        | TLS 1.3 with the post-quantum X25519MLKEM768 key exchange on both sides. A connection that cannot use it fails and is not downgraded                                                                                                                    |
| Host identity     | An ML-DSA-65 key, bound to the host's certificate. Your device pins that certificate (SHA-256) when you pair                                                                                                                                            |
| PIN               | 6 digits. It lasts 2 minutes, works once, and locks after 5 wrong tries                                                                                                                                                                                 |
| Over the network  | Pairing sends a proof made from the PIN and bound to the host's certificate, not the PIN. A pairing code holds the PIN: share it only in a private way                                                                                                  |
| Verification code | 8 characters (`XXXX-XXXX`) shown on the host. You type it on your device, which checks that it paired the right host                                                                                                                                    |
| Access            | Each paired device gets its own token. **Revoke** on the host ends it, and that device must pair again                                                                                                                                                  |
| Cloudflare        | Optional. The relay runs in your own Cloudflare account and passes the encrypted connection through. It turns away a connection without its access key before it reaches your device. Cloudflare sees IP addresses, timing and byte counts, not content |

### mlx serve servers

**Add mlx serve** takes a name, a server URL and an optional bearer token, and lets you use that server's engine. This link is plain HTTP or HTTPS as you give it, not the post-quantum gateway.

## Keyboard (macOS) {#keyboard}

| Keys     | Action                               |
| -------- | ------------------------------------ |
| ⌘1 to ⌘9 | Jump to the first nine sidebar pages |
| ⌘K       | Open the command palette             |
| ⌘⇧O      | New conversation                     |
| ⌘⇧M      | Switch between Chat and Work         |
| ⌘U       | Attach files                         |
| ⌥⌘B      | Show or hide Peek                    |
| ⌥⌘L      | Open the 1Password key menu in Peek  |
| ⌘,       | Settings                             |

## Where things live

| What                       | Where                                                                                                                         |
| -------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Models                     | `~/.mlx-node/models`, shared with the CLI                                                                                     |
| The `mlx` command          | `~/.mlx-node/bin/mlx`, created at launch. The app does not overwrite another command there and does not edit your shell files |
| Sessions                   | Read from `~/.mlx-agent` and `~/.mlx-node/chat/chat-agent`                                                                    |
| Traces, metrics and caches | Under `~/.mlx-node`                                                                                                           |

## Updates

The Mac app checks for a new version at launch and every 6 hours and downloads it in the background. Choose **Restart to Update** in the menu when you are ready.

The Linux build checks on the same schedule but installs nothing. When a new version is out, the menu shows a **Download Portato** item with the version number, which opens the release page. Install the new `.deb` over the old one with the same `apt` command.

On Windows, the Microsoft Store updates the copy that you installed from it. The setup program does not check for updates: download and run the new one.

The agent has its own update items in the same menu.

## Go deeper

- [How Portato updates, on GitHub](https://github.com/mlx-node/mlx-node/blob/main/packages/desktop/README.md#updates)
