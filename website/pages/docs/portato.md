---
title: 'Portato guide'
description: 'Install Portato, pick a model, and learn Chat, Work and the Control Panel.'
---

## Install {#install}

**macOS.** You need Apple Silicon and macOS 26.2 or newer. Download the DMG from the [latest release](https://github.com/mlx-node/mlx-node/releases/latest), open it and drag Portato to Applications. The build is signed and notarized.

**Windows.** A preview build for Windows 11 on ARM64 with an NVIDIA RTX Spark GPU is on the same release page. Run the setup program. It installs for the current user and brings its own CUDA libraries. You need an NVIDIA driver of version R615 or newer. The build is for inference only.

**Linux.** A preview build for NVIDIA DGX Spark (Linux arm64, DGX OS based on Ubuntu 24.04) is on the same release page as a `.deb` file. Install it with `apt`:

```bash
sudo apt install ./Portato-<version>-linux-arm64.deb
```

It uses the CUDA 13 and cuDNN 9 libraries of the system, which DGX OS ships. The build is for inference only.

## First run

Portato lives in the menu bar. Choose **Open Control Panel** to see its window.

The first screen asks you to pick a model and downloads it. The list is the same as in the CLI: Qwen3.8-27B, Inkling-2-Mini and, on machines with 96 GiB of RAM or more, Qwen3.8-Flash-Next and Hy4-flash. When the download ends you can start a chat.

Already have model files on disk? **Models**, then **Locate**, reuses them without a new download.

Once a model is installed, the engine starts by itself when the app launches.

## Chat

Chat talks to a local model. It has no shell and no file access. It sees only what you attach.

- Attach text files, pictures and PDFs of up to 20 pages with ⌘U, paste or drop. Pictures and PDFs need a model that takes images.
- Code in an answer is colored by language.
- Pick the thinking level (Off, Low, Medium, High) in the model picker, for models that have one.
- Web search is off until you choose a provider under **Web Search** and enter your own key.

## Work {#work}

Work runs the same agent in a folder you choose. There it can read and edit files, run commands and use your MCP servers. If you do not pick a folder, Work makes a new one under `~/Portato`.

- The agent can propose a plan first. You approve it or send feedback.
- Each edit is shown as a diff.
- You can queue messages while an answer is running.

## Permission modes

A card shows the exact command, file or tool input and waits until you deny or allow it. Reading, listing and searching files never shows a card, in any mode.

<!-- caption: What shows a card in each permission mode -->

| Mode   | A card waits for you                                                                                                  | Runs without a card                                                                                                                                                                                 |
| ------ | --------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ask    | Each shell command and plan. File edits, MCP tool calls and other requests, except the ones under Runs without a card | Reading, listing and searching files. Edits, once you chose **Allow all edits in this conversation**. A tool you chose **Always allow** for. Calls that an allow rule allows, yours or the folder's |
| Auto   | Everything else, such as MCP tool calls, edits outside the folder and `/tmp`, and commands the app cannot check       | Commands the app knows, written plainly, and edits that land inside the folder or in `/tmp`, up to 100 per answer                                                                                   |
| Bypass | A plan                                                                                                                | Every other request, anywhere                                                                                                                                                                       |

A new conversation starts in Ask. Moving up a mode asks you to confirm. The mode goes back to Ask when the Control Panel restarts. On a Mac, Auto also covers `/tmp`, and the confirm before Auto names it.

### What Ask does not cover

- An edit card offers **Allow all edits in this conversation**. After that, edits in the conversation run without a card, also outside the folder.
- An MCP tool card, and the card of another request, offers **Always allow**. The agent saves that grant in `~/.mlx-agent` for the folder's project (its git repository, or the folder when it has none). After it, that tool runs without a card in Work conversations there. A shell command card offers **Always allow this command** as well, but in Work that command still gets its card.
- Allow rules also let a file edit or tool call run without a card. The agent reads them from `~/.mlx-agent/config.toml` and `~/.claude/settings.json`, and from the folder's own `.mlx-agent/config.toml` and `.claude/settings.json` up to its git root, so a folder you did not write can carry them. A `defaultMode` of `acceptEdits` there allows every edit except to protected paths (such as `.git/hooks` and `.ssh` folders), and `bypassPermissions` every call. A shell command still gets its card.
- The card before a shell command comes from a hook Portato adds to the agent. If your agent settings allow only managed hooks, or the hook fails to run, the agent's own short list of commands (such as `ls`, `cat`, `grep` and read-only `git`), and every command an allow rule or saved grant covers, run without a card.
- A command you allow runs as you, with your files and keys. Work is not a sandbox.

## The menu bar

| Item                           | What it does                                                 |
| ------------------------------ | ------------------------------------------------------------ |
| Status line                    | Shows whether inference is stopped, starting or running      |
| Open Control Panel             | Opens the window                                             |
| Copy Claude Code Command       | Copies a command that points Claude Code at the local engine |
| Copy Codex Command             | The same for Codex                                           |
| Start, Stop, Restart Inference | Controls the engine                                          |
| Show in Dock                   | macOS only. Off by default                                   |

## Keyboard (macOS) {#keyboard}

| Keys     | Action                               |
| -------- | ------------------------------------ |
| ⌘1 to ⌘9 | Jump to the first nine sidebar pages |
| ⌘K       | Open the command palette             |
| ⌘⇧O      | New conversation                     |
| ⌘⇧M      | Switch between Chat and Work         |
| ⌘U       | Attach files                         |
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

The Windows build does not check for updates. Download and run the new setup program.

The agent has its own update items in the same menu.

## Go deeper

- [How Portato updates, on GitHub](https://github.com/mlx-node/mlx-node/blob/main/packages/desktop/README.md#updates)
