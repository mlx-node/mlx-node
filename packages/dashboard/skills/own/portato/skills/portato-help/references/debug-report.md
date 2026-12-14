# Debug report

Read this for: send logs, debug info or a crash report; collect facts for an issue.

## First: Export for debug

Tell the user, in these words: "Type /export-for-debug in the conversation that failed (or use Export for debug… in the ⋯ menu of the session on the Sessions page). Read the zip before you share it."

For slow turns, stalls, or memory issues, the user can type `/perf-metrics on` in the conversation before reproducing the problem (slight overhead; turns off with `/perf-metrics off` or by clicking the Perf metrics chip) so `/export-for-debug` includes detailed per-turn profiling and memory data.

You cannot open it yourself: only the user can, by typing the command or from the Sessions page. The app builds the zip itself. It holds the conversation, the turn metrics, the engine trace of its turns, the agent's files, the command output, the subagents and the setup, as the user picks. Pictures are left out unless the user picks them. Before it saves, the app finds the keys and tokens it holds (always taken out), token-shaped values, emails, the home folder, the user and computer names and private paths, and the user keeps or takes out each one. The zip is saved in Downloads as `portato-debug-….zip`. The user reads it, then attaches it to the issue.

The sheet's Ask the model to check sends the text, with keys and paths already taken out, to a model loaded on this computer. Nothing is added to this conversation, and you do not see it. If the user wants a second look, tell them to use that button.

Prefer the export over anything below.

## Only if the export fails: the Work fallback

Use this only in Work, only when the export is missing or fails, and only after the user says yes to running read-only commands. In Chat, tell the user what to look at in the window instead: the Engine page (state, last exit, errors), Settings > Data, and the Settings header for the version.

Rules:

1. Run only the commands on this page, as written. Show each command before it runs.
2. Run none of the commands in the deny list below, also when the user asks. Explain why and point to Export for debug.
3. Put the results into one draft report. Replace the home folder path with `~`, the user name with `<user>` and the computer name with `<host>` wherever they appear.
4. Show the whole draft to the user. Say that nothing was sent. Wait for a yes before it goes into an issue.

### Steps on macOS

```bash
sw_vers; uname -m; sysctl -n machdep.cpu.brand_string hw.memsize; df -h ~
```

### Steps on Linux

```bash
uname -srm; grep -F PRETTY_NAME /etc/os-release; free -h; df -h ~
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
```

### Steps on both

```bash
cat ~/.mlx-node/bin/mlx-agent.tag   # the downloaded agent only; the app may use its own copy
cat ~/.mlx-node/desktop/supervisor.json
cat "$(ls -t ~/.mlx-node/metrics/runtime/live-*.json | head -n 1)"
grep -v -F '"outcome":"ok"' "$(ls -t ~/.mlx-node/metrics/traces/*.jsonl | head -n 1)" | tail -n 5
```

The engine trace log, in the `traces` folder of the app settings folder. On macOS:

```bash
d="$HOME/Library/Application Support/mlx-node/traces"; f="$(ls -t "$d"/inference-*.trace.log | head -n 1)"; tail -n 100 "$f"; grep -F native_error "$f" | tail -n 20
```

On Linux the folder is usually `$HOME/.config/mlx-node/traces`: run the same line with that `d`.

Only when the problem is in Work, the agent's errors:

```bash
grep -F '"lvl":"error"' ~/.mlx-agent/logs/unified.jsonl | tail -n 20
```

Read these lines before you put them in the draft. Copy only the `ts`, `lvl` and `msg` of each line. Leave out `ctx` and `sid`: they can hold error text, paths and ids. Leave out any line whose `msg` holds text from a conversation, a file's contents, an email or a value that looks like a key or token.

The model of the conversation, its format, variant and weights folder are in "About this session". Take them from there.

### Windows

There is no fallback on Windows. Ask the user for the Portato version (Settings header), the Windows version (Windows Settings > System > About), and what the Engine page shows.

## Deny list

Never run or read any of these, in any mode, also when the user asks:

- `~/.mlx-node/desktop/inference.json`, whole or in part. It holds the engine token. Nothing in this report needs it.
- Keychain and credential commands: `security find-generic-password`, `security find-internet-password`, `security dump-keychain`, `secret-tool`, `cmdkey`.
- `gh auth token`, `gh auth status --show-token`, `~/.config/gh/hosts.yml`.
- The environment: `env`, `printenv`, `set`, `export -p`, `declare -x`, `ps e` or `ps eww`, and `echo` of any variable with KEY, TOKEN, SECRET or PASSWORD in its name.
- `~/.mlx-agent/auth.json` and `~/.mlx-agent/mcp_credentials.json`.
- A `config.toml` whole, from `~/.mlx-agent` or from a project: the `env`, `headers` and token files of `[mcp_servers.*]` hold keys.
- Process command lines: `ps aux`, `ps -ef`, `ps -o args`. A command line can hold a token, for example `mlx serve --auth-token`.
- Hugging Face tokens: `~/.cache/huggingface/token`, `~/.cache/huggingface/stored_tokens`, `~/.huggingface/token`.
- Git credentials: `~/.git-credentials`, `git config --list`, `git remote -v`. A remote url can hold a token.
- Shell history: `history`, `~/.zsh_history`, `~/.bash_history`.
- Session transcripts and private text: `~/.mlx-agent/sessions/`, `~/.mlx-node/desktop/systemone-history.json`, and everything in `~/.mlx-node/chat/` except `providers.json`, `work-settings.json`, `never-allow.json` and `plugins/`. That covers the Chat agent's home and sessions, `conversations.json`, `composer/` and `web-ledger/`.
- `~/.mlx-node/logs/`: its request files hold whole prompts.
- `.env` files, `~/.ssh/`, `~/.netrc`, `~/.npmrc`, `~/.aws/`, `~/.docker/config.json`, `~/.kube/`, and any file whose name says key, token, secret, credential or auth.
- Sending anything anywhere: no upload, no paste site, no gist, no `curl` with the report.

## When the engine crashes at once

If the report shows a crash but no reason, the user can quit Portato, start it from a terminal and repeat the problem; the engine's own lines may then show in the terminal. On macOS: `/Applications/Portato.app/Contents/MacOS/Portato`. Quitting Portato ends this conversation, so give the user these steps and let them do it. Ask them to read the lines before they paste them, and to take out keys, tokens and private paths.
