# Where Portato keeps things

Read this for: where are my models, weights, logs, settings or app files.

`~` is the home folder. On Windows it is `%USERPROFILE%`. "Usually" marks a place that is the default for the platform but was not checked on a real install; when the user's computer differs, trust what they see.

Settings > Data shows the Models, Traces and Runtime folders the app uses right now. Prefer it over this page. Its Traces folder is `~/.mlx-node/metrics/traces`, not the engine trace logs below.

## Folders

| What                               | macOS                                         | Linux                                  | Windows                                       |
| ---------------------------------- | --------------------------------------------- | -------------------------------------- | --------------------------------------------- |
| The app                            | `/Applications/Portato.app`                   | `/opt/Portato` (the `portato` .deb)    | By default `%LOCALAPPDATA%\Programs\Portato`  |
| App settings (`settings.json`)     | `~/Library/Application Support/mlx-node`      | Usually `~/.config/mlx-node`           | Usually `%APPDATA%\mlx-node`                  |
| Engine trace logs                  | `traces/` in the app settings folder          | Same                                   | Same                                          |
| App data                           | `~/.mlx-node`                                 | `~/.mlx-node`                          | `~\.mlx-node`                                 |
| Models (default)                   | `~/.mlx-node/models`                          | `~/.mlx-node/models`                   | `~\.mlx-node\models`                          |
| Caches                             | `~/.cache/mlx-node`                           | `~/.cache/mlx-node`                    | `~\.cache\mlx-node`                           |
| GGUF preparation cache             | `~/Library/Caches/mlx-node/native-gguf`       | `~/.cache/mlx-node/native-gguf`        | `~\.cache\mlx-node\native-gguf`               |
| Work agent home                    | `~/.mlx-agent`                                | `~/.mlx-agent`                         | `~\.mlx-agent`                                |
| Work folders made with No folder   | `~/Portato`                                   | `~/Portato`                            | `~\Portato`                                   |

A Microsoft Store install may keep the app settings folder in its own place.

The models folder can be moved: `modelsDir` in `settings.json` wins, then the variable `MLX_MODELS_DIR`, then `modelsDir` in `~/.mlx-node/config.json`, then `~/.mlx-node/models`. A model found with Locate… stays where it was.

`~/.mlx-node/cache` is an old cache folder. Portato no longer reads it.

## Inside `~/.mlx-node`

| Path                                   | What it is                                                                 | Safe to read |
| -------------------------------------- | -------------------------------------------------------------------------- | ------------ |
| `models/`                              | Model weights                                                              | Yes          |
| `bin/mlx`, `bin/mlx-agent.tag`         | The `mlx` command, and the version of the downloaded MLX Agent             | Yes          |
| `desktop/supervisor.json`              | Engine state: running, restarting, failed, last exit, error counts        | Yes          |
| `desktop/inference.json`               | The engine address and its token, and every model on disk                 | Never        |
| `metrics/runtime/live-<pid>.json`      | Loaded models, context windows, engine version. No secret                  | Yes          |
| `metrics/traces/*.jsonl`               | One row per answer: timings, token counts, outcome. No text                | Yes          |
| `chat/providers.json`                  | The chosen web search provider and page reader. No keys                    | Yes          |
| `chat/work-settings.json`              | Max output tokens (Chat and Work), Claude Code in Work, default Work permission mode | Yes          |
| `chat/never-allow.json`                | Never allow rules per folder                                               | Yes          |
| `chat/plugins/`                        | Skills the app installs, this one included. The app writes them again      | Yes          |
| `chat/gmail.json`, `chat/gmail-drafts/`, `chat/gmail/` | Gmail account addresses/switches (no tokens), draft send records, local `mlx_gmail` socket | Never |
| `chat/browser/`                        | Local socket `mlx_browser` uses in the desktop app                         | Never        |
| `chat/onepassword.json`, `chat/password-book.json`, `chat/logins/` | Connected 1Password account metadata, Password book entries (no values), local `mlx_logins` socket | Never |
| `chat/skills-registry.json`, `chat/skills-journal.json`, `chat/skills-stage/` | Installed user skills provenance, transaction journal, temporary staging | Never |
| `chat/conversations.json`, `chat/composer/`, `chat/web-ledger/` | Conversation titles, drafts, web pages read in Chat and Work | Never        |
| `chat/chat-agent/`, `chat/chat-home/`  | The Chat agent's home and its session transcripts                          | Never        |
| Other folders in `chat/`               | Permission records, context, PDF pages, temporary files                    | Never        |
| `desktop/systemone-history.json`       | System One history                                                         | Never        |
| `logs/`                                | Only for `mlx` in a terminal with `--verbose`. Its files hold whole prompts | Never        |
| `dashboard.db`                         | The Control Panel's database                                               | No need      |

## Inside `~/.mlx-agent` (Work)

| Path                         | What it is                                         | Safe to read |
| ---------------------------- | -------------------------------------------------- | ------------ |
| `config.toml`                | Agent settings. May hold MCP keys                  | Never whole: only the section lines and the section you change. Never print a key, token or header value |
| `logs/unified.jsonl`         | Agent log. Lines have a level (`"lvl"`)            | Only `"lvl":"error"` or `"lvl":"warn"` lines |
| `docs/user-guide/`           | The agent's guide                                  | Yes          |
| `sessions/`                  | Work session transcripts                           | Never        |
| `mcp_credentials.json`       | MCP sign-ins                                       | Never        |

## Secrets: never read, never print

- The engine token: in `~/.mlx-node/desktop/inference.json`, in the variable `XAI_API_KEY` of both agents, and in the menu bar's Copy Claude Code Command and Copy Codex Command text.
- Web search keys and the Hugging Face token: the system keychain, service `mlx-node`. Web search and crawler provider keys live only in the system keychain and the `mlx_web` server environment — they never enter Work's shell environment (`HUGGINGFACE_TOKEN` is in Work only if the user set it in their shell).
- The gh token: gh's own store.
- MCP keys: `env`, `headers` and token files of `[mcp_servers.*]` in `config.toml`, and `~/.mlx-agent/mcp_credentials.json`.
- Anything in the user's shell environment: Work inherits it.
- Private text: session transcripts, conversations, drafts, `.env` files.

If a question can only be answered from one of these, say so and tell the user where to look in the window. Never offer to read it.
