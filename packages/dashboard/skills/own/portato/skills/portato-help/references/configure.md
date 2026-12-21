# Configure Portato

Read this for: how do I change, turn on, turn off or set up something in Portato.

Always give the place in the window first. Most settings have one, and the app keeps them in places that are not meant to be edited by hand. Offer a file edit only where this page says there is no switch in the window.

## Settings in the window

Pages are in the sidebar of the Control Panel: Overview, Chat, System One, Sessions, Metrics, Engine, Cache, Models, Web Search, Settings. Open the window from the menu bar icon (the tray icon on Linux and Windows) with Open Control Panel…. ⌘1 to ⌘9 jump to the first nine pages, ⌘K opens the command palette, ⌘, opens Settings, ⌥⌘B toggles Peek (the side pane) and ⌥⌘L opens the 1Password key menu in Peek. On Linux and Windows use Ctrl instead of ⌘ (Ctrl+Alt+B and Ctrl+Alt+L for Peek). The Settings tabs are Appearance, Coding, Integrations, Remote, Data and Licenses.

| What the user wants                           | Where in the window                                                          | Kept in (do not edit)                                          |
| --------------------------------------------- | ---------------------------------------------------------------------------- | -------------------------------------------------------------- |
| Pick the model                                | Model menu in the Chat or Work composer                                      | The window's own storage, and per conversation in `~/.mlx-node/chat/composer/` |
| Thinking effort (Off, Low, Medium, High, Max) | Model menu, Thinking effort column, as the model offers                      | Same as the model                                              |
| Download a model                              | Models page, Install                                                         | The models folder                                              |
| Reuse model files already on disk             | Models page, Locate…                                                         | The files stay where they are                                  |
| Delete a model                                | Models page, the model's panel, Delete model                                 | The models folder                                              |
| Start or stop the engine                      | Engine page, Start engine or Stop engine                                     | Nothing                                                        |
| Let paired devices use this device            | Settings > Remote, Sharing mode: Engine only or Full control                 |                                                                |
| Use another device's engine                   | Settings > Remote, pair it, then pick it there or in the title bar's host menu |                                                                |
| Start, stop or fill the engine of that device | While its engine is in use: Engine page, and the device's tab on the Models page (Install, Cancel, Update). Delete and Locate… only on that device |    |
| Web search provider (DuckDuckGo, Exa, DeepSeek, Brave, Off) | Web Search page. Shared by Chat and Work.                        | `~/.mlx-node/chat/providers.json`. DuckDuckGo needs no key   |
| Crawler, reads pages (Firecrawl, Off)         | Web Search page. Shared by Chat and Work: DuckDuckGo with the crawler off reads approved result pages directly; Firecrawl reads full pages in both. | `~/.mlx-node/chat/providers.json`                              |
| Web search keys                               | Web Search page                                                              | The system keychain (used only by `mlx_web`, never in Work's shell). Never read them |
| Theme, model colors, fonts                    | Settings > Appearance                                                        | The window's own storage                                       |
| Open links in Peek or default browser         | Settings > Appearance > Links (desktop app; ⇧-click always peeks, ⌘-click/Ctrl-click opens default browser) | The window's own storage                                       |
| Menu bar / system tray icon                   | Settings > Appearance > Status icon (desktop app)                            | The app's `settings.json`                                      |
| GitHub sign-in for link titles                | Settings > Integrations > GitHub. Sign in with gh in a terminal, then Recheck | gh's own store. Portato saves nothing                          |
| Gmail: connect up to 5 accounts, Use in Chat and Use in Work per account, Ask before web search (Chat and Work, covers web search, fetch, browser_open and browser_type even in Bypass) | Settings > Integrations > Gmail, or Tools > Gmail in the composer | The sign-ins: the system keychain, one item per account. Never read them. Accounts and switches: `~/.mlx-node/chat/gmail.json` |
| 1Password, Password book, Sign in from Peek, Agents can ask to sign in | Settings > Integrations > 1Password (Password book is linked there; `fill_login` fills only user-opened Peek tabs, never an agent browser tab) | Accounts: `~/.mlx-node/chat/onepassword.json`. Password book metadata (no values): `~/.mlx-node/chat/password-book.json`. Passwords stay in 1Password |
| Longer or shorter answers in Chat and Work (from the next reply) | Settings > Coding > Answers > Max output tokens (1,024 to 131,072, 65,536 by default; thinking not counted). The context window still limits a reply | `~/.mlx-node/chat/work-settings.json`                          |
| Claude Code in Work (from the next answer)    | Settings > Coding > Work                                                     | `~/.mlx-node/chat/work-settings.json`                          |
| Default permission mode for new Work chats    | Settings > Coding > Work > Default permission mode (Ask, Auto or Bypass; Ask by default) | `~/.mlx-node/chat/work-settings.json`                          |
| See the folders the app uses                  | Settings > Data (Models, Traces, Runtime), read only                         |                                                                |
| Export a conversation for a bug report        | `/export-for-debug` in it, or Export for debug… in its ⋯ menu on Sessions    |                                                                |
| App updates                                   | Settings, the Updates row under the header. See `updates.md`                 |                                                                |
| Permission mode (Ask, Auto, Bypass)           | Work: New Work screen, or the mode chip in a conversation                    | Per conversation: resets to the default mode (Settings > Coding > Work, Ask by default) when the Control Panel restarts |
| Never allow some commands in a folder         | Work: a command card, Never allow. Remove a rule from the permission menu    | `~/.mlx-node/chat/never-allow.json`                            |
| Plan before edits                             | Work: the Plan first chip                                                    |                                                                |
| Work folder                                   | Work: New Work screen. No folder makes a new one under `~/Portato`           |                                                                |
| Show in Dock                                  | Menu bar, macOS only                                                         | The app's `settings.json`                                      |

What a paired device may do, as Settings > Remote names it:

- Engine only: run models, download models, and start or stop the engine. It cannot see chats or files.
- Full control: everything in this Portato, with its chats, files and models.

The mode words, as the app shows them:

- Ask: each command and edit asks first.
- Auto: plain commands and edits in the folder run. The rest asks.
- Bypass: commands, edits and tools run without asking. A plan still waits for the user, and after a mail read with Ask before web search on, web search, page fetch, browser_open and browser_type still ask.

Work is not a sandbox. A command the user allows runs as the user, with the user's files and keys.

## Settings with no switch in the window

The app's `settings.json` (folder per OS in `paths.md`) has two keys with no switch:

- `autoStartInference`: true or false. Start the engine when the app launches.
- `modelsDir`: a full folder path, or null for the default `~/.mlx-node/models`. The app does not expand `~` here. It wins over `MLX_MODELS_DIR` and `~/.mlx-node/config.json`. Example: `"modelsDir": "/Volumes/Models"`. On Windows write each `\` in the path as `\\`, or use `/`.

Rules for this file:

1. Portato reads it only at launch. While it runs, it writes the whole file again when the window moves or Show in Dock changes, which undoes a hand edit. A reload of the window does nothing.
2. Quitting Portato ends this conversation too, so do not edit the file yourself. Show the user the exact change, then give the steps: quit Portato from the menu bar, open the file in a text editor, make the change, save, start Portato.
3. Change only these keys. Leave the window size and place as they are.
4. A new `modelsDir` does not move the models that are already in the old folder. The user moves them, or uses Locate… on the Models page.

## Work agent settings

Work runs MLX Agent. Its settings are in `~/.mlx-agent/config.toml` (or in `$MLX_AGENT_HOME` when set), and per project in `.mlx-agent/config.toml` in the folder. Sections the user may want: `[mcp_servers.<name>]`, `[skills]`, `[permission]`, `[plugins]`.

- Do not read the file whole: MCP sections can hold keys (see the deny list in `debug-report.md`). `awk 'substr($0,1,1)=="[" {print NR": "$0}' <file>` lists only the section header lines; then read only the section you change. Show the exact change and ask before you edit a user file.
- Never add allow rules or change `[permission]` unless the user asked for exactly that.
- Never edit `managed_config.toml` or `requirements.toml`. They are policy files.
- `[models] default` does not choose the model in Portato. The model menu does.
- MCP server entries can hold keys and tokens in `env`, `headers` or a token file. Never print those values. Show the change with the value replaced by `<hidden>`.
- The agent's own guide is in `~/.mlx-agent/docs/user-guide/`.

Chat has no settings file. The Chat agent's config is written again by the app at every start; an edit there is lost.

## Environment variables

Portato sees only the environment it was started with. Started from Finder, the Dock or the Start menu, it does not read `~/.zshrc` or other shell files. A variable set there reaches Portato only when Portato is started from that shell.

Variables Portato reads: `MLX_MODELS_DIR` (models folder, below `settings.json`), `MLX_AGENT_HOME` (Work agent home), `MLX_SERVE_FORCE_SERIAL=1` (one answer at a time per model, for tests). `GROK_HOME` has no effect: the app sets it itself. Work's shell commands get their `PATH` from the user's login shell, and zsh reads `~/.zshenv` for each command. That does not change what Portato itself reads.

Prefer the window or `settings.json` over variables. Never set a variable for the user in a shell file without a clear ask.

## When there is no way

If the user asks for a setting that is not on this page, say that you do not know of one and point to https://portato.si/docs/portato. Do not invent a menu, a key or a variable.
