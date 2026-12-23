# Skills bundled with the Control Panel

Skills ship inside `@mlx-node/dashboard` and are never fetched at run time. `manifest.json` lists every file of every
bundle with its sha256 and size. The Control Panel copies a bundle into `~/.mlx-node/chat/plugins/<id>` only after
every file matches the manifest, and hands that folder to the agent as a plugin directory. `portato-personal` is read
from the package itself, with the same check.

| Bundle             | Root                   | Used by                                                                                                                                                                                    |
| ------------------ | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `chat-web`         | `own/chat-web`         | Chat: the `web-tools` skill. Its body (after the frontmatter) is the end of the base Chat prompt (`chatPrompt()`; `chatSessionParams()` appends optional browser, Gmail and sign-in rules) |
| `portato`          | `own/portato`          | Chat and Work: `portato-help`, help with Portato itself. Chat gets `references/chat.md` in its prompt; Work reads `references/`                                                            |
| `portato-browser`  | `own/portato-browser`  | Work (desktop app): `browser-tools`, how to use the `mlx_browser` tools                                                                                                                    |
| `portato-personal` | `own/portato-personal` | Personal: `background-task`, `make-a-routine`, `watch-something` and `plan-my-day`. The agent opens one with `skill_open`; no plugin folder holds them                                     |

A bundle root holds `skills/<name>/SKILL.md`, optionally `skills/<name>/references/<file>.md` (the manifest format also
allows `LICENSE` and `PROVENANCE.md` for vendored bundles). Path segments use `a-z`, `0-9`, `-` and `.` only. No
symlinks, each file at most 64 KiB, at most 40 files per bundle.

## Changing a bundle

1. Edit or replace the files under the bundle root.
2. Recompute each file's sha256 (`shasum -a 256 <file>`) and byte size, and update `manifest.json`.
3. Run the dashboard tests: the bundle tests refuse any file that is not in the manifest, a hash that does not match,
   and a base `chatPrompt()` that no longer ends with the `web-tools` skill body.
