# Skills bundled with the Control Panel

Skills ship inside `@mlx-node/dashboard` and are never fetched at run time. `manifest.json` lists every file of every
bundle with its sha256 and size. The Control Panel copies a bundle into `~/.mlx-node/chat/plugins/<id>` only after
every file matches the manifest, and hands that folder to the agent as a plugin directory.

| Bundle     | Root           | Used by                                                                                                                                                                              |
| ---------- | -------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `chat-web` | `own/chat-web` | Chat: the `web-tools` skill. Its body (after the frontmatter) is also the end of the Chat system prompt                                                                              |
| `portato`  | `own/portato`  | Chat and Work: `portato-help`, help with Portato itself. Work: `browser-tools`, how to use the browser tools. Chat gets `references/chat.md` in its prompt; Work reads `references/` |

A bundle root holds `skills/<name>/SKILL.md`, optionally `skills/<name>/references/<file>.md` (the manifest format also
allows `LICENSE` and `PROVENANCE.md` for vendored bundles). Path segments use `a-z`, `0-9`, `-` and `.` only. No
symlinks, each file at most 64 KiB, at most 40 files per bundle.

## Changing a bundle

1. Edit or replace the files under the bundle root.
2. Recompute each file's sha256 (`shasum -a 256 <file>`) and byte size, and update `manifest.json`.
3. Run the dashboard tests: the bundle tests refuse any file that is not in the manifest, a hash that does not match,
   and a Chat prompt that no longer ends with the `web-tools` skill body.
