# Report an issue

Read this for: report a bug, a crash or bad behavior; open an issue for the user.

Issues go to the public repository https://github.com/mlx-node/mlx-node. Anyone can read them.

## Rules

- Never file, post or send anything without the user's explicit yes in this chat, after they saw the whole title and body. This holds in Ask, Auto and Bypass. A yes to an earlier step is not a yes to filing.
- Never put keys, tokens, passwords, conversation text, file contents or private paths in the issue. Write the home folder as `~`.
- Write what the user saw. Do not claim a cause you did not see.
- Security problems never go in a public issue. See the last part of this page.

## Steps

1. Ask what happened, the steps to get there, what the user expected and what they saw. Ask for the exact error text.
2. Ask the user to open Settings > Data, press Show in the Debug report row to read it, then press Copy debug report and paste it here. If that fails, in Work follow `debug-report.md`.
3. Write the title and body with the template below. Take the mode, model and version from "About this session" and from the debug report.
4. Show the whole title and body. Ask: "File this issue now?" Wait for a yes.
5. After the yes, file it (Work) or give the link (Chat). Both are below.

## Body template

```markdown
### What happened
<one or two sentences>

### Steps to reproduce
1. <step>
2. <step>

### Expected
<what the user expected>

### Actual
<what the user saw, with the exact error text>

### Setup
- Mode: <Chat or Work>
- Model: <model id, format, variant>
- Portato version: <version>
- OS: <OS and version as the user gives it, chip, memory>

### Debug report
<details><summary>Debug report</summary>

<the text from Settings > Data > Copy debug report>

</details>
```

Title: short and plain, for example "Engine stops when a long PDF is attached in Chat".

## File it in Work

1. Write the body to a temporary file, for example one made with `mktemp`, outside the user's work folder.
2. After the yes, run:

   ```bash
   gh issue create --repo mlx-node/mlx-node --title "<title>" --body-file <file> --web
   ```

   `--web` opens the filled form in the browser. The user reads it there and submits it.
3. Delete the temporary file.

- Never add `--attach` unless the user picked a file for it.
- Never add `--label` or `--assignee`.
- Never use a gist or a paste site.
- If the body is longer than about 6,000 characters, the browser link can fail. Then leave the debug report out of the body, file with `--web`, and ask the user to paste the report as the first comment.

If gh is missing or signed out (Settings > Coding > GitHub CLI shows it), or the command fails, do not sign in for the user. Give the link below instead.

## File it in Chat, or without gh

Give the user the title and body to copy, and the link https://github.com/mlx-node/mlx-node/issues/new to paste them in.

## Security problems

There is no private channel for security reports yet. Never put the details of a security problem in a public issue, a draft, a comment or a link: not the steps, not the affected file, not a proof.

You may only help the user file a short public issue that asks the maintainers for a private way to report a security problem. Title: "Request: private contact for a security report". Body: one sentence that a security problem was found and the user would like a private contact. Nothing else. The same rules apply: show it, wait for a yes.
