---
name: release
description: Release a new mlx-node / Portato version (npm packages + desktop app + website changelog) or a Legato desktop release (Mac + Windows x64/ARM64 via Legato tags). Use when the owner asks to cut, ship, publish or tag a release such as "release 0.0.28" or "release legato 0.1.0".
---

# Release a new version

> **Releasing Legato (Mac / Windows)?** Jump to [Release Legato (Mac and Windows)](#release-legato-mac-and-windows) below. Never use a `v*` tag for Legato.

One release = ONE commit on `main` whose message is exactly the version (`0.0.28`), plus a signed tag `v0.0.28` on it.

- The commit starts CI. CI's `Publish` job publishes the 15 public npm packages.
- The tag starts `Desktop Release`. It signs, notarizes and publishes the macOS, Windows and Linux apps, submits WinGet, and publishes the Windows ARM64 MSIX to the Microsoft Store.
- The commit also starts the `Website` workflow, because it changes `changelog.ts`. Its `deploy` job deploys
  https://portato.si, so `/changelog` lists the version.

Do every step in order. Do not skip a check because the last release passed it.

## 1. Check before you start

1. `main` CI is green on the commit you release:
   `gh run list -R mlx-node/mlx-node --branch main --workflow ci.yml -L 3`
2. The changelog has an entry for the new version in `packages/dashboard/ui/src/lib/changelog.ts`, with
   `version` set to the new version and `date` still `null`. It is the only entry there: the previous entry and its
   demos are in the website's history ([Move the previous entry](#move-the-previous-entry)). It must meet every rule
   in [Write the What's new](#write-the-whats-new) below. If the entry is missing, short or plain, or the previous
   entry is still in the app, fix it in a normal PR first and wait for it to merge.
3. A new public npm package (one never published before) blocks the run. npm uses trusted publishing per package.
   The owner must publish it once and add the trusted publisher first. Until then keep it `private`.

## 2. Make the release commit

Work in a fresh detached worktree. Never use the shared main checkout.

```bash
git fetch origin main
git worktree add --detach .worktrees/release-<new> origin/main
cd .worktrees/release-<new>
```

Bump every version site. In zsh, pass the file list through `xargs` (zsh does not split `$FILES`):

```bash
OLD=0.0.27 NEW=0.0.28
git ls-files '*package.json' | xargs grep -l "\"version\": \"$OLD\"" \
  | xargs sed -i '' "s/\"version\": \"$OLD\"/\"version\": \"$NEW\"/"
sed -i '' "s/${OLD//./\\.}/$NEW/g" packages/core/index.cjs packages/genui/index.cjs   # dots escaped: match the exact version
```

Set the changelog date: in `packages/dashboard/ui/src/lib/changelog.ts`, change the new entry's `date: null` to
today's date (`'YYYY-MM-DD'`).

Check the shape against the last release. Expect 21 files: 18 `package.json`, `packages/core/index.cjs` and
`packages/genui/index.cjs` (56 lines each), and `changelog.ts`. A different count means a version site was added or
missed: find out why before you go on.

```bash
git diff --stat
git show --stat --format= v$OLD^{commit}     # the last release: the same files, less any site added since
grep -c "$OLD" packages/core/index.cjs packages/genui/index.cjs   # must be 0 for each
grep -h '"version"' packages/desktop/package.json packages/dashboard/package.json   # both $NEW
```

`packages/desktop` and `packages/dashboard` are private, so `tools bump` skips them. The desktop release gate
(`packages/desktop/scripts/check-release.ts resolve`) fails when either one differs from the tag. The dashboard
version is what the Control Panel reports and what What's new compares.

Commit, check the signature, and tag. The message is the bare version, with no trailer.

```bash
git commit -am "$NEW"
git log -1 --format='%G? %s'                 # must be: G 0.0.28
git tag -a "v$NEW" -m "v$NEW"               # tag.gpgSign is on, so the tag is signed
```

## 3. Push

Push the commit first, then the tag:

```bash
git push origin HEAD:refs/heads/main
git push origin "v$NEW"
```

If the commit push is refused because `main` moved, do not force. Fetch, rebase the one commit onto the new
`origin/main`, run the checks in step 2 again, move the tag, and push again.

## 4. Watch the two runs

```bash
gh run list -R mlx-node/mlx-node --workflow ci.yml -L 2
gh run list -R mlx-node/mlx-node --workflow desktop-release.yml -L 2
gh run watch <run-id> -R mlx-node/mlx-node --interval 60
```

Always pass `--interval 60`. The 3 s default used up the 5,000 requests per hour API limit.

The release commit also runs the Windows ARM64 CUDA build, which PRs skip. It can fail only on a release.

**CI `Publish` is done when:**

- the job log has `Package archive published` 15 times, one for each public package.
- every tarball answers 200. npm can show the new version in its metadata while the tarball still answers 404 for
  up to about 12 minutes. A missing platform tarball makes `core` install with no addon, so check the tarballs:
  ```bash
  for p in agent asr cli core core-darwin-arm64 core-linux-arm64-gnu core-win32-arm64-msvc image lm privacy rerank server trl tts vlm; do
    printf '%s ' $p; curl -s -o /dev/null -w '%{http_code}\n' "https://registry.npmjs.org/@mlx-node/$p/-/$p-$NEW.tgz"
  done
  ```
- a throwaway install loads the native addon. The parentheses run it in a subshell, so the shell stays in the
  release worktree for step 6:
  ```bash
  (D=$(mktemp -d) && cd "$D" && npm init -y >/dev/null && npm install "@mlx-node/lm@$NEW" \
    && node -e "require('@mlx-node/core'); console.log('core ok')")
  ```

**Desktop Release is done when:**

- every job is green, WinGet and Microsoft Store included.
- the GitHub release `v$NEW` has 7 assets: the `.dmg`, the macOS `.zip`, its `.blockmap`, the `.deb`, the Windows
  `setup.exe`, `latest-mac.yml` and `latest-linux-arm64.yml`:
  `gh release view "v$NEW" -R mlx-node/mlx-node --json assets -q '.assets[].name'`

## 5. When a job fails

- Desktop Release will not publish while CI for the release commit failed ("Release blocked: CI ... concluded
  failure"). The macOS and Windows packages still build.
- A flaky CI test: rerun the failed jobs, then the failed Desktop Release jobs. Do not cut a new version for this.
  ```bash
  gh run rerun <ci-run-id> --failed -R mlx-node/mlx-node
  gh run rerun <desktop-run-id> --failed -R mlx-node/mlx-node
  ```
- A real defect: fix it in a PR. Then cut the next patch version with this skill. Never move a published tag.
- `YN0033: No authentication configured for request` in Publish: a public package has no trusted publisher. See
  step 1.3.

## 6. Check the website deploy

The release commit starts the `Website` workflow. Its `deploy` job runs after the checks pass:

```bash
gh run list -R mlx-node/mlx-node --workflow website.yml --branch main -L 2
gh run watch <run-id> -R mlx-node/mlx-node --interval 60
```

- For about a minute after a deploy, the edge can still serve the old version. `void project status portato`
  shows which deployment is live.
- Check `https://portato.si/changelog` lists the new version with its date.

If the `deploy` job fails on Void's side, deploy by hand from the release worktree, then find the cause:

```bash
yarn install
cd website && CI=1 void deploy --platform void --project portato
```

Never deploy to the `mlx` project (mlx.void.app).

## 7. Clean up and report

1. Remove the release worktree: `git worktree remove .worktrees/release-<new>`.
2. Report to the owner: the release commit and tag, the CI and Desktop Release run links, the 15 published packages,
   the 7 release assets, and the Website deploy run.

## Write the What's new

The changelog entry is the release's face: the app shows it in the What's new window after an upgrade, and the
website shows it on `/changelog`. Write it as a short story of the release, not a list of PR titles.

The app ships only the newest entry. The website keeps every older one. Write the new entry and move the previous
one in the same normal PR, before the release commit.

### Gather

1. List the PRs since the last tag: `git log --oneline v<prev>..origin/main`.
2. Read each PR body (`gh pr view <n> -R mlx-node/mlx-node --json title,body`) for what a user sees.
3. Drop chore, test, CI, dependency and refactor PRs, and anything a user cannot notice.

### Shape

```ts
{
  version: '0.0.28',
  date: null,
  highlights: [                       // 1 to 3, the best first
    { title: 'Faster first answer',
      text: 'Portato loads your model as soon as the window opens, so your first message no longer waits for it.',
      demo: 'warm-start' },
  ],
  changes: [                          // everything else a user can notice
    { type: 'improved', text: 'Model caches are kept in ~/.cache/mlx-node. The app leaves the old ~/.mlx-node/cache folder as it is.', pr: 469 },
  ],
}
```

**Highlights** (the dialog shows one per step, with step dots):

- Pick the 1 to 3 changes a user feels most. Lead with the one that changes daily use.
- `title`: what the user gets, in 3 to 7 words. Sentence case, no full stop, no product jargon. Good: "Faster
  first answer". Bad: "Warm-up at load for Inkling2 paged scheduler".
- `text`: one or two short sentences. Say what changed and what it means for the user, with "you" and
  "your". End with a full stop.
- If a highlight moves or removes something, say where it went ("The menu bar icon no longer has them.").

**Changes** (the "Also in this update" list and the website's change list):

- `type`: `new` (a thing the user did not have), `improved` (a thing that works better), `fixed` (a thing that was
  wrong). Each change has exactly one type.
- `text`: one sentence a user understands without the PR. Name the place in the app (Chat, Work, the Engine page,
  Settings). End with a full stop.
- `pr`: the PR number, so the website links it.
- Do not repeat a highlight as a change.

**Words:** plain words, sentence case, no em dashes, no internal names (no crate, kernel or scheduler names).
Numbers only when the user can feel them ("+62% faster answers"), and only from a measured result in the PR.
`packages/dashboard/__test__/whats-new.test.ts` checks the shape of the app's entry and the website's history
together: versions newest first, a real date or `null` only on the newest entry, text on every item, no title full
stop, a full stop on every text, no em dash. It also checks that the app has exactly one entry.

### Demos

A highlight can have a live mini demo above its text. Give each highlight a demo when a picture shows the change
better than words: a moved button, a new card, a list that changes order.

- A demo is built from the app's **real components with example data**, never a screenshot.
  It is a function of the loop time (0 to 6,400 ms per step) in `packages/dashboard/ui/src/shell/whats-new-demos.tsx`.
- Tell the change as a short scene: the old state, the action, the new state. For example, `engine-control`
  goes running → stopping → stopped → starting → running, and `recommended-model` moves Inkling-2-Mini to the top
  and gives it the badge.
- To add one:
  1. Add the key to `DemoKey` in `packages/dashboard/ui/src/lib/changelog.ts`.
  2. Add the scene component and its `demoFor` and `posterFor` cases in `whats-new-demos.tsx`. `posterFor` is
     the still frame shown under reduced motion: pick the moment that shows the change best.
  3. Put the demo's words in `packages/dashboard/ui/src/lib/whats-new-strings.ts` (`WHATS_NEW.demo`).
  4. Add the key to `DEMOS` in `packages/dashboard/__test__/whats-new.test.ts`.
- A highlight with no demo shows an icon tile. That is fine for older versions, not for the newest one.

### Move the previous entry

The previous entry is released, so it leaves the app. Move it and its demos to the website:

1. Cut the previous entry from `CHANGELOG` in `packages/dashboard/ui/src/lib/changelog.ts`. Put it at the top of
   `CHANGELOG_HISTORY` in `website/src/data/changelog-history.ts`. The app keeps one entry: the new one.
2. Move each of its demo keys from `DemoKey` (`changelog.ts`) and `DEMOS` (`whats-new.test.ts`) to
   `PAST_DEMO_KEYS` (`changelog-history.ts`).
3. Move each scene, with its `demoFor` and `posterFor` cases, from `whats-new-demos.tsx` to `pastDemoFor` and
   `pastPosterFor` in `website/src/portato/past-demos.tsx`. Import app parts through `@dashboard/...`. A part that a
   new demo also uses stays in the app: export it.
4. Move the words that only the moved scenes use from `WHATS_NEW.demo` to
   `website/src/portato/past-demo-strings.ts`, and the CSS that only they use from `whats-new-demos.module.css` to
   `website/src/portato/past-demos.module.css`.
5. Check that the app bundle no longer has them: run `yarn workspace @mlx-node/dashboard build:ui`, then
   `grep -rl '<a word of a moved demo>' packages/dashboard/web` and the same for one moved change text. Both must
   find nothing. In `website/`, `vp run build` and the same grep on `dist` must find both.

### Look at it before the PR

1. Run the dev harness as an upgrade from the last release:
   `MLX_DEV_WHATS_NEW=<prev> MLX_DEV_APP_VERSION=<new> yarn workspace @mlx-node/dashboard dev`
2. Watch each step loop once, in light and dark, at 1440 and 390 wide, and once with reduced motion.
3. Look for cut text, a stage that jumps in height between steps, and a demo that does not end on the new state.
4. The window shows only the new version. Check `/changelog` on the website build too: the moved entry is still
   there, with its demos.
5. Check the new demos' stills. The website draws an entry only once it has a date, so PR CI never checks them, and
   the release commit's Website run is the first to see them (0.0.31 failed there). Set the new entry's `date` to
   today in your working tree only, then run `cd website && vp run build`, and `node scripts/<check>.mjs` for
   `check-site`, `check-portato-mock`, `check-numbers` and `check-samples`. All must pass: a still must hold no
   inline `opacity: 0`, so a demo mounts a part only while it shows. A demo must hold no home path such as `/Users/…`
   (write `~/…`), and its pictures must be SVG drawn in its source. Put `date: null` back before you commit.

---

## Release Legato (Mac and Windows)

Legato releases are **tag-only** on commits already on `main` — no version-bump commit is required. Pushing a Legato
version tag starts `.github/workflows/legato-release.yml`:

| Tag pattern | Platforms built & published | Rolling channel updated (stable `X.Y.Z` only) |
| --- | --- | --- |
| `legato-v<ver>` | macOS + Windows (`x64` & `ARM64`) | `legato-mac` and `legato-win` |
| `legato-win-v<ver>` | Windows (`x64` & `ARM64`) only | `legato-win` |
| `legato-mac-v<ver>` | macOS only | `legato-mac` |

Rules:

- **Never use a `v*` tag.** `v*` starts Portato's `desktop-release.yml`.
- **Every Legato release stays a GitHub prerelease.** Installed Portato apps and `portato.si/download` read
  `/releases/latest`, and a prerelease can never replace it.
- **Prerelease semver tags** (e.g. `legato-v0.2.0-beta.1`) publish only their versioned prerelease and skip the rolling
  `legato-mac` / `legato-win` channels and Sparkle `appcast.xml`.
- **iOS TestFlight** is separate: pushing changes under `apps/legato/**` to `main` automatically uploads iOS builds via
  `.github/workflows/legato.yml`.

### 1. Check before you start

1. `main` Legato CI is green on the commit you are tagging:
   ```bash
   gh run list -R mlx-node/mlx-node --branch main --workflow legato.yml -L 3
   ```
2. Optional: add a new `## <ver>` top section in `apps/legato/LegatoMacRelease/CHANGELOG.md` in a normal PR and wait
   for it to merge to `main`. (If omitted, `publish-release.sh` falls back to GitHub `--generate-notes`.)
3. Confirm the `desktop-release` GitHub Environment allows `legato-v*`, `legato-win-v*`, and `legato-mac-v*` tags and
   holds the signing secrets (`CSC_LINK`, `CSC_KEY_PASSWORD`, `APPLE_API_KEY_*`, `ES_USERNAME`, `ES_PASSWORD`,
   `CREDENTIAL_ID`, `ES_TOTP_SECRET`; optional `LEGATO_UPDATE_KEY` for Mac Sparkle auto-updates):
   ```bash
   gh api repos/mlx-node/mlx-node/environments/desktop-release/deployment-branch-policies -q '.branch_policies[].name'
   ```
4. Optional dry run (builds and signs without Apple notarization or GitHub publishing):
   ```bash
   gh workflow run legato-release.yml -R mlx-node/mlx-node --ref main -f dry_run=true
   ```

### 2. Tag and push

The tagged commit must be reachable from `origin/main` (`plan` rejects off-`main` commits).

```bash
NEW=0.1.0
git fetch origin main
git tag -a "legato-v$NEW" origin/main -m "legato-v$NEW"   # or legato-win-v$NEW / legato-mac-v$NEW
git push origin "legato-v$NEW"
```

### 3. Watch and verify

```bash
gh run list -R mlx-node/mlx-node --workflow legato-release.yml -L 2
gh run watch <run-id> -R mlx-node/mlx-node --interval 60
```

Always pass `--interval 60` to avoid hitting the GitHub API rate limit.

**Legato Release is done when:**

- Every enabled platform job (`build-macos` / `package-macos`, `build-windows` / `package-windows` /
  `smoke-windows-arm64`) and `publish` are green.
- The versioned release exists as a **prerelease** with all expected assets (`Legato-$NEW.dmg`,
  `Legato-$NEW-win-x64-setup.exe`, `Legato-$NEW-win-arm64-setup.exe`, `SHA256SUMS.txt`):
  ```bash
  gh release view "legato-v$NEW" -R mlx-node/mlx-node --json isPrerelease,assets -q '{isPrerelease, assets: [.assets[].name]}'
  ```
- For stable `X.Y.Z` tags, the rolling channels and website redirects serve the new build:
  ```bash
  gh release view legato-mac -R mlx-node/mlx-node --json assets -q '.assets[].name'   # Legato.dmg (+ appcast.xml if LEGATO_UPDATE_KEY is set)
  gh release view legato-win -R mlx-node/mlx-node --json assets -q '.assets[].name'   # Legato-win-x64-setup.exe, Legato-win-arm64-setup.exe, SHA256SUMS.txt
  curl -sI https://portato.si/download/legato | grep -i ^location:
  curl -sI 'https://portato.si/download/legato-win?arch=x64' | grep -i ^location:
  curl -sI 'https://portato.si/download/legato-win?arch=arm64' | grep -i ^location:
  ```

### 4. When a Legato job fails

- Transient signing, notarization, or GitHub API failure: rerun only the failed jobs (do not move a published tag):
  ```bash
  gh run rerun <run-id> --failed -R mlx-node/mlx-node
  ```
  If `publish` failed after creating the versioned release, rerunning it verifies the hosted bytes and finishes
  updating the rolling channels.
- Real build or packaging defect: fix it in a PR to `main`, then push the next patch tag (e.g. `legato-v0.1.1`). Never
  overwrite a published tag.
- Report to the owner: the tag and commit, the `Legato Release` run link, the published assets, and the verified
  `/download/legato` and `/download/legato-win` redirect status.
