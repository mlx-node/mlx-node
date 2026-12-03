---
name: release
description: Release a new mlx-node / Portato version (npm packages + desktop app + website changelog). Use when the owner asks to cut, ship, publish or tag a release such as "release 0.0.28".
---

# Release a new version

One release = ONE commit on `main` whose message is exactly the version (`0.0.28`), plus a signed tag `v0.0.28` on it.

- The commit starts CI. CI's `Publish` job publishes the 14 public npm packages.
- The tag starts `Desktop Release`. It signs, notarizes and publishes the macOS, Windows and Linux apps, and submits WinGet.
- The website does not deploy by itself. Deploy it after the release, so that `/changelog` lists the version.

Do every step in order. Do not skip a check because the last release passed it.

## 1. Check before you start

1. `main` CI is green on the commit you release:
   `gh run list -R mlx-node/mlx-node --branch main --workflow ci.yml -L 3`
2. The changelog has an entry for the new version in `packages/dashboard/ui/src/lib/changelog.ts`:
   - `version` is the new version and `date` is still `null`.
   - The highlights and changes cover the user-facing PRs since the last tag:
     `git log --oneline v<prev>..origin/main`
   - Text is plain user words, sentence case, no em dashes. Leave out chore, test, CI and dependency changes.
   - If the entry is missing or short, fix it in a normal PR first and wait for it to merge.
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
sed -i '' "s/${OLD//./\\.}/$NEW/g" packages/core/index.cjs   # dots escaped: match the exact version
```

Set the changelog date: in `packages/dashboard/ui/src/lib/changelog.ts`, change the new entry's `date: null` to
today's date (`'YYYY-MM-DD'`).

Check the shape against the last release. Expect 18 files: 16 `package.json`, `packages/core/index.cjs` (56 lines)
and `changelog.ts`. A different count means a version site was added or missed: find out why before you go on.

```bash
git diff --stat
git show --stat --format= v$OLD^{commit}     # the last release: 17 files, no changelog.ts
grep -c "$OLD" packages/core/index.cjs       # must be 0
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

- the job log has `Package archive published` 14 times, one for each public package.
- every tarball answers 200. npm can show the new version in its metadata while the tarball still answers 404 for
  up to about 12 minutes. A missing platform tarball makes `core` install with no addon, so check the tarballs:
  ```bash
  for p in agent asr cli core core-darwin-arm64 core-linux-arm64-gnu core-win32-arm64-msvc lm privacy rerank server trl tts vlm; do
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

- every job is green, WinGet included.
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

## 6. Deploy the website

The `/changelog` page reads `changelog.ts` at build time. Deploy from the release commit:

```bash
cd website
CI=1 void deploy --platform void --project portato
```

- Run the root `yarn install` before this, never one in `website/`.
- Never deploy to the `mlx` project (mlx.void.app).
- For about a minute after a deploy, the edge can still serve the old version. `void project status portato`
  shows which deployment is live.
- Check `https://portato.si/changelog` lists the new version with its date.

## 7. Clean up and report

1. Remove the release worktree: `git worktree remove .worktrees/release-<new>`.
2. Report to the owner: the release commit and tag, the CI and Desktop Release run links, the 14 published packages,
   the 7 release assets, and the website deploy.
