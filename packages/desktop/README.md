# Portato

Install the signed DMG from [GitHub Releases](https://github.com/mlx-node/mlx-node/releases)
by dragging Portato to Applications. The app requires Apple Silicon and macOS 26 or newer.

On NVIDIA DGX Spark (Linux arm64, Ubuntu 24.04 based DGX OS), install the `.deb` from the
same release:

```bash
sudo apt install ./Portato-<version>-linux-arm64.deb
```

It installs to `/opt/Portato` with a `portato` command, a launcher entry and an
AppArmor profile that lets Chromium's sandbox start. CUDA is not bundled: the app uses
the system CUDA 13 and cuDNN 9 libraries, which DGX OS ships. The dynamic loader must
find them; `ldconfig -p | grep -E 'libcudart.so.13|libcudnn.so.9'` shows both.
Linux support is a preview, like the CUDA backend itself. `sudo apt remove portato`
uninstalls it and leaves models and settings in place.

## Voice input in Chat and Work

With the local engine running, click the microphone beside Send and speak.
Click **Finish**, check the text, then insert it. Nothing is sent to the
conversation by itself. A clip ends after two minutes.

- **Dictate** cleans up what you said, **Translate** puts it into another
  language, and **Rewrite** treats it as an instruction. You can change your
  choice while you speak.
- Select part of your draft first to clean up, translate or rewrite that part.
  You can click or type in another part while you speak. With no selection, the
  panel can work on the whole draft. The result replaces the selection or the
  draft, and Undo brings the old text back.
- The text model is the one selected in the composer. Without one, your words
  go in as you said them.
- If a step fails, your recording and the recognized words stay in the panel:
  **Try again** repeats only that step. Closing the panel deletes them.
- **Esc** cancels. After ten seconds of speech, or when a text waits for your
  review, the panel asks you to press it again within five seconds, so one wrong
  key does not delete your words. While you type in the draft, Esc does nothing
  to the panel.
- You can open another conversation while Portato works. The panel stays, and
  the text goes into the draft you see.
- If you hide or minimize the window or lock the screen while you speak, the
  microphone turns off at once and Portato works with the part it has. On Linux
  a locked screen does not end the recording: it stops after two minutes.
- **Voice settings** holds your main language, the speech model, a vocabulary,
  your own rules for each action (they add to the built-in ones), and whether
  long dictation gets lists and paragraphs. Portato remembers them on this
  device.
- **Main language** is the language you speak. With Chinese, Cantonese, Japanese
  or Korean, Portato tells it to the speech model, and speech in another
  language can come back translated. Change it before you dictate in English.

Recording needs a speech model. The Models page does not have one yet, so add
Qwen3-ASR with two commands, then restart the engine:

```bash
~/.mlx-node/bin/mlx download model -m Qwen/Qwen3-ASR-1.7B-hf -o ~/Downloads/qwen3-asr-1.7b-hf
~/.mlx-node/bin/mlx convert -i ~/Downloads/qwen3-asr-1.7b-hf -o ~/.mlx-node/models/qwen3-asr-1.7b -d bfloat16
```

Download it outside the models folder, as above. The engine can only read the
converted copy.

Speech and text are processed on this device. The panel is not available while
you use a remote host, and it does not record audio from other apps. The text
steps follow the [Voxt workflow](../asr/README.md#dictation-workflow).

## Coding Agents

The **Coding Agents** page is hidden for now (not feature complete): it has no menu entry.

The page lets other agents delegate GitHub
work to `mlx delegate github`. The app includes the CLI and runs it with Electron's
bundled Node runtime; users do not need npm or a separate Node installation. At
launch it creates `~/.mlx-node/bin/mlx` (`mlx.cmd` on Windows), verifies delegation
support, and repairs its target after the app moves or updates. It never overwrites a foreign command
at that location or changes shell startup files or an existing global `mlx`.

Setup writes the launcher's quoted absolute path into the routing prompt, so
coding agents can invoke it regardless of their terminal/editor `PATH`. The
launcher executes in the caller's process tree and preserves its permissions.
Authenticate the [GitHub CLI](https://cli.github.com/) before delegating GitHub work.

Successful command checks persist in `~/.mlx-node/cli-verification.json` across
app restarts. Unchanged runtime files use a cheap metadata check; changed metadata
triggers a content hash, and only different content or permissions require another
command probe. Failed probes remain retryable. The cache stores hashes in an
owner-only file and never skips checking that the launcher and runtime still exist.

`mlx delegate` uses the same prompt-and-exit runtime as `mlx agent --print`,
including its model settings, inference cache, metrics, and saved sessions.
It has a focused worker prompt, read/bash tools, and inherits Codex's process
permissions when launched by Codex. Permission or authentication blockers return
a handoff without recursive subagents. Delegated sessions appear on **Sessions**.
The CLI owns its model process.

The page reads each global instruction file and looks for this block:

```
<!-- portato managed instructions: begin -->
…delegation instructions…
<!-- portato managed instructions: end -->
```

| File contents                                         | Status        |
| ----------------------------------------------------- | ------------- |
| No markers                                            | Not installed |
| Block matches the current instructions                | Installed     |
| Block has other content                               | Needs update  |
| Incomplete or repeated markers, or an unreadable file | Error         |

**Install** appends the block after a blank line and keeps the rest of the file.
**Update** replaces only the text between the markers. Text outside the markers
is never changed, and delegation wording there does not count as installed. Fix
an error by hand, then check again.
Start a new coding-agent session after setup.

The page needs an installed local model and a working app command. Without a
model it links to **Models**. If command setup fails, it shows the reason and
**Retry setup**. Opening or focusing the page reads the files again, and an idle
page refreshes every 30 seconds.

Supported native global files:

| Agent       | File                                                                              |
| ----------- | --------------------------------------------------------------------------------- |
| Claude Code | `~/.claude/CLAUDE.md` (`CLAUDE_CONFIG_DIR` supported)                             |
| Codex       | `~/.codex/AGENTS.md`, or a nonempty `AGENTS.override.md` (`CODEX_HOME` supported) |
| Grok        | `~/.grok/AGENTS.md` (`GROK_HOME` supported)                                       |

Project instructions, imported files and Grok's optional Claude compatibility
sources are outside this check. Grok may already read a Claude installation
through that compatibility layer; in that case a second native installation is
unnecessary. See [Grok's instruction discovery rules](https://github.com/xai-org/grok-build/blob/main/crates/codegen/xai-grok-pager/docs/user-guide/12-project-rules.md).

Instruction contents stay on this Mac.

## Updates

Signed stable builds check for updates at launch and every six hours. Updates download
in the background. Use **Restart to Update…** in the tray or application menu when
you are ready to stop inference and restart. A downloaded update also applies the
next time you launch the app after quitting normally.

On Linux the stable `.deb` build checks `latest-linux-arm64.yml` on the same schedule but
never downloads or installs anything itself, and there is no **Restart to Update…**. When a
newer release exists, the tray shows **Download Portato &lt;version&gt;…**, which opens that
release's GitHub page. Download the `.deb` there and install it over the old one with
`sudo apt install ./Portato-<version>-linux-arm64.deb`, then restart the app.

The same menu offers **Check for Updates…**, download progress, and a retry action if
an update fails. Models, sessions, and settings stay in their existing data directories.
Development, unsigned, and prerelease builds do not check the public update feed.

Versions released before this updater was added need one manual installation of a
release that includes it.

## Release artifacts

The [desktop release workflow](../../.github/workflows/desktop-release.yml) produces:

- `Portato-<version>-arm64.dmg` for installation.
- `Portato-<version>-darwin-arm64.zip` for automatic updates.
- `Portato-<version>-darwin-arm64.zip.blockmap` for differential downloads.
- `latest-mac.yml` with the update version, archive size/hash, minimum macOS, and rollout percentage.
- `Portato-<version>-linux-arm64.deb` for NVIDIA DGX Spark: the Electron app under
  `/opt/Portato`, the Linux addon with its NVRTC headers, and the bundled agent. It
  depends on Electron's system libraries and BLAS/LAPACK, not on CUDA packages. The
  `linux` job builds it on `ubuntu-22.04-arm` with
  `yarn workspace @mlx-node/desktop package:linux --app-version <version> --release`
  and runs `scripts/verify-linux-bundle.ts`; `linux-smoke` installs it on a fresh
  `ubuntu-24.04-arm` with only the CUDA runtime libraries, launches it headless with
  its sandbox, and removes it. Both run in a dry run from any branch.
- `latest-linux-arm64.yml` with the `.deb` version, size/hash, and rollout percentage.
- `Portato-<version>-win32-arm64-setup.exe`, a per-user Windows ARM64 NSIS
  installer (installs `Portato.exe`, the native addon, the bundled agent, CUDA/cuDNN/OpenBLAS DLLs,
  and MLX's CCCL, CuTe and CUTLASS headers with `cuda_runtime.h` and
  `cuda_runtime_api.h` to `%LOCALAPPDATA%\Programs\Portato` with Start Menu and
  Desktop shortcuts and Add/Remove Programs registration; supports `/S` silent
  install/upgrade). No in-app automatic update feed is used on Windows. The other
  CUDA headers come from NVRTC 13.4 itself: the first process that loads the addon
  writes them to `%USERPROFILE%\.cache\mlx-node\nvrtc-headers\<version>-<files>-<bytes>`
  (about 20 MB, kept across upgrades and uninstall) and points `CUDA_HOME` there.
  Packaging fails when the shipped NVRTC is older than 13.3, which has no such
  headers. When the
  `ES_USERNAME`, `ES_PASSWORD`, `CREDENTIAL_ID` and `ES_TOTP_SECRET` secrets are
  set, every `.exe`, `.dll` and `.node` without an existing valid, timestamped
  signature (NVIDIA's DLLs already carry one), `Uninstall.exe`, and the final
  setup `.exe` are Authenticode-signed and timestamped through SSL.com eSigner
  (via pinned `CodeSignTool` v1.3.2); without them the installer ships unsigned,
  with a warning. eSigner bills per signed file, so each signed run keeps its signed
  third-party files and agent as the `mlx-node-desktop-windows-signed-binaries-1`
  artifact (90 days), and the next one reuses each copy whose signature is still good
  and whose content is the same (`scripts/reuse-signed.ts`). To sign everything again,
  raise the number in `SIGNED_BINARIES_ARTIFACT` in the workflow.

Stable Windows ARM64 builds also produce two workflow artifacts (kept off GitHub Releases):

- `mlx-node-desktop-windows-arm64-msix`: unsigned `Portato-<version>-win32-arm64.msix`
  for Microsoft Store Partner Center ingestion.
- `mlx-node-desktop-winget-manifests`: WinGet 1.12.0 multi-file manifests pointing at
  the GitHub Release `win32-arm64-setup.exe` installer.

Stable tagged releases also mirror the macOS `.dmg` and Linux ARM64 `.deb` installers to
Cloudflare R2 at `https://dl.portato.si/portato/<tag>/Portato-<version>-arm64.dmg` and
`https://dl.portato.si/portato/<tag>/Portato-<version>-linux-arm64.deb`, and update
`https://dl.portato.si/portato/latest` monotonically once both uploaded object sizes are
verified. The `r2` job uses the optional `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`, and
`R2_ENDPOINT` secrets from the `desktop-release` environment (all three, or none to skip
with a warning).

## Microsoft Store (Windows ARM64 MSIX)

Stable `package:windows` runs invoke the Windows SDK's `MakePri.exe` and `MakeAppx.exe`
to produce `Portato-<version>-win32-arm64.msix` using the Partner Center Store identity
`LongYinan.Portato` (reserved Store display name `Portato`, `runFullTrust`, `microphone`
for voice input, `arm64`, `Windows.Desktop` `MinVersion="10.0.26100.0"`, and
`Microsoft.VCLibs.140.00.UWPDesktop`).
Because Microsoft Store Partner Center rejects packages whose `<Identity Version>` starts
with `0.` (Major must be `1..65535`, Minor/Build `0..65535`, Revision `0`), each stable
semver `MAJOR.MINOR.PATCH` (`MAJOR <= 65534`) is mapped to Store identity version
`(MAJOR + 1).MINOR.PATCH.0` (for example, `0.0.21` → `1.0.21.0`, `0.1.0` → `1.1.0.0`,
`1.0.0` → `2.0.0.0`) so Store versions stay strictly monotonic across `0.x` and `1.x+`.
Prerelease and `+build` versions skip MSIX packaging because the Microsoft Store forbids
prerelease identifiers and build metadata. Pass `--skip-msix` for local portable-only
builds, or override identity fields via `MSIX_IDENTITY_NAME`, `MSIX_PUBLISHER`,
`MSIX_PUBLISHER_DISPLAY_NAME`, and `MSIX_DISPLAY_NAME`.

Stable tagged **Desktop Release** runs submit that `.msix` to Partner Center automatically
after the GitHub Release is published (the `ms-store` job, in parallel with WinGet).
The job uses `microsoft/microsoft-store-apppublisher` and the repository secrets
`PARTNER_CENTER_TENANT_ID`, `PARTNER_CENTER_SELLER_ID`, `PARTNER_CENTER_CLIENT_ID`,
and `PARTNER_CENTER_CLIENT_SECRET` (Entra app with the Manager role). It never runs
on pull requests, forks, dry runs, or prerelease versions. Partner Center signs the
package with Microsoft's Store certificate during ingestion. The unsigned `.msix`
is intentionally excluded from GitHub Releases because Windows refuses to sideload
unsigned packages.

Disclose the runtime system requirements in the Partner Center Store listing:
Windows 11 24H2 (OS build `26100` or newer) on ARM64 and an NVIDIA RTX Spark GPU
with NVIDIA R615+ drivers (required by CUDA 13.4 on Windows on Arm). A first-time
listing change (screenshots, description, system requirements) is still done in
Partner Center; this job publishes package updates only.

When running inside a Store MSIX container (`process.windowsStore === true`), the app
disables in-app auto-updates, hides update menu items, and disables external `mlx agent`
binary downloads/updates so updates flow exclusively through the Microsoft Store. The package
ships the agent itself (`resources/native/mlx-agent.exe` and its `.tag`, written by
`scripts/fetch-agent.ts` before `package:windows`), and packaging fails without it. An older
agent in `~/.mlx-node/bin` from another install does not replace it: the newer one runs.

## WinGet (Windows Package Manager)

WinGet distributes the `Portato-<version>-win32-arm64-setup.exe` release asset as a
per-user Nullsoft (`nullsoft`) installer (`%LOCALAPPDATA%\Programs\Portato`).

For the one-time initial submission to `microsoft/winget-pkgs`:

1. Download the `mlx-node-desktop-winget-manifests` artifact from a stable release run,
   or generate the manifests locally (pass `--tag <release-tag>` if the GitHub release
   tag omits the default `v` prefix):

   ```bash
   yarn workspace @mlx-node/desktop winget:manifests \
     --version <version> \
     --installer packages/desktop/out/Portato-<version>-win32-arm64-setup.exe
   ```

2. Copy the generated `manifests/<letter>/<Publisher>/<App>/<version>/` directory into
   a fork of `microsoft/winget-pkgs`, verify with `winget validate --manifest <dir>`,
   and open the initial PR.

For automatic WinGet PRs on every subsequent stable release, configure the repository
secret `WINGET_TOKEN` (a GitHub PAT with `public_repo` scope) and optionally set the
`WINGET_PACKAGE_ID` repository variable (defaults to `LongYinan.Portato`). Once the
GitHub release is published (even if the subsequent Homebrew cask bump fails), the
workflow's `winget` job installs a pinned, SHA-256-verified Komac binary in a
credential-free step, then runs `komac update <package-id> --version <version> --urls <exact-release-tag-installer-url>|arm64 --submit`
with `WINGET_TOKEN` scoped strictly to that submission step via `GITHUB_TOKEN`.

The macOS DMG and update ZIP contain the same Developer ID signed, notarized, and stapled app. The ZIP is
created after stapling, then extracted to verify its signature, ticket, and version
before publication. Dry runs build and verify the macOS and Windows artifacts but
skip notarization, GitHub Release uploads, WinGet, and Microsoft Store
publishing.

The app uses [electron-updater](https://www.electron.build/v26/docs/features/auto-update/)
with public GitHub Releases. macOS installation still uses Squirrel.Mac. Keep the
update ZIP name (`Portato-<version>-darwin-arm64.zip`), the userData folder name (`mlx-node`),
bundle ID `ai.mlxnode.desktop`, and Developer ID signing identity
consistent across releases. No additional update server, client token, or signing
secret is needed. Packaging includes `Contents/Resources/app-update.yml` before signing.

The release workflow generates blockmaps from the final ZIP using electron-builder's
build-time library; it does not replace our packager or ship that library in the app.
The updater reuses a previously cached ZIP where possible and falls back to a full
download when the cache or blockmaps are unavailable. The first update normally
downloads the complete ZIP. Retain old ZIPs and blockmaps on their original releases.

Updates default to a 100% rollout. Set the repository variable
`DESKTOP_UPDATE_STAGING_PERCENTAGE` to an integer from 0 to 100 before a release
to limit automatic offers; the manual workflow has a matching input. To expand or
pause an existing rollout, edit only `stagingPercentage` in that release's
`latest-mac.yml` and replace the manifest asset. Keep all archive hashes and URLs
unchanged. Clients keep a persistent rollout ID, so increasing the percentage
includes the earlier group. A rollout change does not undo installed updates;
publish a higher fixed version to repair a bad release. Beta-channel selection is
not enabled in the desktop UI.

Packaging stamps update eligibility into the staged app manifest before signing;
the source manifest does not enable updates. The release tag, desktop manifest,
bundle version, DMG filename, ZIP filename, and update metadata must agree. The
workflow verifies that the ZIP, blockmap, DMG, and manifest are fully uploaded
before publishing the draft release.

Push the version tag to start a release. The workflow creates or resumes a draft,
builds from the tagged commit, and publishes only after signing, notarization,
all uploads, and main-branch CI for that exact commit succeed. The publication
step waits up to three hours for the latest `ci.yml` push run on `main`; failed,
cancelled, or missing CI cannot publish an update. Keep release notes in a draft;
do not publish through the GitHub release editor first. A failed build leaves the draft hidden
from updater clients, and existing published releases are never overwritten.

To retry a failed release, rerun its workflow or dispatch **Desktop Release** with
`dry_run=false` and its existing `release_tag`. The dispatch checks out that tag.
Dry runs default to `true`, build the selected ref, and make no release changes;
an optional tag input validates the planned version without requiring the tag yet.

Before the first production rollout, verify an upgrade between signed releases,
including normal quit without relaunch, **Restart to Update…**, active inference,
and a failed differential download falling back to the full ZIP.
