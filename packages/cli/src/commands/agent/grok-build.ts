/**
 * Grok Build launcher for `mlx agent` / `mlx delegate`.
 *
 * The forked Grok Build binary (`mlx-agent`, built from the `mlx` branch of
 * github.com/mlx-node/grok-build) is a standalone Rust TUI. It does not embed
 * MLX — it talks to a local inference host over HTTP, exactly like
 * `mlx serve`. Boot contract:
 *
 *   mlx agent ──spawn──> mlx serve --port 0 --auth-token <token>
 *              ──spawn──> mlx-agent  (env: GROK_MODELS_BASE_URL=<serve url>,
 *                                     XAI_API_KEY=<token>)
 *
 * The binary's own defaults already point at 127.0.0.1:8080/v1 — the env vars
 * just pin the ACTUAL ephemeral port of the server we spawned. The auth token
 * travels as the sampling bearer (`XAI_API_KEY` feeds BYOK credential
 * resolution and the /v1/models prefetch), and the server accepts
 * `authorization: Bearer <token>`.
 *
 * Both children are killed when `mlx agent` exits; neither inherits stdio
 * except the agent binary, which takes over the terminal.
 */

import { spawn, type ChildProcess, type SpawnOptions } from 'node:child_process';
import { createHash, randomBytes } from 'node:crypto';
import {
  existsSync,
  mkdirSync,
  readdirSync,
  realpathSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
  type Stats,
} from 'node:fs';
import { connect, createServer, type Server } from 'node:net';
import { homedir, tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { gunzipSync } from 'node:zlib';

import {
  agentBinName,
  type AgentInstallProbe,
  compareReleaseTags,
  findRepoRoot,
  isReleaseTag,
  managedAgentBinPath,
  MLX_AGENT_BIN_ENV,
  MLX_AGENT_MIN_RELEASE,
  probeAgentInstall,
  readAgentTag,
  releasePin,
} from '@mlx-node/agent/binary';
import { agentConfigDir, GROK_BUILD_ENV_REMOVED, LOOPBACK_CONNECT_ATTEMPTS } from '@mlx-node/agent/paths';
import { AGENT_HOST_THINKING } from '@mlx-node/server/host/agent-thinking';
import { idleReleaseText } from '@mlx-node/server/host/idle-release';
import {
  PERSIST_PAGED_CACHE_DEFAULT,
  PERSIST_WHOLE_PROMPT_FLAG,
  persistPagedCacheFlag,
  resolvePersistPagedCache,
  type PersistPagedCache,
} from '@mlx-node/server/host/persist-cache';
import { STOP_MS } from '@mlx-node/server/supervision';

import { createDelegateOutputGuard, type DelegateOutputMode } from '../delegate-output.js';
import { withLoopbackNoProxy } from '../loopback-env.js';

/** Release repo the prebuilt binary downloads from. */
export const MLX_AGENT_RELEASE_REPO = 'mlx-node/grok-build';

/** Options for {@link launchGrokAgent}. */
export type GrokAgentLaunchOptions = GrokAgentLaunchBase &
  (
    | { needsServer: false; persistPagedCache?: never }
    | {
        /**
         * Whether to spawn `mlx serve` before the agent. The CALLER decides from
         * its value-aware argv scan — the launcher must never rescan `argv`
         * itself: a `--help`-looking token inside another option's value slot
         * (`--system-prompt-override --help`) is data, not a one-shot.
         */
        needsServer?: true;
        /**
         * The paged KV disk cache for the spawned `mlx serve`, resolved here
         * against this process's env and passed as an explicit
         * `--persist-cache` / `--no-persist-cache`. Omitted ⇒
         * {@link PERSIST_PAGED_CACHE_DEFAULT} (on). The serve argv always
         * carries `--persist-whole-prompt`.
         */
        persistPagedCache?: PersistPagedCache;
      }
  );

interface GrokAgentLaunchBase {
  /** Args forwarded to the agent binary verbatim (already default-injected). */
  argv: string[];
  /** Models directory for the spawned `mlx serve` (host resolves env/config itself when omitted). */
  modelsDir?: string;
  /** Discovered model the spawned `mlx serve` starts loading at boot (`--preload`). */
  preloadModel?: string;
  /** K/V cache format the spawned `mlx serve` loads with (`--kv-format`). */
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  /** Metal memory budget in bytes the spawned `mlx serve` plans with (`--max-memory`). */
  maxMemoryBytes?: number;
  /** Context token limit the spawned `mlx serve` loads with (`--max-context`). */
  maxContextTokens?: number;
  /** Decode share the spawned `mlx serve` loads with (`--decode-share`). */
  decodeShare?: number;
  /** Seconds without a request before the spawned `mlx serve` frees the weights (`--idle-release`); `Infinity` = off. */
  idleReleaseSeconds?: number;
  /** SSD state tier quota the spawned `mlx serve` loads with (`--max-cache-disk`, its native text). */
  cacheDisk?: string;
  /** The persistent state tier's root (`--cache-dir`). */
  cacheDir?: string;
  /** Test seam: custom spawn for the agent binary. */
  spawnAgent?: (bin: string, argv: string[], opts: SpawnOptions) => ChildProcess;
  /** Test seam: custom spawn for `mlx serve`. */
  spawnServe?: (argv: string[], opts: SpawnOptions) => ChildProcess;
  /** Test seam: how long to wait for `GET /health` before failing (default 30s). */
  serveReadyTimeoutMs?: number;
  /** Test seam: `GET /health` poll interval while the preload runs (default 250 ms). */
  preloadPollMs?: number;
  /** Test seam: how long a signaled serve may take to exit before SIGKILL. */
  serveStopGraceMs?: number;
  /** Test seam: serve URL already running — skip spawning `mlx serve`. */
  serveUrl?: string;
  /** Test seam: serve auth token to use with `serveUrl`. */
  serveToken?: string;
  /** Extra environment variables layered onto the spawned `mlx-agent` process. */
  extraEnv?: Readonly<Record<string, string>>;
  /**
   * When set (used by `mlx delegate`), inspect `mlx-agent` stdout so blocked,
   * cancelled, or empty turns exit non-zero with a stderr diagnostic instead of
   * silently exiting 0.
   */
  outputGuard?: DelegateOutputMode;
}

/**
 * Locate the agent binary, in priority order:
 *   1. `$MLX_AGENT_BIN` — developer / vendored-build override.
 *   2. `<repo>/grok-build/target/release/mlx-agent` — `yarn build:agent` output.
 *   3. `$MLX_AGENT_TAG` pin — exactly that release, ahead of bundled/latest:
 *      the managed cache hit, else the bundled binary when its stamped tag
 *      matches the pin, else a download into the cache.
 *   4. `…/Contents/Resources/native/mlx-agent` — bundled inside the packaged app.
 *   5. `~/.mlx-node/bin/<tag>` — the downloaded prebuilt the `.tag` pointer
 *      names (legacy: unversioned `~/.mlx-node/bin/mlx-agent`).
 *   6. Download a prebuilt release tarball into (5), then use it.
 */
export async function resolveAgentBinary(
  repoRoot = findRepoRoot(),
  env = process.env,
  homeDir: string = homedir(),
): Promise<string> {
  const managed = managedAgentBinPath(homeDir);
  const probe = probeAgentInstall(repoRoot, env, homeDir, undefined, writeLeaseMarker);
  const probed = probe.path;
  // Pass the caller's pin through explicitly: resolveReleaseCandidates reads
  // process.env, which can diverge from the env this call probed under.
  const pin = releasePin(env);
  // A fresh download holds the lock until installAgentRelease returns,
  // then releases it — a concurrent updater's sweep can still delete the
  // new binary before the launcher finishes serve startup and spawns
  // (a same-tag retry keeps only its tag + the previous pointer). Same
  // rule as the probe: no managed path leaves this function unleased.
  const download = async (): Promise<string> => {
    let path = await downloadAgentBinary(managed, pin, env);
    if ((await leasePinnedManaged(managed, path)) === undefined) {
      // Swept before the lease landed — retry once, then trust the result:
      // a third party outpacing two consecutive downloads is pathological,
      // and spawn fails ENOENT just as it would without this fix.
      path = await downloadAgentBinary(managed, pin, env);
      await leasePinnedManaged(managed, path);
    }
    return path;
  };
  if (probed === undefined) return download();

  // Any managed path — pinned or pointer-resolved — is leased under the
  // install lock before it is returned: the launcher spawns it only after
  // serve startup, and an updater's sweep between probe and spawn can
  // delete it (a fallback install keeps only its tag + the previous
  // pointer). env/bundled/vendored paths are exempt: no sweep touches
  // files outside the managed cache.
  if (probe.source !== 'managed') return probed;
  // Swept between probe and lock → download. The lock is released inside
  // the helper first: downloadAgentBinary acquires it itself.
  return (await leasePinnedManaged(managed, probed)) ?? download();
}

/**
 * Serialize a cached managed binary's lease against the install sweep and
 * confirm it survived until the locked re-verify. Applies to pinned AND
 * unpinned resolves: the probe's unlocked lease can be missed by a sweep
 * that snapshotted the directory just before it — and can lose the binary
 * outright — so every caller that retains a managed path (the launcher
 * above, the evals harness) must run this before trusting it. Returns the
 * path, or undefined when a sweep deleted it first and the caller must
 * download or abort.
 */
export async function leasePinnedManaged(managed: string, probed: string): Promise<string | undefined> {
  await acquireInstallLock(`${managed}.lock`);
  let survived = false;
  try {
    survived = existsSync(probed);
    if (survived) writeLeaseMarker(probed);
  } finally {
    releaseInstallLock(`${managed}.lock`);
  }
  return survived ? probed : undefined;
}

/** Public R2 mirror of the release assets — Cloudflare edge, much faster than GitHub. */
const MLX_AGENT_R2_BASE = 'https://dl.portato.si';
/** The R2 key holding the newest release tag, written by the release pipeline. */
const MLX_AGENT_LATEST_KEY = 'latest';

/**
 * The platform's release asset for `tag`. Linux releases are `arm64`
 * musl-only (the static binary runs on gnu and musl hosts alike), and macOS
 * releases require Apple Silicon (`arm64`), starting with
 * {@link MLX_AGENT_MIN_RELEASE}.
 */
export function agentAssetName(
  tag: string,
  platform: NodeJS.Platform = process.platform,
  arch: NodeJS.Architecture = process.arch,
): string {
  if (platform === 'darwin' && arch !== 'arm64') {
    throw new Error(
      `mlx-agent requires Apple Silicon (arm64) on macOS; Intel macOS (${arch}) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`,
    );
  }
  if (platform !== 'darwin' && platform !== 'win32' && arch !== 'arm64') {
    throw new Error(
      platform === 'linux'
        ? `mlx-agent requires arm64 on Linux; Linux (${arch}) is not supported starting with ${MLX_AGENT_MIN_RELEASE}.`
        : `mlx-agent does not support ${platform} (${arch}) starting with ${MLX_AGENT_MIN_RELEASE}.`,
    );
  }
  const os = platform === 'darwin' ? 'macos' : platform === 'win32' ? 'windows' : 'linux-musl';
  const cpu = arch === 'arm64' ? 'aarch64' : 'x86_64';
  return `mlx-agent-${tag}-${os}-${cpu}.tar.gz`;
}

/**
 * Ordered download candidates, NEWEST verified first: the `MLX_AGENT_TAG`
 * override alone (a pin requests exactly one release), then the R2
 * `latest` pointer and GitHub's /releases/latest — each only when it
 * verifies installable — sorted by version so mirror order never outranks
 * a newer release, then the baked minimum as the last resort.
 * Fork releases can ship at any cadence and a CLI rebuild picks them up
 * with no pin bump.
 */
async function resolveReleaseCandidates(env: NodeJS.ProcessEnv = process.env): Promise<string[]> {
  agentAssetName(MLX_AGENT_MIN_RELEASE);
  const pin = releasePin(env);
  if (pin !== undefined) return [pin];
  const candidates: string[] = [];
  // A candidate must be a well-formed tag at/above the floor and not
  // already queued — the R2 pointer usually names the same tag GitHub
  // calls latest.
  const usable = (tag: string | undefined): tag is string =>
    tag !== undefined &&
    !candidates.includes(tag) &&
    isReleaseTag(tag) &&
    compareReleaseTags(tag, MLX_AGENT_MIN_RELEASE) >= 0;

  try {
    const res = await fetch(`${MLX_AGENT_R2_BASE}/${MLX_AGENT_LATEST_KEY}`, {
      cache: 'no-store',
      signal: AbortSignal.timeout(10_000),
    });
    if (res.ok) {
      // The tag pointer is a handful of bytes — cap the buffered body so a
      // hostile mirror cannot stream an unbounded response before the
      // GitHub fallback gets a chance.
      const body = await readCappedBody(res, MAX_META_RESPONSE_BYTES);
      const tag = body?.toString('utf-8').trim();
      // Syntax alone is not enough: a stale or rolled-back pointer can name
      // a release below this CLI's floor, and a misconfigured mirror can
      // point at a tag whose checksum is empty/malformed or whose archive
      // never shipped — accepting it would send downloadAgentBinary to a
      // dead end. Only a tag whose download can verify end-to-end is a
      // candidate; anything else falls through to GitHub's own latest.
      if (usable(tag) && (await releaseInstallable(tag, agentAssetName(tag)))) candidates.push(tag);
    }
  } catch {
    // fall through to GitHub
  }

  try {
    const res = await fetch(`https://api.github.com/repos/${MLX_AGENT_RELEASE_REPO}/releases/latest`, {
      headers: { Accept: 'application/vnd.github+json' },
      signal: AbortSignal.timeout(10_000),
    });
    if (res.ok) {
      const body = await readCappedBody(res, MAX_META_RESPONSE_BYTES);
      const tag =
        body !== undefined ? (JSON.parse(body.toString('utf-8')) as { tag_name?: string }).tag_name?.trim() : undefined;
      // Same gate as the mirror: a mid-publish latest whose assets are
      // still uploading must not win over an older, complete release.
      if (usable(tag) && (await releaseInstallable(tag, agentAssetName(tag)))) candidates.push(tag);
    }
  } catch {
    // fall through to the baked minimum
  }

  // Mirror order is not version order: a stale-but-valid R2 pointer must
  // not outrank a newer GitHub latest — the NEWEST verified tag is what
  // `latest` means, with the rest kept as fallbacks.
  candidates.sort((a, b) => compareReleaseTags(b, a));
  if (!candidates.includes(MLX_AGENT_MIN_RELEASE)) candidates.push(MLX_AGENT_MIN_RELEASE);
  return candidates;
}

/**
 * Which release tag to download — the newest installable candidate. All
 * consumers (`mlx agent update` status, the desktop fetch step) get the
 * mirror-verification semantics for free.
 */
export async function resolveReleaseTag(): Promise<string> {
  const candidates = await resolveReleaseCandidates();
  return candidates[0] ?? MLX_AGENT_MIN_RELEASE;
}

/**
 * Byte cap for metadata fetches (the `latest` tag pointer, `.sha256`
 * checksums, the releases API reply): a valid payload is a few KB, so
 * anything bigger is a hostile or misconfigured mirror — `res.text()` /
 * `res.json()` would otherwise buffer an unbounded body before the
 * fallback gets a chance.
 */
const MAX_META_RESPONSE_BYTES = 64 * 1024;

/**
 * Read a response body with a hard byte ceiling. A truthful oversized
 * Content-Length short-circuits without reading; a lying or absent one is
 * caught mid-stream and the reader is cancelled. Returns undefined when
 * the body exceeds `cap` so the caller falls through to the next source.
 */
async function readCappedBody(res: Response, cap: number): Promise<Buffer | undefined> {
  if (res.body === null) return Buffer.alloc(0);
  const declared = Number(res.headers.get('content-length'));
  if (Number.isFinite(declared) && declared > cap) return undefined;
  const chunks: Buffer[] = [];
  let total = 0;
  let over = false;
  const reader = res.body.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (total > cap) {
        over = true;
        break;
      }
      chunks.push(Buffer.from(value));
    }
  } finally {
    if (over) {
      reader.cancel().catch(() => {});
    }
  }
  return over ? undefined : Buffer.concat(chunks);
}

async function fetchText(url: string): Promise<string | undefined> {
  try {
    const res = await fetch(url, { redirect: 'follow', signal: AbortSignal.timeout(15_000) });
    if (!res.ok) return undefined;
    const body = await readCappedBody(res, MAX_META_RESPONSE_BYTES);
    if (body === undefined) return undefined;
    return body.toString('utf-8').trim();
  } catch {
    // caller falls through
  }
  return undefined;
}

/** How long a single archive-body fetch may run before we try the next mirror. */
const ARCHIVE_FETCH_TIMEOUT_MS = 120_000;
/**
 * Hard cap on archive bytes buffered before verification — the digest is
 * only checked AFTER the body lands, so an unbounded `arrayBuffer()` lets a
 * misconfigured or hostile mirror exhaust the CLI's memory inside the fetch
 * timeout. Well above the ~100MB binary; also the ceiling `tar`'s own
 * `maxBuffer` assumes.
 */
const MAX_AGENT_ARCHIVE_BYTES = 256 * 1024 * 1024;

/**
 * The checksum is fetched ONLY from the GitHub release — the trust anchor —
 * while the archive itself may come from either mirror. Fetching
 * `${mirror}.sha256` would let a compromised R2 object pair a tampered
 * tarball with a tampered digest; GitHub is what the release pipeline
 * publishes first and what our credentials write. A mirror that cannot
 * produce bytes matching the GitHub checksum simply loses the race.
 *
 * Returns the normalized hex digest, or undefined: a 404, an empty sidecar,
 * or a body with no 64-hex token (error page, truncated write) is not a
 * checksum, and callers must treat the release as unverifiable rather than
 * carry junk into the digest comparison. Accepts both the bare digest the
 * pipeline writes and the `sha256sum` `<hex>[ *]<name>` form.
 */
/**
 * Parse a `.sha256` sidecar into its digest: the bare 64-hex token the
 * pipeline writes, or `sha256sum`'s `<hex>[ *]<name>` form. Anything else
 * — error page, truncated write, a hex run embedded in prose — is not a
 * checksum, so callers treat the release as unverifiable rather than
 * carry junk into the digest comparison.
 */
function parseChecksumBody(body: string): string | undefined {
  // The digest is always the FIRST token in every supported layout; take
  // it character-precisely and require what follows to be whitespace/end.
  if (body.length < 64) return undefined;
  const hex = '0123456789abcdefABCDEF';
  for (let i = 0; i < 64; i++) {
    if (!hex.includes(body[i]!)) return undefined;
  }
  const rest = body.slice(64);
  // Bare digest (possibly newline/space-terminated), or `sha256sum`'s
  // ` *name` / `  name` — either way the next char must be whitespace.
  if (rest.length > 0 && rest[0] !== ' ' && rest[0] !== '\t' && rest[0] !== '\n' && rest[0] !== '\r') {
    return undefined;
  }
  return body.slice(0, 64).toLowerCase();
}

async function releaseChecksum(tag: string, asset: string): Promise<string | undefined> {
  const body = await fetchText(`https://github.com/${MLX_AGENT_RELEASE_REPO}/releases/download/${tag}/${asset}.sha256`);
  return body !== undefined ? parseChecksumBody(body) : undefined;
}

/**
 * Can the archive be fetched from at least one mirror? A GET cancelled
 * after the headers lands costs a few KB at most (HEAD would do, but some
 * mirrors refuse it); presence is all this proves — the actual bytes are
 * verified against the checksum at download time.
 */
async function releaseArchiveReachable(tag: string, asset: string): Promise<boolean> {
  const urls = [
    `${MLX_AGENT_R2_BASE}/${tag}/${asset}`,
    `https://github.com/${MLX_AGENT_RELEASE_REPO}/releases/download/${tag}/${asset}`,
  ];
  for (const url of urls) {
    try {
      const res = await fetch(url, { redirect: 'follow', signal: AbortSignal.timeout(10_000) });
      res.body?.cancel().catch(() => {});
      if (res.ok) return true;
    } catch {
      // try the next mirror
    }
  }
  return false;
}

/**
 * A tag is a download candidate only when its archive exists on some
 * mirror AND a parseable checksum exists on the GitHub release — the two
 * things downloadAgentBinary will need. Missing either means this tag can
 * only fail, so resolution must not stop here. Presence is deliberately
 * all this checks: hashing a ~100MB body during resolution would tax every
 * `update --check`, and a candidate that lies about its bytes is caught by
 * the digest at download time, where the next candidate gets a turn.
 */
async function releaseInstallable(tag: string, asset: string): Promise<boolean> {
  return (await releaseChecksum(tag, asset)) !== undefined && (await releaseArchiveReachable(tag, asset));
}

/**
 * Download `mlx-agent-<tag>-<platform>-<arch>.tar.gz` and verify its SHA256
 * against the GitHub-published checksum before extracting — the desktop app
 * SIGNS these bytes, so a tampered mirror must never reach the bundle.
 * R2 mirror first, GitHub release as fallback.
 *
 * `dest` is the managed cache BASE path (`bin/mlx-agent`); the binary lands
 * at `bin/<tag>` and the `<dest>.tag` pointer flips to it last, so a running
 * previous version is never renamed over. A download servicing the
 * `MLX_AGENT_TAG` pin is a side-install: the pointer (the unpinned default
 * release) is left alone. Returns the versioned path.
 */
export async function downloadAgentBinary(
  dest: string,
  tag?: string,
  env: NodeJS.ProcessEnv = process.env,
  floor?: string,
  lockDeadlineMs?: number,
): Promise<string> {
  if (tag !== undefined) return installAgentRelease(dest, tag, await fetchAgentRelease(dest, tag), env, lockDeadlineMs);
  // Unpinned: walk the resolved candidates. Resolution already gated on a
  // parseable checksum plus a reachable archive, but that probe raced the
  // real download — a tag whose fetch/verify still fails yields to the
  // next candidate instead of dead-ending the launch. `floor` is the
  // update path's downgrade guard: a candidate at or below the installed
  // release is skipped, so a failed latest keeps the working install
  // instead of flipping the pointer backward. Launch passes no floor —
  // repairing an empty/broken cache to ANY fetchable release beats none.
  const failures: string[] = [];
  let eligible = false;
  for (const candidate of await resolveReleaseCandidates(env)) {
    if (floor !== undefined && compareReleaseTags(candidate, floor) <= 0) continue;
    eligible = true;
    let binary: Buffer;
    try {
      binary = await fetchAgentRelease(dest, candidate);
    } catch (error) {
      failures.push(`${candidate}: ${error instanceof Error ? error.message : String(error)}`);
      continue;
    }
    // Install failures (lock contention, fs errors) are not tag-specific —
    // propagating beats retrying the same failure under another tag.
    return installAgentRelease(dest, candidate, binary, env, lockDeadlineMs);
  }
  if (!eligible) {
    throw new Error(`mlx agent: no release newer than ${floor} is fetchable — the installed version was kept.`);
  }
  throw new Error(
    `mlx agent: no local binary found and the verified download failed ` +
      `(${failures.join('; ')}). ` +
      `Set ${MLX_AGENT_BIN_ENV}, or run \`yarn build:agent\` in the mlx-node repo.`,
  );
}

const TAR_BLOCK = 512;

function isZeroBlock(buf: Buffer, offset: number): boolean {
  for (let i = 0; i < TAR_BLOCK; i++) {
    if (buf[offset + i] !== 0) return false;
  }
  return true;
}

function verifyTarChecksum(header: Buffer): void {
  const raw = header.subarray(148, 156).toString('ascii').replace(/\0.*$/, '').trim();
  if (raw === '' || !/^[0-7]+$/.test(raw)) {
    throw new Error('invalid tar header checksum');
  }
  const expected = Number.parseInt(raw, 8);
  let unsigned = 0;
  let signed = 0;
  for (let i = 0; i < TAR_BLOCK; i++) {
    const byte = i >= 148 && i < 156 ? 0x20 : header[i]!;
    unsigned += byte;
    signed += byte < 128 ? byte : byte - 256;
  }
  if (expected !== unsigned && expected !== signed) {
    throw new Error('tar header checksum mismatch');
  }
}

function parseTarSize(header: Buffer): number {
  const first = header[124]!;
  if ((first & 0x80) !== 0) {
    if ((first & 0x40) !== 0) throw new Error('negative tar entry size');
    let value = BigInt(first & 0x7f);
    for (let i = 125; i < 136; i++) {
      value = (value << 8n) | BigInt(header[i]!);
    }
    if (value > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error('tar entry size overflow');
    return Number(value);
  }
  const raw = header.subarray(124, 136).toString('ascii').replace(/\0.*$/, '').trim();
  if (raw === '') return 0;
  if (!/^[0-7]+$/.test(raw)) throw new Error('invalid octal tar entry size');
  return Number.parseInt(raw, 8);
}

function parsePaxHeaders(payload: Buffer): Record<string, string> {
  const headers: Record<string, string> = {};
  let pos = 0;
  while (pos < payload.length) {
    const space = payload.indexOf(0x20, pos);
    if (space === -1) throw new Error('malformed PAX header');
    const lenStr = payload.subarray(pos, space).toString('ascii');
    if (!/^[0-9]+$/.test(lenStr)) throw new Error('malformed PAX header length');
    const len = Number.parseInt(lenStr, 10);
    if (len <= space - pos + 1 || pos + len > payload.length) throw new Error('truncated PAX header');
    const end = pos + len;
    if (payload[end - 1] !== 0x0a) throw new Error('unterminated PAX header');
    const entry = payload.subarray(space + 1, end - 1).toString('utf8');
    const eq = entry.indexOf('=');
    if (eq !== -1) headers[entry.slice(0, eq)] = entry.slice(eq + 1);
    pos = end;
  }
  return headers;
}

/**
 * Pure Node ustar/PAX single-file `.tar.gz` extractor for prebuilt agent release archives.
 * Avoids shelling out to `tar` (unavailable or BSD/GNU-divergent on Windows) and writes no temp files.
 */
export function unpackAgentTarGz(archive: Buffer): Buffer {
  const tar = gunzipSync(archive, { maxOutputLength: MAX_AGENT_ARCHIVE_BYTES + 1024 * 1024 });
  if (tar.length === 0) throw new Error('empty tar archive');

  let offset = 0;
  const globalPax: Record<string, string> = {};
  let nextPax: Record<string, string> = {};
  let extracted: Buffer | null = null;

  while (offset < tar.length) {
    if (offset + TAR_BLOCK > tar.length) throw new Error('truncated tar header');
    if (isZeroBlock(tar, offset)) break;
    const header = tar.subarray(offset, offset + TAR_BLOCK);
    verifyTarChecksum(header);
    const typeflag = header[156]!;
    const dataStart = offset + TAR_BLOCK;

    if (typeflag === 0x78 || typeflag === 0x67 || typeflag === 0x4c || typeflag === 0x4b) {
      const metaSize = parseTarSize(header);
      if (metaSize > tar.length - dataStart) throw new Error('truncated tar metadata entry');
      const paddedEnd = dataStart + Math.ceil(metaSize / TAR_BLOCK) * TAR_BLOCK;
      if (paddedEnd > tar.length) throw new Error('truncated tar metadata padding');
      const payload = tar.subarray(dataStart, dataStart + metaSize);
      if (typeflag === 0x78) {
        Object.assign(nextPax, parsePaxHeaders(payload));
      } else if (typeflag === 0x67) {
        Object.assign(globalPax, parsePaxHeaders(payload));
      }
      offset = paddedEnd;
      continue;
    }

    const paxSize = nextPax.size ?? globalPax.size;
    nextPax = {};
    let size: number;
    if (paxSize !== undefined) {
      if (!/^[0-9]+$/.test(paxSize)) throw new Error('invalid PAX size');
      size = Number(paxSize);
      if (!Number.isSafeInteger(size)) throw new Error('PAX size overflow');
    } else {
      size = parseTarSize(header);
    }

    if (size > tar.length - dataStart) throw new Error('truncated tar entry');
    const paddedEnd = dataStart + Math.ceil(size / TAR_BLOCK) * TAR_BLOCK;
    if (paddedEnd > tar.length) throw new Error('truncated tar entry padding');

    if (typeflag === 0x00 || typeflag === 0x30) {
      if (extracted !== null) throw new Error('tar archive contains multiple regular files');
      extracted = Buffer.from(tar.subarray(dataStart, dataStart + size));
    }
    offset = paddedEnd;
  }

  if (extracted === null || extracted.length === 0) {
    throw new Error('tar archive contains no file payload');
  }
  return extracted;
}

/**
 * Fetch `tag`'s archive from the mirrors and unpack it. Returns the binary
 * bytes ONLY when they hash to the GitHub-published checksum — R2 first,
 * GitHub release as fallback, either mirror's mismatch falling through to
 * the next. Throws when no mirror produces verified bytes (or a usable
 * checksum does not exist), so the caller's next candidate gets a turn.
 */
async function fetchAgentRelease(dest: string, tag: string): Promise<Buffer> {
  const asset = agentAssetName(tag);
  const urls = [
    `${MLX_AGENT_R2_BASE}/${tag}/${asset}`,
    `https://github.com/${MLX_AGENT_RELEASE_REPO}/releases/download/${tag}/${asset}`,
  ];

  const expected = await releaseChecksum(tag, asset);
  if (!expected) {
    throw new Error(`cannot verify ${asset} — its .sha256 is missing or malformed on the GitHub release`);
  }

  mkdirSync(dirname(dest), { recursive: true, mode: 0o700 });
  let tar: Buffer | null = null;
  for (const url of urls) {
    try {
      // Bounded: a mirror that stalls mid-body must not hang the launch or
      // the desktop-release fetch step — the fallback mirror is one try away.
      const r = await fetch(url, {
        redirect: 'follow',
        signal: AbortSignal.timeout(ARCHIVE_FETCH_TIMEOUT_MS),
      });
      if (!r.ok || r.body === null) continue;
      // A truthful oversized Content-Length short-circuits the stream; a
      // lying or absent one is caught by the per-chunk cap below. Either
      // way this mirror loses the race and the next one is tried.
      const declared = Number(r.headers.get('content-length'));
      if (Number.isFinite(declared) && declared > MAX_AGENT_ARCHIVE_BYTES) continue;
      const chunks: Buffer[] = [];
      let total = 0;
      let over = false;
      const reader = r.body.getReader();
      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          total += value.byteLength;
          if (total > MAX_AGENT_ARCHIVE_BYTES) {
            over = true;
            break;
          }
          chunks.push(Buffer.from(value));
        }
      } finally {
        if (over) {
          reader.cancel().catch(() => {});
        }
      }
      if (over) continue;
      const buf = Buffer.concat(chunks);
      const digest = createHash('sha256').update(buf).digest('hex');
      if (digest !== expected) continue;
      tar = buf;
      break;
    } catch {
      // fall through to the next mirror
    }
  }
  if (!tar) {
    throw new Error(`verified download failed (${asset} unavailable or checksum-mismatched on R2 and GitHub)`);
  }
  try {
    return unpackAgentTarGz(tar);
  } catch {
    throw new Error(`downloaded ${asset} but failed to unpack it`);
  }
}

/**
 * Install verified `binary` bytes for `tag` into the managed cache under
 * the install lock. Failures here are never retried with another tag —
 * they are local (lock, fs), not mirror problems.
 */
async function installAgentRelease(
  dest: string,
  tag: string,
  binary: Buffer,
  env: NodeJS.ProcessEnv,
  lockDeadlineMs?: number,
): Promise<string> {
  const versioned = join(dirname(dest), agentBinName(tag));
  const { chmodSync, renameSync, readdirSync } = await import('node:fs');
  // The staged write → pointer flip → sweep sequence runs under a lockfile:
  // two concurrent installs of different tags must not let one process'
  // sweep delete the version the other's pointer just selected. Entering
  // this section WITHOUT the lock is worse than not installing — a merely
  // suspended holder plus an unlocked waiter can interleave sweeps and
  // leave the pointer naming a deleted binary — so the lock is mandatory.
  await acquireInstallLock(`${dest}.lock`, lockDeadlineMs !== undefined ? { deadlineMs: lockDeadlineMs } : {});
  try {
    // Under the lock, a same-tag install may already be complete: two first
    // launches can download the same release concurrently, and renaming
    // over a running `<tag>.exe` on Windows fails with a sharing/access
    // error. The versioned file lands atomically, so an existing path is a
    // finished install — adopt it and only repair the pointer.
    const alreadyInstalled = existsSync(versioned);
    // A download for the MLX_AGENT_TAG pin is a SIDE-INSTALL: pinned probes
    // resolve the versioned file directly, so repointing the pointer would
    // silently change the default release for every unpinned launch (and
    // let the sweep delete the previously active binary).
    const pin = releasePin(env);
    const sideInstall = pin !== undefined && pin === tag;
    // Snapshot the pointer BEFORE the flip — it is the release unpinned
    // launches currently run, so the sweep must keep it.
    const prevPointer = readAgentTag(dest);
    // Atomic install: a sibling temp file renamed over the versioned path.
    // Truncating the live path fails ETXTBSY on Linux while an agent runs and
    // can expose a half-written binary to a concurrent launch everywhere else
    // — and on Windows a running binary cannot be replaced at all, which is
    // why installs write a NEW filename per release instead of dest itself.
    const staged = join(dirname(dest), `.mlx-agent.tmp-${process.pid}`);
    try {
      if (!alreadyInstalled) {
        writeFileSync(staged, binary, { mode: 0o700 });
        renameSync(staged, versioned);
        chmodSync(versioned, 0o700);
      }
      // The pointer flips LAST and atomically (sibling tmp + rename): probes
      // either see the old tag with its binary still on disk, or the new tag
      // with this file already in place — never a tag naming a missing
      // binary. Side-installs skip the flip: the pointer belongs to the
      // unpinned default release.
      if (!sideInstall) {
        const stagedTag = `${dest}.tag.tmp-${process.pid}`;
        try {
          writeFileSync(stagedTag, tag, { mode: 0o600 });
          renameSync(stagedTag, `${dest}.tag`);
        } catch (error) {
          rmSync(stagedTag, { force: true });
          throw error;
        }
      }
    } catch (error) {
      rmSync(staged, { force: true });
      throw error;
    }
    // A pinned side-install leaves a `<file>.lease-<pid>` marker: the pin
    // is process-local, so nothing else records that this binary is about
    // to be spawned — without it, an unpinned sweep in ANOTHER process can
    // delete the side-install between our lock release and the pinner's
    // launch, and the pinned launch fails ENOENT.
    if (sideInstall) writeLeaseMarker(versioned);
    // Old versioned binaries accumulate (~100MB each). A still-running one
    // cannot be deleted on Windows — expected; leave it for the next sweep.
    // Keep: this install's tag, the pointer's target read before AND after
    // the flip (a third party may have moved it), the env pin, and every
    // binary a live lease names — the sweep must never remove a binary a
    // launch can still resolve.
    const live = readAgentTag(dest);
    const keep = new Set([agentBinName(tag)]);
    for (const t of [prevPointer, live, pin]) {
      if (t !== undefined) keep.add(agentBinName(t));
    }
    // The unversioned base name is a legacy-install leftover: a live
    // pointer means nothing resolves it any more (probe falls back to the
    // base ONLY when the pointer is absent), so the ~100MB migrated binary
    // joins the sweep. Keep it while there is no pointer — it may still be
    // the running default — or when $MLX_AGENT_BIN selects exactly this
    // path: sweeping the user's override would break a working pin. A live
    // lease naming it protects it like any other binary.
    const baseName = basename(dest);
    const envBin = env[MLX_AGENT_BIN_ENV];
    // resolve() normalizes text but never dereferences: an override that
    // symlinks to the managed base must still count as selecting it, or
    // the sweep deletes the target and leaves the pin dangling.
    const selectsDest =
      envBin !== undefined &&
      (() => {
        try {
          return realpathSync(resolve(envBin)) === realpathSync(dest);
        } catch {
          return resolve(envBin) === resolve(dest);
        }
      })();
    const baseReclaimable = live !== undefined && !selectsDest;
    // The same protection covers an override selecting ANY managed entry:
    // an older versioned binary named by $MLX_AGENT_BIN (directly or via a
    // symlink) is just as unlaunchable when swept. External overrides live
    // outside this directory — the sweep never reaches them. Compare in
    // BOTH path spaces: realpath resolves the override's parent components
    // too (/var → /private/var on macOS), so a symlinked target matches only
    // in the canonical space while a direct path matches only textually.
    if (envBin !== undefined) {
      const dirs = new Set([dirname(dest)]);
      try {
        dirs.add(realpathSync(dirname(dest)));
      } catch {
        // managed dir itself unreadable — textual form only
      }
      const abs = resolve(envBin);
      let real = '';
      try {
        real = realpathSync(abs);
      } catch {
        // missing or dangling override — only the textual form can match
      }
      for (const p of [abs, real]) {
        if (p.length > 0 && dirs.has(dirname(p))) keep.add(basename(p));
      }
    }
    try {
      const entries = readdirSync(dirname(dest));
      const liveLeases: { entry: string; binary: string }[] = [];
      // Unix socket nodes outlive their owner; sweeping a lease removes the
      // marker AND the endpoint file (a Windows pipe name is not a file).
      // The marker unlink is identity-gated like scanMembers': a recycled
      // pid can revive this same marker (writeLeaseMarker re-advertises on
      // wx collision) between pidAlive and rmSync, and deleting it unprotects
      // a binary a live pinner is about to launch.
      const removeLease = (marker: string, baseline: Stats): boolean => {
        if (!removeIfUnchanged(marker, baseline)) return false;
        if (process.platform !== 'win32') rmSync(leaseProbePath(marker), { force: true });
        return true;
      };
      for (const entry of entries) {
        const lease = parseLeaseName(entry);
        if (lease === undefined) continue;
        const file = join(dirname(dest), entry);
        // Baseline BEFORE pidAlive so the recheck covers the whole
        // liveness→unlink window; a changed node is a live lease.
        let baseline: Stats;
        try {
          baseline = statSync(file);
        } catch {
          continue; // vanished mid-scan — nothing to sweep
        }
        if (pidAlive(lease.pid)) {
          liveLeases.push({ entry, binary: lease.binary });
        } else if (!removeLease(file, baseline)) {
          // pinner is gone — unless the marker was revived mid-scan;
          // then the lease is live and its binary is protected.
          keep.add(lease.binary);
        }
      }
      // A live pid is not ownership: the OS can have recycled it onto an
      // unrelated process, and honoring that lease pins a ~100MB binary
      // forever. Like lock members, the lease is honored only while its
      // probe endpoint ({@link leaseProbePath}) answers — the endpoint
      // dies with the real pinner. A refused marker fresher than
      // MEMBER_STALE_MS is a pinner whose endpoint is still binding, so
      // it keeps its binary until the next sweep.
      const leaseAnswers = await Promise.all(
        liveLeases.map((l) => endpointAlive(leaseProbePath(join(dirname(dest), l.entry)))),
      );
      for (const [i, { entry, binary }] of liveLeases.entries()) {
        const file = join(dirname(dest), entry);
        if (leaseAnswers[i]) {
          keep.add(binary);
          continue;
        }
        let baseline: Stats;
        try {
          baseline = statSync(file);
          if (Date.now() - baseline.mtimeMs <= MEMBER_STALE_MS) {
            keep.add(binary);
            continue;
          }
        } catch {
          // Vanished mid-probe — keep the binary; the next sweep re-decides.
          keep.add(binary);
          continue;
        }
        // An aged refusal unlinks only the probed node: a revived or
        // rebound marker is a live lease whose binary stays protected.
        if (!removeLease(file, baseline)) keep.add(binary);
      }
      for (const entry of entries) {
        if (entry === baseName ? !baseReclaimable : !entry.startsWith('mlx-agent-v')) continue;
        if (entry.includes('.lease-') || keep.has(entry)) continue;
        try {
          rmSync(join(dirname(dest), entry), { force: true });
        } catch {
          // locked by a running agent — next sweep gets it
        }
      }
    } catch {
      // cache dir unreadable — not fatal to a completed install
    }
  } finally {
    releaseInstallLock(`${dest}.lock`);
  }
  return versioned;
}

/**
 * Test seam for {@link acquireInstallLock}.
 */
export interface AcquireLockHooks {
  /** Retry deadline override (default 10s). */
  deadlineMs?: number;
}

/** True while a pid still exists (EPERM = alive, another user). */
function pidAlive(pid: number): boolean {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    return (error as NodeJS.ErrnoException).code === 'EPERM';
  }
}

/**
 * Locks this process currently holds: logical lock path → member record.
 */
const HELD_INSTALL_LOCKS = new Map<string, { server?: Server; marker: string }>();
/** Per-acquire sequence so one process's concurrent acquires get distinct tickets. */
let memberSeq = 0;
/**
 * Per-process token carried in every marker name. A pid the OS recycles can
 * collide on pid+seq with a dead owner — it cannot collide on a random
 * nonce it never knew, so a live process can never rebind a stale marker's
 * name and the sweep's unlink-by-name cannot remove a live replacement.
 */
const instanceNonce = randomBytes(5).toString('hex');

/**
 * The directory advertising lock members. Single-name locks cannot be
 * reclaimed safely — every scheme eventually has to unlink or replace a
 * name a live process may already hold — so the lock is a membership set
 * instead: each contender advertises `b-<ticket>-<pid>-<seq>-<nonce>`
 * (unix socket; marker file backed by a named pipe on Windows) and the
 * lowest ticket among live members holds, where tickets are bakery
 * numbers (`1 + max(seen)`), not pids — pids wrap, so pid order is not
 * arrival order. Nobody ever removes a name owned by a live process: the
 * nonce is drawn fresh per process, so a name a dead pid's recycled
 * successor could rebind does not exist, and deleting a stale marker by
 * name is unconditional and race-free. The directory sits under tmpdir
 * when `.lock.d` would exceed the ~104-byte socket path cap (member name
 * adds ~32 bytes).
 */
/** @internal Exported for tests; {@link acquireInstallLock} is the only production caller. */
export function lockDirPath(path: string): { dir: string; legacy: string | undefined } {
  const dir = `${path}.d`;
  if (process.platform === 'win32') return { dir, legacy: undefined };
  // Budget: `dir/b-<ticket>-<pid>-<seq>-<nonce>` must stay under the
  // ~104-byte sun_path cap (macOS reports over-long socket paths as
  // EINVAL), so an over-long `.lock.d` — a deep $HOME — is hashed into a
  // short tmpdir name. The name itself runs ~32 bytes worst case.
  if (Buffer.byteLength(dir) < 70) return { dir, legacy: path };
  const hash = createHash('sha256').update(resolve(dir)).digest('hex').slice(0, 16);
  return { dir: join(tmpdir(), `a-${hash}.d`), legacy: path };
}

/**
 * Where a marker's liveness endpoint listens. On unix the marker path IS
 * a bound socket; on Windows files cannot be bound, so each marker owns a
 * named pipe derived from its path — pipe names die with their owner,
 * which is what proves the recorded pid still holds the marker (a
 * recycled pid never created the pipe and answers refused). The hash
 * keeps names short and unique per lock+marker.
 */
/** @internal Exported for tests; {@link memberListening} probes it in production. */
export function markerProbePath(node: string): string {
  if (process.platform !== 'win32') return node;
  const hash = createHash('sha256').update(resolve(node)).digest('hex').slice(0, 32);
  return `\\\\.\\pipe\\mlx-agent-lock-${hash}`;
}

/**
 * Where a lease marker's liveness endpoint listens. The marker itself is a
 * regular file — it must exist synchronously for callers that lease inside
 * the install lock and release before the async bind finishes — so the
 * socket sits BESIDE it at `${marker}.sock`, hashed into tmpdir past the
 * ~104-byte sun_path cap (deep $HOME). Windows uses a derived named pipe
 * like {@link markerProbePath}. Either way the endpoint dies with the
 * pinner: a live pid whose endpoint refuses is a recycled pid fronting a
 * stale lease, never authoritative.
 * @internal Exported for tests; the sweep probes it in production.
 */
export function leaseProbePath(node: string): string {
  if (process.platform === 'win32') {
    const hash = createHash('sha256').update(resolve(node)).digest('hex').slice(0, 32);
    return `\\\\.\\pipe\\mlx-agent-lease-${hash}`;
  }
  const sock = `${node}.sock`;
  if (Buffer.byteLength(sock) < 100) return sock;
  const hash = createHash('sha256').update(resolve(node)).digest('hex').slice(0, 32);
  return join(tmpdir(), `mlx-agent-lease-${hash}`);
}

/** True while something accepts connections on `probe` — i.e. a live owner. */
function endpointAlive(probe: string): Promise<boolean> {
  return new Promise((res) => {
    const sock = connect(probe);
    const timer = setTimeout(() => done(true), 250); // wedged listener: assume live, never evict
    const done = (alive: boolean) => {
      clearTimeout(timer);
      sock.destroy();
      res(alive);
    };
    sock.once('connect', () => done(true));
    sock.once('error', () => done(false));
  });
}

/** True while something accepts connections on `node`'s probe endpoint — i.e. a live member. */
function memberListening(node: string): Promise<boolean> {
  return endpointAlive(markerProbePath(node));
}

/**
 * Lease endpoints this process owns: marker path → in-flight bind. Lease
 * servers are held for the process lifetime — a lease protects its binary
 * only while the pinner is launchable. `unref` keeps the listener from
 * pinning the event loop (`mlx agent update` must still exit).
 */
const HELD_LEASES = new Map<string, Promise<Server | undefined>>();

/**
 * Advertise that this process is about to launch `binary`: write the
 * `<binary>.lease-<pid>` marker and bind its probe endpoint
 * ({@link leaseProbePath}). The marker file exists synchronously so the
 * sweep sees it before the async bind completes — a fresh marker that
 * refuses is mid-bind and keeps its binary via the MEMBER_STALE_MS
 * grace, exactly like lock members. Best-effort: an unwritable dir or a
 * failed bind leaves a plain marker the next sweep ages out.
 * @internal Exported for tests; production callers are the three lease sites.
 */
export function writeLeaseMarker(binary: string): void {
  const marker = `${binary}.lease-${process.pid}`;
  try {
    writeFileSync(marker, '', { flag: 'wx' });
  } catch {
    // lease already exists or dir unwritable — best-effort. When the pid was
    // recycled the stale marker carries a stale mtime, which a sweep reads
    // as "refused endpoint, past the mid-bind grace" and deletes before our
    // async bind lands — re-advertise by refreshing mtime so the grace
    // covers PID-reuse recovery too.
    try {
      const now = new Date();
      utimesSync(marker, now, now);
    } catch {
      // not our marker after all — nothing to refresh
    }
  }
  if (HELD_LEASES.has(marker)) return;
  const bind = bindLeaseEndpoint(marker)
    .then((server) => {
      server.unref();
      return server;
    })
    .catch(() => {
      // No endpoint → the marker is honored only via the mid-bind grace
      // and then swept; retry on the next lease attempt.
      HELD_LEASES.delete(marker);
      return undefined;
    });
  HELD_LEASES.set(marker, bind);
}

/**
 * Bind `marker`'s probe endpoint. One EADDRINUSE retry clears a stale
 * socket node our dead predecessor left (the marker file itself stays —
 * removing it would open a window where a sweep sees NO lease at all).
 */
function bindLeaseEndpoint(marker: string): Promise<Server> {
  const probe = leaseProbePath(marker);
  const listen = (): Promise<Server> =>
    new Promise<Server>((res, rej) => {
      const server = createServer((sock) => sock.destroy());
      server.on('error', () => {}); // stray runtime errors must not crash the holder
      server.once('error', rej);
      server.listen(probe, () => {
        server.removeListener('error', rej);
        res(server);
      });
    });
  return listen().catch((error) => {
    if ((error as NodeJS.ErrnoException).code !== 'EADDRINUSE') throw error;
    if (process.platform !== 'win32') rmSync(probe, { force: true });
    return listen();
  });
}

/** @internal Exported for tests; {@link acquireInstallLock} is the only production consumer. */
export interface LockMember {
  /**
   * Bakery ticket: `1 + max(tickets seen at choose time)`, so a marker
   * that advertised AFTER us always sorts behind us. Ticket order — not
   * pid order — is what makes arrival order win: pids wrap and get reused,
   * so a later process can carry a lower pid than the current holder.
   */
  ticket: number;
  pid: number;
  seq: number;
  file: string;
}

/** @internal Exported for tests; {@link acquireInstallLock} is the only production consumer. */
export interface MemberScan {
  members: LockMember[];
  /** A contender is mid-choose, or the snapshot is stale and the caller must rescan. */
  choosing: boolean;
}

/**
 * A `b-`/`m-`/`c-` marker is swept on a refused endpoint probe only when
 * it is older than this: on unix the marker node exists between bind()
 * and listen() completing, so a fresh marker that refuses is a member
 * mid-bind, and unlinking it would leave that acquirer scanning forever
 * for a name that is gone. (On Windows the marker file is written only
 * after its pipe is already listening, so the window cannot occur — the
 * bound stays for symmetry.) Recycled-pid markers are by definition old.
 */
const MEMBER_STALE_MS = 2_000;

/** Decimal digits only — leading zeros are fine, signs are not. */
function isDigits(s: string): boolean {
  if (s.length === 0) return false;
  for (const c of s) {
    if (c < '0' || c > '9') return false;
  }
  return true;
}

/**
 * Parse one lock-directory entry. Marker layouts:
 *   `b-<ticket>-<pid>-<seq>-<nonce>` — bakery member, kind 'member'
 *   `b-<ticket>-<pid>-<seq>`        — member without an ownership nonce
 *   `m-<pid>-<seq>`                 — legacy member (this PR's first design), ticket 0
 *   `c-<pid>-<seq>-<nonce>`         — contender mid-choose
 *   `c-<pid>-<seq>`                 — contender without an ownership nonce
 * The nonce ({@link instanceNonce}) makes the name un-rebindable: unlinking
 * a nonced name can never remove a live process's marker, so sweeps are
 * free of the stat→unlink replacement race. The nonce-free forms are kept
 * parseable — a marker written before this change still counts/sweeps.
 * Returns undefined for anything else — foreign files in the directory are
 * not markers and are never swept.
 * @internal Exported for tests; {@link scanMembers} is the production consumer.
 */
export function parseLockMarker(entry: string): { member: LockMember; choosing: boolean } | undefined {
  const parts = entry.split('-');
  const kind = parts[0];
  if (kind === 'b' && (parts.length === 4 || parts.length === 5)) {
    const [ticket, pid, seq] = parts.slice(1);
    if (!isDigits(ticket!) || !isDigits(pid!) || !isDigits(seq!)) return undefined;
    return {
      member: { ticket: Number(ticket), pid: Number(pid), seq: Number(seq), file: '' },
      choosing: false,
    };
  }
  if ((kind === 'm' && parts.length === 3) || (kind === 'c' && (parts.length === 3 || parts.length === 4))) {
    const [pid, seq] = parts.slice(1);
    if (!isDigits(pid!) || !isDigits(seq!)) return undefined;
    // Legacy m- members predate bakery tickets (ticket 0 — ahead of all b-);
    // c- contenders are choosing (ticket -1 — never a member yet).
    return {
      member: { ticket: kind === 'm' ? 0 : -1, pid: Number(pid), seq: Number(seq), file: '' },
      choosing: kind === 'c',
    };
  }
  return undefined;
}

/**
 * Parse a `<versioned>.lease-<pid>` name. The versioned part is whatever
 * precedes the LAST `.lease-` separator, so binary names containing dots
 * (`mlx-agent-v1.2.3.exe`) parse correctly.
 */
function parseLeaseName(entry: string): { binary: string; pid: number } | undefined {
  const sep = entry.lastIndexOf('.lease-');
  if (sep < 0) return undefined;
  const binary = entry.slice(0, sep);
  const pid = entry.slice(sep + '.lease-'.length);
  if (binary.length === 0 || !isDigits(pid)) return undefined;
  return { binary, pid: Number(pid) };
}

/**
 * Live-and-present state of `dir`. Marker kinds (see {@link parseLockMarker}):
 *   `b-<ticket>-<pid>-<seq>-<nonce>` — a bakery member (socket on unix,
 *                              file on win); the nonce is the owner's
 *                              per-process token, so no live process can
 *                              rebind a stale marker's name.
 *   `m-<pid>-<seq>`          — a member from this lock's previous design;
 *                              honored as ticket 0 (its owner advertised
 *                              before any bakery member).
 *   `c-<pid>-<seq>-<nonce>`  — a contender between choosing a ticket and
 *                              advertising it (socket on unix, file on
 *                              win); live ones force a rescan.
 * Anything whose pid is dead is swept unconditionally — the owner cannot
 * exist. A marker ALSO has to answer on its probe endpoint (unix socket /
 * Windows named pipe): a live pid with a dead endpoint is a recycled pid
 * fronting a stale marker, and honoring it would wait out every acquire
 * behind a lock nobody owns. Age alone never sweeps a live marker — a
 * suspended contender is indistinguishable from a recycled pid by
 * liveness, and removing a LIVE `c-` lets a later contender choose the
 * same ticket and enter concurrently. Nonced marker names make unlinking
 * safe by name alone — a replacement owner draws its own nonce, so it
 * cannot rebind the dead marker's name and the stat→unlink window has no
 * replacement to hit. The identity recheck ({@link removeIfUnchanged})
 * stays anyway: legacy nonce-free markers can still be rebinded mid-scan.
 */

/**
 * Unlink `file` only when a fresh stat still names the SAME node observed
 * at `baseline` (device + inode + mtime + ctime). A nonced marker name
 * cannot be rebound by a live process ({@link instanceNonce}), but a
 * legacy nonce-free one can — the unlink must refuse any replacement.
 * Returns false when the node changed or vanished: the directory snapshot
 * is stale and the caller must rescan rather than act on a member list
 * that may already name a different owner.
 * @internal Exported for tests; {@link scanMembers} is the production consumer.
 */
export function removeIfUnchanged(file: string, baseline: Stats): boolean {
  try {
    const now = statSync(file);
    if (
      now.dev !== baseline.dev ||
      now.ino !== baseline.ino ||
      now.mtimeMs !== baseline.mtimeMs ||
      now.ctimeMs !== baseline.ctimeMs
    ) {
      return false;
    }
    rmSync(file, { force: true });
    return true;
  } catch {
    return false;
  }
}
/** @internal Exported for tests; {@link acquireInstallLock} is the only production caller. */
export async function scanMembers(dir: string): Promise<MemberScan> {
  let entries: string[];
  try {
    entries = readdirSync(dir);
  } catch {
    return { members: [], choosing: false };
  }
  const members: LockMember[] = [];
  const pending: { member: LockMember; choosing: boolean }[] = [];
  let choosing = false;
  for (const entry of entries) {
    const marker = parseLockMarker(entry);
    if (marker === undefined) continue;
    const member = { ...marker.member, file: join(dir, entry) };
    if (pidAlive(member.pid)) {
      pending.push({ member, choosing: marker.choosing });
      continue;
    }
    // Dead pid — unlink the node we observed. A nonced name can never be
    // rebound by a live process; a legacy name still can, so refuse any
    // replacement and force a rescan when the snapshot is stale.
    try {
      if (!removeIfUnchanged(member.file, statSync(member.file))) choosing = true;
    } catch {
      // Gone before stat — another sweeper beat us, or a recycled pid is
      // mid-rebind. The snapshot is stale either way: rescan.
      choosing = true;
    }
  }
  // Probe live-pid markers in parallel: the endpoint check is the cheap
  // ECONNREFUSED path for recycled pids, so the extra round-trip per
  // marker is only paid when markers exist. A refused marker is swept only
  // once it is too old to be an owner still finishing bind()+listen().
  const sockets = await Promise.all(pending.map((p) => memberListening(p.member.file)));
  pending.forEach(({ member, choosing: isChoosing }, i) => {
    let fresh: boolean | undefined;
    let baseline: Stats | undefined;
    if (!sockets[i]) {
      try {
        baseline = statSync(member.file);
        fresh = Date.now() - baseline.mtimeMs <= MEMBER_STALE_MS;
      } catch {
        // Vanished mid-probe: a c- marker's owner may have just swapped it
        // for a b- member our readdir snapshot predates, so the contender
        // is NOT absent — report "still choosing" and force the caller to
        // rescan rather than grant on a member list that missed the flip.
        choosing = true;
        return;
      }
    }
    if (!sockets[i] && !fresh) {
      // Same rule as the dead-pid sweep: the refusal was probed against
      // this node, so unlink only that node — a rebind (possible only for
      // legacy nonce-free names) is a live contender we missed.
      if (!removeIfUnchanged(member.file, baseline!)) choosing = true;
      return;
    }
    if (isChoosing) choosing = true;
    else members.push(member);
  });
  members.sort((a, b) => a.ticket - b.ticket || a.pid - b.pid || a.seq - b.seq);
  return { members, choosing };
}

/**
 * Bind a marker's probe endpoint — the unix socket at `marker` itself, or
 * its derived named pipe on Windows. One EADDRINUSE retry: the name can
 * outlive a dead owner's scan sweep (stale socket node; a same-name pipe
 * an unrelated process happens to hold is unbindable but unremovable, so
 * a second refusal fails the acquire outright rather than stealing it).
 */
async function bindMarkerListener(marker: string): Promise<Server> {
  const probe = markerProbePath(marker);
  const bind = (): Promise<Server> =>
    new Promise<Server>((res, rej) => {
      const server = createServer((sock) => sock.destroy());
      server.on('error', () => {}); // stray runtime errors must not crash the holder
      server.once('error', rej);
      server.listen(probe, () => {
        server.removeListener('error', rej);
        res(server);
      });
    });
  return bind().catch(async (error) => {
    if ((error as NodeJS.ErrnoException).code !== 'EADDRINUSE') throw error;
    // A dead-pid marker file can survive the scan that should have swept
    // it — removing the file frees a stale unix socket node. On Windows
    // the file is not the name; the retry just re-races the foreign pipe.
    rmSync(marker, { force: true });
    return bind();
  });
}

/**
 * Serialize the install critical section across processes. Bakery
 * protocol: advertise `c-<pid>-<seq>-<nonce>` while choosing, take ticket
 * `1 + max(seen)`, then bind `b-<ticket>-<pid>-<seq>-<nonce>` and wait
 * until ours is the lowest live ticket. Arrival order is preserved because any
 * member advertised after us necessarily saw our ticket when choosing;
 * a live `c-` marker forces waiters to rescan so a mid-choose contender
 * cannot be leapfrogged by a stale max. A dead member's marker is deleted
 * by the next scan unconditionally — no liveness probe is trusted to
 * unlink anything.
 *
 * On Unix each marker — choose and member — is a listening unix socket;
 * on Windows the marker is an empty file plus a named pipe derived from
 * its path ({@link markerProbePath}). Either way the endpoint dies with
 * its owner, so a live pid with a refused endpoint is a recycled pid
 * fronting a stale marker — never authoritative. The pipe is bound
 * BEFORE the marker file is written so a fresh marker's mtime always
 * post-dates a probeable endpoint.
 *
 * Once the deadline passes the caller must FAIL rather than proceed
 * unlocked: the pointer-flip/sweep section is unsafe to enter while a
 * holder may still be inside it, so this function throws instead of
 * returning.
 */
export async function acquireInstallLock(path: string, hooks: AcquireLockHooks = {}): Promise<void> {
  const deadline = Date.now() + (hooks.deadlineMs ?? 10_000);
  const { dir, legacy } = lockDirPath(path);
  mkdirSync(dir, { recursive: true });
  const seq = memberSeq++;
  // Bakery choose phase: advertise `c-` first so no scanner computes a
  // ticket while ours is unrecorded, then take `1 + max` of the tickets
  // seen — any member that advertised after us necessarily read a max that
  // includes ours, so arrival order is honored no matter how pids order.
  const choosing = join(dir, `c-${process.pid}-${seq}-${instanceNonce}`);
  let choosingServer: Server | undefined;
  if (process.platform === 'win32') {
    // The pipe is the probeable proof — it is bound BEFORE the marker
    // file so a scanner never sees an unanswerable marker as live.
    choosingServer = await bindMarkerListener(choosing);
    try {
      writeFileSync(choosing, '', { flag: 'wx' });
    } catch {
      // left over from a crashed choose — reuse it
    }
  } else {
    // A unix marker must answer on its socket path, or a live contender
    // suspended mid-choose gets swept like a recycled pid and a later
    // contender can choose the same ticket and enter concurrently.
    choosingServer = await bindMarkerListener(choosing);
  }
  const seen = await scanMembers(dir);
  const ticket = seen.members.reduce((max, m) => Math.max(max, m.ticket), 0) + 1;
  const marker = join(dir, `b-${ticket}-${process.pid}-${seq}-${instanceNonce}`);
  const server = await bindMarkerListener(marker);
  if (process.platform === 'win32') {
    // Pipe bound first — the marker file only advertises ticket/pid/seq;
    // the pipe is what proves the recorded pid owns it.
    try {
      writeFileSync(marker, '', { flag: 'wx' });
    } catch {
      // exists from a stale scan race — reuse is fine, ticket is per-acquire
    }
  }
  choosingServer?.close();
  rmSync(choosing, { force: true });
  try {
    while (true) {
      if (Date.now() > deadline) {
        throw new Error(
          `mlx agent: another install is in progress (${path}) — refusing to proceed without the install lock`,
        );
      }
      // Legacy single-file locks (this PR's earlier socket design, or a
      // pre-pointer pid file): an acceptor counts as a live holder — its
      // ticket predates all members, so we wait for it rather than steal.
      if (legacy !== undefined && existsSync(legacy)) {
        if (await memberListening(legacy)) {
          await new Promise((r) => setTimeout(r, 50));
          continue;
        }
        rmSync(legacy, { force: true });
      }
      const scan = await scanMembers(dir);
      if (scan.choosing) {
        // A contender is mid-choose — its ticket may undercut ours. Rescan
        // until it advertises (its c- marker dies with its pid if it never
        // finishes, so this cannot hang).
        await new Promise((r) => setTimeout(r, 50));
        continue;
      }
      // Lowest ticket wins; equal tickets break on pid then seq. Members
      // that advertised after us carry a strictly higher ticket by the
      // choose phase above. Our OWN marker must be in the scan: a member
      // suspended past MEMBER_STALE_MS with an unanswerable endpoint gets
      // swept as aged/refused, and resuming to an every() that contains
      // only higher tickets would grant the lock a second time while
      // another process holds it. Missing own marker → wait out the
      // deadline rather than enter.
      const us = (m: LockMember) => m.ticket === ticket && m.pid === process.pid && m.seq === seq;
      const behind = (m: LockMember) =>
        m.ticket > ticket || (m.ticket === ticket && (m.pid > process.pid || (m.pid === process.pid && m.seq > seq)));
      if (scan.members.some(us) && scan.members.every((m) => us(m) || behind(m))) {
        HELD_INSTALL_LOCKS.set(path, { server, marker });
        return;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
  } catch (error) {
    server?.close();
    choosingServer?.close();
    rmSync(marker, { force: true });
    rmSync(choosing, { force: true });
    throw error;
  }
}

/**
 * Extract `http://host:port` from an `mlx serve` banner line like
 * `… listening on http://127.0.0.1:9821 …`. Anything before the marker is
 * skipped (timestamps, log prefixes); the URL ends at whitespace or EOL.
 */
export function serveBannerBaseUrl(line: string): string | undefined {
  const marker = 'listening on http://';
  const start = line.indexOf(marker);
  if (start < 0) return undefined;
  const urlStart = start + marker.length - 'http://'.length;
  let end = urlStart;
  while (end < line.length && line.charCodeAt(end) > 32) end++;
  return end > urlStart ? line.slice(urlStart, end) : undefined;
}

/** @internal Exported for tests; {@link downloadAgentBinary} is the only production caller. */
export function releaseInstallLock(path: string): void {
  try {
    const held = HELD_INSTALL_LOCKS.get(path);
    if (!held) return;
    HELD_INSTALL_LOCKS.delete(path);
    held.server?.close();
    // Our own marker — unconditionally safe to remove.
    rmSync(held.marker, { force: true });
  } catch {
    // lock cleanup is best-effort
  }
}

/** What `mlx agent update --check` reports and the desktop tray consumes. */
export interface AgentUpdateStatus {
  /** Release tag the active binary was built from; null when nothing is installed or stamped. */
  current: string | null;
  /** Newest published release tag. */
  latest: string;
  /** A newer managed download is available. */
  updateAvailable: boolean;
  /**
   * Base path of the managed cache `mlx agent update` writes — the binary
   * lands at the sibling `<tag>` file its `.tag` pointer names, not here.
   */
  managedPath: string;
  /**
   * How the NEXT `mlx agent` resolves its binary. `env`/`vendored` pins
   * shadow the managed cache, so an applied update has no effect until the
   * pin is removed — the CLI warns about this case.
   */
  pinned: AgentInstallProbe['source'];
  /**
   * Newest release tag on disk (the managed cache OR the effective install,
   * whichever is newer) — the floor a fallback update must beat, or the
   * pointer/install would move backward. Null when nothing is installed.
   */
  newestInstalled: string | null;
}

/** Injectable seams so tests never touch the network or $HOME. */
export interface AgentUpdateDeps {
  resolveTag?: () => Promise<string>;
  probe?: () => AgentInstallProbe;
  managedPath?: string;
  /**
   * `tag === undefined` asks the downloader to walk its candidate list;
   * `floor` skips candidates at or below the installed release so a
   * fallback can never downgrade it.
   */
  download?: (dest: string, tag?: string, floor?: string) => Promise<string>;
}

/**
 * Compare the published latest tag against the active install without
 * downloading anything. `MLX_AGENT_TAG` still pins `latest` — an explicit
 * pin reports whatever it points at.
 */
export async function agentUpdateStatus(deps: AgentUpdateDeps = {}): Promise<AgentUpdateStatus> {
  const probe = deps.probe ?? (() => probeAgentInstall(undefined, undefined, undefined, undefined, writeLeaseMarker));
  const resolveTag = deps.resolveTag ?? resolveReleaseTag;
  const managedPath = deps.managedPath ?? managedAgentBinPath();
  const [latest, install] = await Promise.all([resolveTag(), Promise.resolve(probe())]);
  const current = install.effectiveTag ?? null;
  // Update is needed when the newest artifact ON DISK trails latest. The
  // managed cache is counted even when a pin or an untagged bundle shadows
  // it: once it reaches latest, further downloads are pure waste.
  const newest = [current, install.managedTag].reduce<string | null>(
    (best, tag) =>
      tag !== undefined && tag !== null && (best === null || compareReleaseTags(tag, best) > 0) ? tag : best,
    null,
  );
  // An exact pin asks for that tag specifically: older cache, newer cache,
  // or bundle — anything else on disk still needs the pinned download.
  const pin = releasePin();
  const pinnedInstalled =
    pin !== undefined && (install.effectiveTag === pin || existsSync(join(dirname(managedPath), agentBinName(pin))));
  return {
    current,
    latest,
    updateAvailable: pin !== undefined ? !pinnedInstalled : newest === null || compareReleaseTags(latest, newest) > 0,
    managedPath,
    pinned: install.source,
    newestInstalled: newest,
  };
}

/**
 * `mlx agent update`: download the resolved release into the managed cache
 * when it is newer than the active install. Returns the status AFTER the
 * operation plus whether a download ran — a `null` current (missing or
 * unstamped binary) also counts as updatable.
 */
export async function applyAgentUpdate(
  deps: AgentUpdateDeps = {},
): Promise<{ status: AgentUpdateStatus; downloaded: boolean }> {
  const status = await agentUpdateStatus(deps);
  if (!status.updateAvailable) return { status, downloaded: false };
  const download = deps.download ?? ((dest, tag, floor) => downloadAgentBinary(dest, tag, process.env, floor));
  try {
    await download(status.managedPath, status.latest);
  } catch {
    // The latest tag verified at resolve time but cannot be fetched now
    // (corrupt mirror bytes, assets pulled mid-flight). Retry unpinned:
    // the downloader walks its verified-candidate list, so an older
    // complete release still lands rather than failing the update — but
    // only above the pre-update install: a candidate at or below it is a
    // downgrade, and keeping the working release beats flipping backward.
    await download(status.managedPath, undefined, status.newestInstalled ?? undefined);
  }
  // Report what actually installed — a fallback may have landed an older
  // candidate, so `latest` is not the truth. The pin wins when set (side
  // installs deliberately skip the pointer).
  const current = releasePin() ?? readAgentTag(status.managedPath) ?? status.latest;
  return {
    status: {
      ...status,
      current,
      // Availability is recomputed from what landed: a fallback that
      // installed below latest must still read as updatable, or callers
      // report "updated to latest" while running the older release.
      updateAvailable: compareReleaseTags(status.latest, current) > 0,
    },
    downloaded: true,
  };
}

/** The agent hosts' thinking bounds as `mlx serve` flags; the text in `=` form, so a leading `-` stays its value. */
export function agentThinkingFlags(): string[] {
  return [
    '--thinking-token-budget',
    String(AGENT_HOST_THINKING.tokenBudget),
    ...(AGENT_HOST_THINKING.cycleGuard ? ['--thinking-cycle-guard'] : []),
    `--thinking-end-text=${AGENT_HOST_THINKING.endText}`,
    ...(AGENT_HOST_THINKING.levels ? ['--thinking-levels'] : []),
  ];
}

/**
 * Spawn `mlx serve` as a subprocess.
 * `--port 0` binds an ephemeral port; the token comes back to us through
 * `--auth-token`. The child CLI is THIS package's entry point — located via
 * `process.argv[1]` (the `mlx` bin) with `src/cli.ts` as a fallback for
 * test/dev invocations.
 */
function spawnInferenceServer(opts: GrokAgentLaunchBase & { persistPagedCache?: PersistPagedCache }): {
  child: ChildProcess;
  token: string;
} {
  const token = randomBytes(24).toString('base64url');
  const cliEntry = process.env.MLX_CLI_ENTRY ?? process.argv[1];
  if (!cliEntry) throw new Error('mlx agent: cannot locate the cli entry point for spawning `mlx serve`');

  const serveArgv = [
    cliEntry,
    'serve',
    '--port',
    '0',
    // `=` form: a base64url token can start with `-`, which parseArgs reads as a flag.
    `--auth-token=${token}`,
    persistPagedCacheFlag(resolvePersistPagedCache(opts.persistPagedCache ?? PERSIST_PAGED_CACHE_DEFAULT)),
    PERSIST_WHOLE_PROMPT_FLAG,
    ...agentThinkingFlags(),
    ...(opts.modelsDir ? ['--models-dir', opts.modelsDir] : []),
    ...(opts.preloadModel !== undefined ? ['--preload', opts.preloadModel] : []),
    ...(opts.kvFormat !== undefined ? ['--kv-format', opts.kvFormat] : []),
    ...(opts.maxMemoryBytes !== undefined ? ['--max-memory', String(opts.maxMemoryBytes)] : []),
    ...(opts.maxContextTokens !== undefined ? ['--max-context', String(opts.maxContextTokens)] : []),
    ...(opts.decodeShare !== undefined ? ['--decode-share', String(opts.decodeShare)] : []),
    ...(opts.idleReleaseSeconds !== undefined ? ['--idle-release', idleReleaseText(opts.idleReleaseSeconds)] : []),
    ...(opts.cacheDisk !== undefined ? ['--max-cache-disk', opts.cacheDisk] : []),
    ...(opts.cacheDir !== undefined ? [`--cache-dir=${opts.cacheDir}`] : []),
  ];
  const child = (opts.spawnServe ?? ((argv, so) => spawn(process.execPath, argv, so)))(serveArgv, {
    stdio: ['ignore', 'pipe', 'inherit'],
  });
  return { child, token };
}

/** Wait for the spawned serve's `/health`, then for its preload to settle; resolves with its `/v1` URL. */
async function waitForInferenceServer(
  child: ChildProcess,
  token: string,
  opts: GrokAgentLaunchOptions,
): Promise<string> {
  const url = await waitForServe(child, opts.serveReadyTimeoutMs ?? 30_000);
  if (opts.preloadModel !== undefined) {
    console.error(`[mlx] loading ${opts.preloadModel} …`);
    await waitForPreload(child, url.slice(0, -'/v1'.length), token, opts.preloadModel, opts.preloadPollMs ?? 250);
  }
  return url;
}

/**
 * Grok reads `/v1/models` once at boot and caches it, so it must start after
 * the preload settles or it caches the trained window instead of the served
 * one. Resolves once `model` is resident, its load failed, or no load ran or
 * waits (serve rejected the preload before its load bracket, e.g. a model the
 * serve scan no longer finds); serve already printed why. No timeout, since a
 * cold load can take minutes.
 */
function waitForPreload(
  child: ChildProcess,
  base: string,
  token: string,
  model: string,
  pollMs: number,
): Promise<void> {
  return new Promise((resolvePromise, reject) => {
    let done = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const finish = (err?: Error): void => {
      if (done) return;
      done = true;
      clearTimeout(timer);
      child.removeListener('exit', onExit);
      if (err) reject(err);
      else resolvePromise();
    };
    const onExit = (code: number | null, signal: NodeJS.Signals | null): void =>
      finish(new Error(`mlx serve exited (${code ?? signal}) while loading ${model}`));
    child.once('exit', onExit);
    const poll = (): void => {
      fetch(`${base}/health`, { headers: { authorization: `Bearer ${token}` } })
        .then((res) => (res.ok ? (res.json() as Promise<unknown>) : undefined))
        .then((body) => {
          const health = body as
            | {
                models?: { resident?: unknown };
                work?: { writerActive?: unknown; waitingWriters?: unknown };
                lastLoad?: { label?: unknown; ok?: unknown } | null;
              }
            | undefined;
          const resident = health?.models?.resident;
          const loaded = Array.isArray(resident) && resident.includes(model);
          const failed = health?.lastLoad?.label === model && health.lastLoad.ok === false;
          // Serve enters the load bracket in the tick that prints its banner,
          // so after it nothing loading and nothing loaded means it never will.
          const neverStarted =
            health?.lastLoad === null && health.work?.writerActive === false && health.work.waitingWriters === 0;
          if (loaded || failed || neverStarted) finish();
          else if (!done) timer = setTimeout(poll, pollMs);
        })
        .catch(() => {
          if (!done) timer = setTimeout(poll, pollMs);
        });
    };
    poll();
  });
}

/**
 * `mlx serve` prints `listening on http://HOST:PORT` — scrape it (the same
 * string `serve.ts` announces) and confirm `/health` answers.
 */
function waitForServe(child: ChildProcess, timeoutMs: number): Promise<string> {
  return new Promise((resolvePromise, reject) => {
    const rl = child.stdout ? createInterface({ input: child.stdout }) : undefined;
    let settled = false;
    const cleanup = (): void => {
      clearTimeout(timer);
      child.removeListener('exit', onExit);
      child.removeListener('error', fail);
      rl?.close();
    };
    const fail = (err: Error): void => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(err);
    };
    const onExit = (code: number | null, signal: NodeJS.Signals | null): void =>
      fail(new Error(`mlx serve exited (${code ?? signal}) before reporting a port`));

    const timer = setTimeout(() => fail(new Error('timed out waiting for `mlx serve` to report its port')), timeoutMs);

    child.once('exit', onExit);
    // A spawn failure emits 'error' without 'exit' — surface it instead of
    // hanging on the timeout.
    child.once('error', fail);
    rl?.on('line', (line) => {
      const base = serveBannerBaseUrl(line);
      if (base === undefined) return;
      const url = `${base}/v1`;
      // Health check: the banner prints before the listener is guaranteed
      // accept-ready under every platform, so confirm once.
      fetch(`${base}/health`)
        .then((res) => (res.ok ? url : Promise.reject(new Error(`health ${res.status}`))))
        .then((ready) => {
          if (settled) return;
          settled = true;
          cleanup();
          // `rl.close()` pauses `child.stdout`; drain it for the rest of serve's
          // lifetime so post-startup stdout output can never fill the OS pipe
          // buffer and stall the inference server.
          child.stdout?.resume();
          resolvePromise(ready);
        })
        .catch(fail);
    });
  });
}

/**
 * Grok's xAI media tools (`image_gen`, `image_edit`, `image_to_video` +
 * `reference_to_video`) post to the xAI API base URL, which a served launch
 * points at `mlx serve`; it has no media endpoints. Each env var outranks
 * `[features]` in grok's flag ladder; a value the user already exported wins.
 */
export const LOCAL_BACKEND_DISABLED_TOOL_ENV = ['GROK_IMAGE_GEN', 'GROK_IMAGE_EDIT', 'GROK_VIDEO_GEN'] as const;

/**
 * Signal serve, wait up to `graceMs` for it to exit, then SIGKILL it and wait.
 * The default is Splash `kStop`: serve's server close and its SSD cache flush
 * both fit in it.
 */
export async function stopServe(child: ChildProcess, signal: NodeJS.Signals, graceMs = STOP_MS): Promise<void> {
  if (child.exitCode != null || child.signalCode != null) return;
  const exited = new Promise<void>((resolvePromise) => child.once('exit', () => resolvePromise()));
  child.kill(signal);
  let timer: ReturnType<typeof setTimeout> | undefined;
  const graceOver = new Promise<'grace'>((resolvePromise) => {
    timer = setTimeout(() => resolvePromise('grace'), graceMs);
  });
  const first = await Promise.race([exited, graceOver]);
  clearTimeout(timer);
  if (first !== 'grace') return;
  child.kill('SIGKILL');
  await exited;
}

/**
 * Boot the inference host and exec the Grok Build binary over it.
 * Resolves with the agent's exit code; `run()` maps it to process.exitCode.
 */
export async function launchGrokAgent(opts: GrokAgentLaunchOptions): Promise<number> {
  const bin = await resolveAgentBinary();

  // Serving is the caller's routing decision — scanning `argv` again here
  // would reclassify help/version tokens sitting in a value slot as
  // one-shots and starve the turn of local inference.
  const needsServer = opts.needsServer !== false;

  // Ctrl+C forwards to the TUI; the agent's exit then drives ours, so the
  // serve child is reaped in the finally below. SIGTERM/SIGHUP end the
  // process through the default disposition — which never reaches children.
  // Tear both down, wait for serve to exit, then re-raise so the launcher
  // still dies with the same signal. The handlers stay installed until the
  // re-raise: a repeated signal mid-teardown must SIGKILL serve, not take the
  // default disposition and orphan it.
  // Installed before serve spawns: its preload wait has no timeout, and a
  // signal then must not leave serve holding the model.
  let serveChild: ChildProcess | undefined;
  let agent: ChildProcess | undefined;
  let agentStopping: Promise<void> | undefined;
  let tearingDown: Promise<void> | undefined;
  const removeHandlers = (): void => {
    process.removeListener('SIGINT', forward);
    process.removeListener('SIGTERM', teardown);
    process.removeListener('SIGHUP', teardown);
  };
  const teardown = (signal: NodeJS.Signals): void => {
    if (tearingDown) {
      agent?.kill('SIGKILL');
      serveChild?.kill('SIGKILL');
      return;
    }
    tearingDown = (async () => {
      if (agentStopping) await agentStopping;
      else agent?.kill(signal);
      if (serveChild) await stopServe(serveChild, signal, opts.serveStopGraceMs);
      removeHandlers();
      process.kill(process.pid, signal);
    })();
  };
  const forward = (): void => {
    if (agent && !tearingDown) agent.kill('SIGINT');
    else teardown('SIGINT');
  };
  process.on('SIGINT', forward);
  process.on('SIGTERM', teardown);
  process.on('SIGHUP', teardown);

  let code: number;
  try {
    let serve: { url: string; token: string } | undefined;
    if (opts.serveUrl !== undefined) {
      serve = { url: opts.serveUrl, token: opts.serveToken ?? '' };
    } else if (needsServer) {
      const spawned = spawnInferenceServer(opts);
      serveChild = spawned.child;
      serve = { url: await waitForInferenceServer(spawned.child, spawned.token, opts), token: spawned.token };
    }

    const env: NodeJS.ProcessEnv = { ...process.env, ...opts.extraEnv };
    // grok's exit hint prints this as the resume command; the bare `grok` is not on PATH.
    env.GROK_RESUME_COMMAND ??= 'mlx agent';
    // An inherited GROK_HOME, GROK_AUTH_PATH or GROK_CONFIG_PATH is grok-build's own.
    env.GROK_HOME = agentConfigDir();
    for (const name of GROK_BUILD_ENV_REMOVED) delete env[name];
    if (serve) {
      env.GROK_MODELS_BASE_URL = serve.url;
      // Pin GROK_MODELS_LIST_URL too: in mlx-agent it takes precedence over
      // GROK_MODELS_BASE_URL and sends XAI_API_KEY as a bearer token, so an
      // inherited external URL would leak the local/Desktop auth token.
      env.GROK_MODELS_LIST_URL = `${serve.url}/models`;
      env.GROK_CLI_CHAT_PROXY_BASE_URL = serve.url;
      env.GROK_XAI_API_BASE_URL = serve.url;
      for (const name of [
        'GROK_FEEDBACK_BASE_URL',
        'GROK_TRACE_UPLOAD_URL',
        'GROK_MANAGED_CONFIG_URL',
        'GROK_CODE_WEB_URL',
        'GROK_CONVERSATIONS_BASE_URL',
        'GROK_TELEMETRY_EVENTS_URL',
        'GROK_GATEWAY_URL',
        'GROK_WS_URL',
        'GROK_WS_ORIGIN',
      ]) {
        delete env[name];
      }
      env.XAI_API_KEY = serve.token || 'mlx-local';
      env.GROK_LOOPBACK_CONNECT_MAX_ATTEMPTS ??= LOOPBACK_CONNECT_ATTEMPTS;
      for (const name of LOCAL_BACKEND_DISABLED_TOOL_ENV) env[name] ??= '0';
    }

    // A startup signal latched the teardown, which never signals an agent
    // spawned after it: grok would outlive the launcher.
    if (tearingDown) {
      await tearingDown;
      throw new Error('mlx agent: signaled during startup');
    }
    if (serveChild && (serveChild.exitCode != null || serveChild.signalCode != null)) {
      const reason = serveChild.signalCode ? `signal ${serveChild.signalCode}` : `code ${serveChild.exitCode}`;
      throw new Error(`mlx serve exited unexpectedly (${reason}) before starting agent`);
    }
    const spawnAgent = opts.spawnAgent ?? ((b, a, so) => spawn(b, a, so));
    const guard = opts.outputGuard !== undefined ? createDelegateOutputGuard(opts.outputGuard) : undefined;
    const spawnedAgent = spawnAgent(bin, opts.argv, {
      stdio: guard ? ['inherit', 'pipe', 'inherit'] : 'inherit',
      env: withLoopbackNoProxy(env),
    });
    agent = spawnedAgent;
    let agentSettled = false;
    let serveCrashed = false;
    let stdoutDone: Promise<void> | undefined;
    let stdoutBroken = false;
    let stdoutErrorCode: string | undefined;
    const handleBrokenStdout = (err?: NodeJS.ErrnoException): void => {
      if (stdoutBroken) return;
      stdoutBroken = true;
      stdoutErrorCode = err?.code;
      spawnedAgent.stdout?.destroy();
      if (!agentSettled && !agentStopping) {
        agentStopping = stopServe(spawnedAgent, 'SIGTERM', opts.serveStopGraceMs);
      }
    };
    const onProcessStdoutError = (err: NodeJS.ErrnoException): void => {
      handleBrokenStdout(err);
    };
    if (guard) {
      process.stdout.on('error', onProcessStdoutError);
    }
    if (guard && spawnedAgent.stdout) {
      spawnedAgent.stdout.on('data', (chunk: Buffer | string) => {
        if (stdoutBroken) return;
        try {
          guard.onStdoutChunk(chunk);
        } catch (err) {
          handleBrokenStdout(err as NodeJS.ErrnoException);
        }
      });
      stdoutDone = new Promise<void>((resolveStdout) => {
        spawnedAgent.stdout!.once('end', () => resolveStdout());
        spawnedAgent.stdout!.once('close', () => resolveStdout());
        spawnedAgent.stdout!.once('error', () => resolveStdout());
      });
    }
    const onServeExit = (exitCode: number | null, signal: NodeJS.Signals | null): void => {
      if (tearingDown || agentSettled) return;
      serveCrashed = true;
      const reason = signal ? `signal ${signal}` : `code ${exitCode ?? 'unknown'}`;
      console.error(`[mlx] inference server (mlx serve) exited unexpectedly (${reason}); stopping agent.`);
      agentStopping = stopServe(spawnedAgent, 'SIGTERM', opts.serveStopGraceMs);
    };
    serveChild?.once('exit', onServeExit);
    try {
      code = await new Promise<number>((resolvePromise, reject) => {
        spawnedAgent.once('exit', (c, signal) => {
          agentSettled = true;
          resolvePromise(c ?? (signal === 'SIGINT' ? 130 : 1));
        });
        // A spawn failure emits 'error' with no 'exit' — rejecting routes it
        // through the same teardown so the serve child is never orphaned.
        spawnedAgent.once('error', (err) => {
          agentSettled = true;
          reject(err);
        });
      });
      if (stdoutDone) await stdoutDone;
      if (agentStopping) await agentStopping;
      if (stdoutBroken) {
        code = stdoutErrorCode === 'EPIPE' ? 141 : 1;
      } else if (guard && !serveCrashed) {
        try {
          code = guard.finish(code);
        } catch (err) {
          handleBrokenStdout(err as NodeJS.ErrnoException);
          code = stdoutErrorCode === 'EPIPE' ? 141 : 1;
        }
      }
      if (serveCrashed && code === 0) code = 1;
    } finally {
      if (guard) process.stdout.removeListener('error', onProcessStdoutError);
      serveChild?.removeListener('exit', onServeExit);
      if (stdoutBroken && serveChild && serveChild.exitCode == null && serveChild.signalCode == null) {
        await stopServe(serveChild, 'SIGTERM', opts.serveStopGraceMs);
      }
    }
  } finally {
    // A signal ends the launcher once serve is gone; returning or throwing
    // first would let the caller exit with serve still alive.
    if (tearingDown) await tearingDown;
    else if (serveChild && serveChild.exitCode == null && serveChild.signalCode == null) serveChild.kill('SIGTERM');
    removeHandlers();
  }
  return code;
}
