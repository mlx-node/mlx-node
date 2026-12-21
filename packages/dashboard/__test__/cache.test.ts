import { spawn } from 'node:child_process';
import {
  chmodSync,
  closeSync,
  constants,
  type Dir,
  type Dirent,
  existsSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readdirSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { MessageChannel } from 'node:worker_threads';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  canLockColdSegments,
  clearColdCache,
  clearStateTierScanCache,
  createStateTierScanBudget,
  evictOlderThan,
  OPEN_STATE_WALKS_MAX,
  pruneStateTierWalks,
  scanColdCache,
  scanStateTier,
  scanStateTierCached,
  scanStateTiersBatch,
  STATE_TIER_SCAN_CACHE_MAX,
  STATE_TIER_SCAN_TTL_MS,
} from '../src/cache.js';
import { serveRuntimeOverPort } from '../src/rpc/host.js';
import { bindEventTargetPort } from '../src/rpc/port.js';
import type { ApiCall } from '../src/runtime.js';
import { connectDashboardApi, disconnectDashboardApi, mutate } from '../ui/src/lib/api.js';
import { coldObjectCounts, evictPreview, hitRateSeries, sidecarReading } from '../ui/src/lib/cold-tier.js';

const DAY_MS = 24 * 60 * 60 * 1000;
const DARWIN = process.platform === 'darwin';
const DARWIN_O_EXLOCK = 0x20;
const PERL = '/usr/bin/perl';
const PERL_FLOCK =
  '$| = 1; use Fcntl ":flock"; open F, "+<", $ARGV[0] or exit 4; flock(F, LOCK_EX|LOCK_NB) or exit 3; print "ok\\n"; <STDIN>';

/** Hold a cross-process `flock(LOCK_EX | LOCK_NB)` on `path` matching native `ColdCacheManager`. */
function perlFlockExclusive(path: string): Promise<{ result: 'ok' | number; release: () => Promise<void> }> {
  const child = spawn(PERL, ['-e', PERL_FLOCK, path], { stdio: ['pipe', 'pipe', 'inherit'] });
  const exited = new Promise<number>((resolve) => child.once('exit', (code) => resolve(code ?? -1)));
  const release = async (): Promise<void> => {
    child.stdin.end();
    await exited;
  };
  return new Promise((resolve) => {
    let out = '';
    child.stdout.on('data', (chunk: Buffer) => {
      out += chunk.toString();
      if (out.includes('ok')) resolve({ result: 'ok', release });
    });
    void exited.then((code) => resolve({ result: code, release }));
  });
}

/** 64-char lowercase-hex block stem (valid canonical filename component). */
function hexName(index: number): string {
  return `${index.toString(16).padStart(64, '0')}.safetensors`;
}

/** `<64 lowercase hex>.safetensors`: the name of a canonical cold-tier block. */
function isCanonicalBlockName(name: string): boolean {
  const suffix = '.safetensors';
  if (name.length !== 64 + suffix.length || !name.endsWith(suffix)) return false;
  for (let i = 0; i < 64; i += 1) {
    const ch = name[i];
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
  }
  return true;
}

/** Canonical sidecar filename: same key, `ColdGroup` label as an infix. */
function sidecarName(index: number, group: 'conv_state' | 'sliding_window' | 'dflash2_state' | 'hybrid_draft'): string {
  return `${index.toString(16).padStart(64, '0')}.${group}.safetensors`;
}

interface StagedBlock {
  name: string;
  bytes: number;
  ageDays: number;
}

const STAGED: StagedBlock[] = [
  { name: hexName(1), bytes: 10, ageDays: 0.5 }, // <1d
  { name: hexName(2), bytes: 20, ageDays: 3 }, //   1-7d
  { name: hexName(3), bytes: 30, ageDays: 10 }, //  7-30d
  { name: hexName(4), bytes: 40, ageDays: 40 }, //  >30d
];

let root: string;

/** (Re)write the four canonical blocks at staged mtimes plus foreign strangers. */
function stage(now: number): void {
  for (const block of STAGED) {
    const path = join(root, block.name);
    writeFileSync(path, Buffer.alloc(block.bytes));
    const when = new Date(now - block.ageDays * DAY_MS);
    utimesSync(path, when, when);
  }
  // Strangers the scan/clear/evict must never touch.
  writeFileSync(join(root, 'stats.json'), '{"n":1}');
  writeFileSync(join(root, `.blocked.${hexName(9)}.12345.67890`), 'quarantine');
  writeFileSync(join(root, `.${'a'.repeat(64)}.12345.67890.tmp`), 'writer-temp');
  writeFileSync(join(root, 'deadbeef.safetensors'), 'too-short-hex'); // 8 hex, not 64
  writeFileSync(join(root, `${'A'.repeat(64)}.safetensors`), 'uppercase-hex'); // not [0-9a-f]
}

const STRANGERS = [
  'stats.json',
  `.blocked.${hexName(9)}.12345.67890`,
  `.${'a'.repeat(64)}.12345.67890.tmp`,
  'deadbeef.safetensors',
  `${'A'.repeat(64)}.safetensors`,
];

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'dash-cold-'));
});

afterEach(() => {
  clearStateTierScanCache();
  rmSync(root, { recursive: true, force: true });
});

describe('scanColdCache', () => {
  it('counts only canonical 64-hex blocks with correct age-histogram buckets', () => {
    const now = Date.now();
    stage(now);

    const info = scanColdCache(root);
    expect(info.root).toBe(root);
    expect(info.exists).toBe(true);
    expect(info.entryCount).toBe(4);
    expect(info.totalBytes).toBe(100);
    expect(info.quotaBytes).toBeGreaterThan(0);

    expect(info.ageHistogram.map((b) => b.label)).toEqual(['<1d', '1-7d', '7-30d', '>30d']);
    expect(info.ageHistogram).toEqual([
      { label: '<1d', count: 1, bytes: 10 },
      { label: '1-7d', count: 1, bytes: 20 },
      { label: '7-30d', count: 1, bytes: 30 },
      { label: '>30d', count: 1, bytes: 40 },
    ]);

    expect(info.oldestMtime).not.toBeNull();
    expect(info.newestMtime).not.toBeNull();
    expect(Math.abs((info.oldestMtime as number) - (now - 40 * DAY_MS))).toBeLessThan(2000);
    expect(Math.abs((info.newestMtime as number) - (now - 0.5 * DAY_MS))).toBeLessThan(2000);
  });

  it('accounts sidecars separately but inside the quota total', () => {
    const now = Date.now();
    stage(now);
    // Three sidecars, aged into distinct buckets, plus near-miss names that
    // must be ignored: an unknown group label, the retired `gdn_state` label,
    // and the `kv` label (a KV object is only ever the bare 64-hex form).
    const conv = join(root, sidecarName(5, 'conv_state'));
    writeFileSync(conv, Buffer.alloc(4));
    const convWhen = new Date(now - 0.5 * DAY_MS);
    utimesSync(conv, convWhen, convWhen);

    const dflash2 = join(root, sidecarName(7, 'dflash2_state'));
    writeFileSync(dflash2, Buffer.alloc(3));
    utimesSync(dflash2, convWhen, convWhen);

    const win = join(root, sidecarName(6, 'sliding_window'));
    writeFileSync(win, Buffer.alloc(3));
    const winWhen = new Date(now - 10 * DAY_MS);
    utimesSync(win, winWhen, winWhen);

    writeFileSync(join(root, `${'0'.repeat(63)}7.mamba_state.safetensors`), 'unknown-group');
    writeFileSync(join(root, `${'0'.repeat(63)}9.gdn_state.safetensors`), 'retired-group');
    writeFileSync(join(root, `${'0'.repeat(63)}8.kv.safetensors`), 'kv-is-never-an-infix');

    const info = scanColdCache(root);
    expect(info.entryCount).toBe(4); // blocks only
    expect(info.sidecarCount).toBe(3);
    expect(info.sidecarBytes).toBe(10);
    expect(info.totalBytes).toBe(110); // 100 block bytes + 10 sidecar bytes
    // Sidecars are evictable by mtime, so the preview histogram counts them.
    expect(info.ageHistogram).toEqual([
      { label: '<1d', count: 3, bytes: 17 },
      { label: '1-7d', count: 1, bytes: 20 },
      { label: '7-30d', count: 2, bytes: 33 },
      { label: '>30d', count: 1, bytes: 40 },
    ]);
  });

  it('clear and evict remove sidecars too, so none can outlive the quota view', () => {
    const now = Date.now();
    stage(now);
    const fresh = join(root, sidecarName(5, 'dflash2_state'));
    writeFileSync(fresh, Buffer.alloc(7));
    const freshWhen = new Date(now - 0.5 * DAY_MS);
    utimesSync(fresh, freshWhen, freshWhen);

    const stale = join(root, sidecarName(6, 'sliding_window'));
    writeFileSync(stale, Buffer.alloc(3));
    const staleWhen = new Date(now - 40 * DAY_MS);
    utimesSync(stale, staleWhen, staleWhen);

    expect(evictOlderThan(7, root)).toEqual({ removed: 3, freedBytes: 73 }); // 30 + 40 + 3
    expect(existsSync(stale)).toBe(false);
    expect(existsSync(fresh)).toBe(true);

    expect(clearColdCache(root)).toEqual({ removed: 3, freedBytes: 37 }); // 10 + 20 + 7
    expect(existsSync(fresh)).toBe(false);
    for (const stranger of STRANGERS) expect(existsSync(join(root, stranger))).toBe(true);

    const after = scanColdCache(root);
    expect(after.entryCount).toBe(0);
    expect(after.sidecarCount).toBe(0);
    expect(after.totalBytes).toBe(0);
    expect(after.sidecarBytes).toBe(0);
  });

  it('counts and removes .coldseg segment files in the process cold tier while ignoring lock and temp files', () => {
    const now = Date.now();
    stage(now);

    const freshSeg = join(root, `seg-${'0'.repeat(15)}1.coldseg`);
    writeFileSync(freshSeg, Buffer.alloc(120));
    const freshWhen = new Date(now - 0.5 * DAY_MS);
    utimesSync(freshSeg, freshWhen, freshWhen);

    const oldSeg = join(root, `seg-${'0'.repeat(15)}2.coldseg`);
    writeFileSync(oldSeg, Buffer.alloc(240));
    const oldWhen = new Date(now - 10 * DAY_MS);
    utimesSync(oldSeg, oldWhen, oldWhen);

    // Non-canonical segment/lock/temp files and symlinked segments must be ignored.
    const lockFile = join(root, 'lock');
    const segTemp = join(root, '.seg-0123456789abcdef.123.456.tmp');
    const badSeg = join(root, 'seg-0123456789ABCDEF.coldseg');
    writeFileSync(lockFile, '');
    writeFileSync(segTemp, Buffer.alloc(500));
    writeFileSync(badSeg, Buffer.alloc(500));
    symlinkSync(freshSeg, join(root, `seg-${'f'.repeat(16)}.coldseg`));

    const info = scanColdCache(root);
    // 4 legacy blocks + 2 real .coldseg segments (symlink + lock + temp + uppercase ignored).
    expect(info.entryCount).toBe(6);
    expect(info.sidecarCount).toBe(0);
    expect(info.totalBytes).toBe(460); // 100 + 120 + 240
    expect(info.ageHistogram).toEqual([
      { label: '<1d', count: 2, bytes: 130 },
      { label: '1-7d', count: 1, bytes: 20 },
      { label: '7-30d', count: 2, bytes: 270 },
      { label: '>30d', count: 1, bytes: 40 },
    ]);

    // Evict preview matches evictOlderThan(7, root) across blocks + unlocked segments when locking is supported.
    const preview = evictPreview(info.ageHistogram, 7);
    const evicted = evictOlderThan(7, root);
    if (canLockColdSegments()) {
      expect(evicted).toEqual({ removed: 3, freedBytes: 310 }); // 30 + 40 + 240
      expect(preview).toEqual({ count: evicted.removed, bytes: evicted.freedBytes });
      expect(existsSync(oldSeg)).toBe(false);
    } else {
      expect(evicted).toEqual({ removed: 2, freedBytes: 70 }); // 30 + 40 (segments skipped without OS lock)
      expect(existsSync(oldSeg)).toBe(true);
    }
    expect(existsSync(freshSeg)).toBe(true);
    expect(existsSync(lockFile)).toBe(true);
    expect(existsSync(segTemp)).toBe(true);
    expect(existsSync(badSeg)).toBe(true);

    // clearColdCache removes remaining blocks + unlocked freshSeg while leaving lock/temp/strangers untouched.
    if (canLockColdSegments()) {
      expect(clearColdCache(root)).toEqual({ removed: 3, freedBytes: 150 }); // 10 + 20 + 120
      expect(existsSync(freshSeg)).toBe(false);
      const after = scanColdCache(root);
      expect(after.entryCount).toBe(0);
      expect(after.totalBytes).toBe(0);
    } else {
      expect(clearColdCache(root)).toEqual({ removed: 2, freedBytes: 30 }); // 10 + 20
      expect(existsSync(freshSeg)).toBe(true);
    }
    expect(existsSync(lockFile)).toBe(true);
    expect(existsSync(segTemp)).toBe(true);
    expect(existsSync(badSeg)).toBe(true);
    for (const stranger of STRANGERS) expect(existsSync(join(root, stranger))).toBe(true);
  });

  it('treats a segment-only process cold tier as non-empty and clearable when segment locking is available', () => {
    const seg = join(root, `seg-${'a'.repeat(16)}.coldseg`);
    writeFileSync(seg, Buffer.alloc(64));

    const info = scanColdCache(root);
    expect(info.entryCount).toBe(1);
    expect(info.totalBytes).toBe(64);
    expect(coldObjectCounts(info).objects).toBe(1);
    if (canLockColdSegments()) {
      expect(clearColdCache(root)).toEqual({ removed: 1, freedBytes: 64 });
      expect(existsSync(seg)).toBe(false);
    } else {
      expect(clearColdCache(root)).toEqual({ removed: 0, freedBytes: 0 });
      expect(existsSync(seg)).toBe(true);
    }
  });

  it('skips .coldseg files when platform segment locking is unavailable while still removing .safetensors objects', () => {
    const now = Date.now();
    stage(now);
    const oldSeg = join(root, `seg-${'0'.repeat(15)}a.coldseg`);
    writeFileSync(oldSeg, Buffer.alloc(128));
    const oldWhen = new Date(now - 20 * DAY_MS);
    utimesSync(oldSeg, oldWhen, oldWhen);

    expect(evictOlderThan(7, root, { canLockSegments: false })).toEqual({ removed: 2, freedBytes: 70 });
    expect(existsSync(oldSeg)).toBe(true);

    expect(clearColdCache(root, { canLockSegments: false })).toEqual({ removed: 2, freedBytes: 30 });
    expect(existsSync(oldSeg)).toBe(true);
  });

  it.runIf(DARWIN)(
    'never unlinks an active writer .coldseg locked via flock while still cleaning orphaned/inactive .coldseg files',
    async () => {
      const now = Date.now();
      stage(now);

      const activeSeg = join(root, `seg-${'0'.repeat(15)}1.coldseg`);
      const orphanOldSeg = join(root, `seg-${'0'.repeat(15)}2.coldseg`);
      const orphanFreshSeg = join(root, `seg-${'0'.repeat(15)}3.coldseg`);
      writeFileSync(activeSeg, Buffer.alloc(200));
      writeFileSync(orphanOldSeg, Buffer.alloc(300));
      writeFileSync(orphanFreshSeg, Buffer.alloc(150));

      const oldWhen = new Date(now - 15 * DAY_MS);
      const freshWhen = new Date(now - 0.5 * DAY_MS);
      // Age even the active segment past the cutoff to prove lock protection, not mtime, keeps it alive.
      utimesSync(activeSeg, oldWhen, oldWhen);
      utimesSync(orphanOldSeg, oldWhen, oldWhen);
      utimesSync(orphanFreshSeg, freshWhen, freshWhen);

      // 1. Cross-process exclusive flock (matches native ColdCacheManager's active segment lock).
      const lock = existsSync(PERL) ? await perlFlockExclusive(activeSeg) : null;
      const fallbackFd =
        lock === null
          ? openSync(activeSeg, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK | DARWIN_O_EXLOCK)
          : undefined;
      try {
        if (lock !== null) expect(lock.result).toBe('ok');

        // evictOlderThan removes old blocks + unlocked orphanOldSeg, but leaves locked activeSeg untouched.
        expect(evictOlderThan(7, root)).toEqual({ removed: 3, freedBytes: 370 }); // 30 + 40 + 300
        expect(existsSync(activeSeg)).toBe(true);
        expect(existsSync(orphanOldSeg)).toBe(false);
        expect(existsSync(orphanFreshSeg)).toBe(true);

        // clearColdCache removes remaining blocks + unlocked orphanFreshSeg, still preserving locked activeSeg.
        expect(clearColdCache(root)).toEqual({ removed: 3, freedBytes: 180 }); // 10 + 20 + 150
        expect(existsSync(activeSeg)).toBe(true);
        expect(existsSync(orphanFreshSeg)).toBe(false);
      } finally {
        if (lock !== null) await lock.release();
        if (fallbackFd !== undefined) closeSync(fallbackFd);
      }

      // 2. Once the active writer releases its lock (sealed/exited), clearColdCache cleans it up cleanly.
      expect(clearColdCache(root)).toEqual({ removed: 1, freedBytes: 200 });
      expect(existsSync(activeSeg)).toBe(false);
    },
  );

  it('reports exists:false and zero counts for a missing root', () => {
    const missing = join(root, 'does', 'not', 'exist');
    const info = scanColdCache(missing);
    expect(info.exists).toBe(false);
    expect(info.entryCount).toBe(0);
    expect(info.sidecarCount).toBe(0);
    expect(info.totalBytes).toBe(0);
    expect(info.sidecarBytes).toBe(0);
    expect(info.quotaBytes).toBe(0);
    expect(info.oldestMtime).toBeNull();
    expect(info.newestMtime).toBeNull();
    expect(info.ageHistogram).toEqual([
      { label: '<1d', count: 0, bytes: 0 },
      { label: '1-7d', count: 0, bytes: 0 },
      { label: '7-30d', count: 0, bytes: 0 },
      { label: '>30d', count: 0, bytes: 0 },
    ]);
  });

  it('defaults to ~/.cache/mlx-node/paged/v1, honoring MLX_COLD_CACHE_DIR', () => {
    const prev = process.env.MLX_COLD_CACHE_DIR;
    try {
      delete process.env.MLX_COLD_CACHE_DIR;
      expect(scanColdCache().root).toBe(join(homedir(), '.cache', 'mlx-node', 'paged', 'v1'));

      process.env.MLX_COLD_CACHE_DIR = root;
      expect(scanColdCache().root).toBe(join(root, 'mlx-paged-v1'));
    } finally {
      if (prev === undefined) delete process.env.MLX_COLD_CACHE_DIR;
      else process.env.MLX_COLD_CACHE_DIR = prev;
    }
  });
});

describe('scanStateTier', () => {
  it('counts state files, coalesced coldseg segments, and legacy blocks while ignoring non-canonical names', () => {
    const tier = join(root, 'tier');
    mkdirSync(tier);
    const now = Date.now();
    const state = join(tier, sidecarName(1, 'dflash2_state'));
    writeFileSync(state, Buffer.alloc(100));
    const stateWhen = new Date(now - 2 * DAY_MS);
    utimesSync(state, stateWhen, stateWhen);

    const segment = join(tier, `seg-${'0'.repeat(15)}1.coldseg`);
    writeFileSync(segment, Buffer.alloc(250));
    const segmentWhen = new Date(now - 10 * DAY_MS);
    utimesSync(segment, segmentWhen, segmentWhen);

    const legacy = join(tier, hexName(2));
    writeFileSync(legacy, Buffer.alloc(50));
    const legacyWhen = new Date(now - 0.5 * DAY_MS);
    utimesSync(legacy, legacyWhen, legacyWhen);

    // Not the tier's objects: lock, writer temp, quarantine, invalid segment names
    // (wrong length, uppercase hex, bad prefix/suffix), and foreign names.
    writeFileSync(join(tier, 'lock'), '');
    writeFileSync(join(tier, '.seg-0123456789abcdef.123.456.tmp'), Buffer.alloc(999));
    writeFileSync(join(tier, `.blocked.${sidecarName(3, 'dflash2_state')}.1.2`), Buffer.alloc(999));
    writeFileSync(join(tier, 'seg-XYZ.coldseg'), Buffer.alloc(999));
    writeFileSync(join(tier, 'seg-0123456789ABCDEF.coldseg'), Buffer.alloc(999));
    writeFileSync(join(tier, 'seg-0123456789abcde.coldseg'), Buffer.alloc(999));
    writeFileSync(join(tier, 'seg-0123456789abcdef0.coldseg'), Buffer.alloc(999));
    writeFileSync(join(tier, 'notes.txt'), 'foreign');

    const info = scanStateTier(tier, 1_000);
    expect(info).toMatchObject({
      root: tier,
      exists: true,
      stateCount: 1,
      stateBytes: 100,
      segmentCount: 1,
      segmentBytes: 250,
      blockCount: 1,
      blockBytes: 50,
      totalBytes: 400,
      quotaBytes: 1_000,
      quotaSource: 'engine',
    });
    expect(info.ageHistogram).toEqual([
      { label: '<1d', count: 1, bytes: 50 },
      { label: '1-7d', count: 1, bytes: 100 },
      { label: '7-30d', count: 1, bytes: 250 },
      { label: '>30d', count: 0, bytes: 0 },
    ]);
    expect(Math.abs((info.oldestMtime as number) - (now - 10 * DAY_MS))).toBeLessThan(2000);
    expect(Math.abs((info.newestMtime as number) - (now - 0.5 * DAY_MS))).toBeLessThan(2000);
  });

  it('reports the quota only when an engine reported one, and a missing folder as empty', () => {
    const tier = join(root, 'tier');
    mkdirSync(tier);
    writeFileSync(join(tier, sidecarName(1, 'dflash2_state')), Buffer.alloc(10));
    const withoutEngine = scanStateTier(tier);
    expect(withoutEngine.quotaBytes).toBe(0);
    expect(withoutEngine.quotaSource).toBe('none');
    expect(withoutEngine.totalBytes).toBe(10);

    const missing = scanStateTier(join(root, 'missing'), 2_000);
    expect(missing).toMatchObject({
      exists: false,
      stateCount: 0,
      segmentCount: 0,
      blockCount: 0,
      totalBytes: 0,
      quotaBytes: 2_000,
      quotaSource: 'engine',
      oldestMtime: null,
      newestMtime: null,
    });
    expect(missing.ageHistogram).toEqual([
      { label: '<1d', count: 0, bytes: 0 },
      { label: '1-7d', count: 0, bytes: 0 },
      { label: '7-30d', count: 0, bytes: 0 },
      { label: '>30d', count: 0, bytes: 0 },
    ]);
  });

  it('refuses a symlinked root and skips symlinked segment entries', () => {
    const real = join(root, 'real');
    mkdirSync(real);
    const realSeg = join(real, `seg-${'a'.repeat(16)}.coldseg`);
    writeFileSync(realSeg, Buffer.alloc(128));

    const linkedRoot = join(root, 'linked');
    symlinkSync(real, linkedRoot);
    expect(scanStateTier(linkedRoot).totalBytes).toBe(0);

    const tier = join(root, 'tier-with-link');
    mkdirSync(tier);
    symlinkSync(realSeg, join(tier, `seg-${'b'.repeat(16)}.coldseg`));
    expect(scanStateTier(tier).segmentCount).toBe(0);
    expect(scanStateTier(tier).totalBytes).toBe(0);
  });

  it('reuses cached scan snapshots for unchanged folders and invalidates immediately on dir or lock mutations or TTL expiry', () => {
    const tier = join(root, 'cached-tier');
    mkdirSync(tier);
    const lockPath = join(tier, 'lock');
    writeFileSync(lockPath, '');
    writeFileSync(join(tier, `seg-${'0'.repeat(15)}1.coldseg`), Buffer.alloc(100));

    let now = 1_750_000_000_000;
    const baseDirTime = new Date(now - 600_000);
    utimesSync(lockPath, baseDirTime, baseDirTime);
    utimesSync(tier, baseDirTime, baseDirTime);

    let walks = 0;
    const opts = {
      now: () => now,
      onWalk: () => {
        walks += 1;
      },
    };

    const first = scanStateTierCached(tier, 10_000, opts);
    expect(walks).toBe(1);
    expect(first).toMatchObject({ exists: true, segmentCount: 1, totalBytes: 100, quotaBytes: 10_000 });

    // Unchanged folder within TTL reuses cached snapshot with zero re-walks, while still reflecting updated limitBytes.
    now += 1_500;
    const second = scanStateTierCached(tier, null, opts);
    expect(walks).toBe(1);
    expect(second).toMatchObject({
      exists: true,
      segmentCount: 1,
      totalBytes: 100,
      quotaBytes: 0,
      quotaSource: 'none',
    });

    // Directory mutation (new file changing dir mtime) immediately invalidates and picks up the new object.
    writeFileSync(join(tier, sidecarName(3, 'dflash2_state')), Buffer.alloc(50));
    const mutatedDirTime = new Date(now);
    utimesSync(tier, mutatedDirTime, mutatedDirTime);
    const third = scanStateTierCached(tier, 20_000, opts);
    expect(walks).toBe(2);
    expect(third).toMatchObject({
      exists: true,
      segmentCount: 1,
      stateCount: 1,
      totalBytes: 150,
      quotaBytes: 20_000,
      quotaSource: 'engine',
    });

    // Lock mtime change invalidates even when dir mtime is unchanged.
    const touchedLock = new Date(now + 10_000);
    utimesSync(lockPath, touchedLock, touchedLock);
    scanStateTierCached(tier, 20_000, opts);
    expect(walks).toBe(3);

    // TTL expiry re-walks so age histogram buckets stay fresh across day boundaries.
    now += STATE_TIER_SCAN_TTL_MS;
    scanStateTierCached(tier, 20_000, opts);
    expect(walks).toBe(4);
  });

  it('bounds state-tier directory walks cleanly at maxEntries and resumes cached walks to completion', () => {
    const tier = join(root, 'bounded-tier');
    mkdirSync(tier);
    for (let i = 1; i <= 4; i += 1) {
      writeFileSync(join(tier, `seg-${i.toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(10));
    }

    // Non-cached bounded scan reports complete: false when truncated.
    const capped = scanStateTier(tier, null, { maxEntries: 2 });
    expect(capped).toMatchObject({ exists: true, segmentCount: 2, totalBytes: 20, complete: false });

    // Cached resumable walk: call 1 returns partial (complete: false), call 2 resumes to EOF
    // (complete: true with all 4 files), and call 3 hits the completed cache without re-walking.
    let now = 1_750_000_000_000;
    const baseTime = new Date(now - 600_000);
    utimesSync(tier, baseTime, baseTime);
    let walks = 0;
    const opts = {
      maxEntries: 2,
      now: () => now,
      onWalk: () => {
        walks += 1;
      },
    };

    const call1 = scanStateTierCached(tier, null, opts);
    expect(call1).toMatchObject({ exists: true, segmentCount: 2, totalBytes: 20, complete: false });
    expect(walks).toBe(1);

    const call2 = scanStateTierCached(tier, null, opts);
    expect(call2).toMatchObject({ exists: true, segmentCount: 4, totalBytes: 40, complete: true });
    expect(walks).toBe(2);

    now += 1_000;
    const call3 = scanStateTierCached(tier, null, opts);
    expect(call3).toMatchObject({ exists: true, segmentCount: 4, totalBytes: 40, complete: true });
    expect(walks).toBe(2);
  });

  it('resets an in-progress state-tier walk cleanly when the directory mutates mid-walk', () => {
    const tier = join(root, 'mutating-tier');
    mkdirSync(tier);
    for (let i = 1; i <= 4; i += 1) {
      writeFileSync(join(tier, `seg-${i.toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(10));
    }
    let now = 1_750_000_000_000;
    const initialTime = new Date(now - 600_000);
    utimesSync(tier, initialTime, initialTime);

    const first = scanStateTierCached(tier, null, { maxEntries: 2, now: () => now });
    expect(first).toMatchObject({ segmentCount: 2, totalBytes: 20, complete: false });

    // Add a 5th file and advance dir mtime mid-walk: cursor must reset and converge to 5 files.
    writeFileSync(join(tier, `seg-${(5).toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(25));
    const mutatedTime = new Date(now);
    utimesSync(tier, mutatedTime, mutatedTime);

    const afterMutation1 = scanStateTierCached(tier, null, { maxEntries: 2, now: () => now });
    expect(afterMutation1.complete).toBe(false);
    expect(afterMutation1.segmentCount).toBe(2);

    const afterMutation2 = scanStateTierCached(tier, null, { maxEntries: 2, now: () => now });
    expect(afterMutation2.complete).toBe(false);
    expect(afterMutation2.segmentCount).toBe(4);

    const afterMutation3 = scanStateTierCached(tier, null, { maxEntries: 2, now: () => now });
    expect(afterMutation3).toMatchObject({ segmentCount: 5, totalBytes: 65, complete: true });
  });

  it('shares a single request budget across multiple folders and caps concurrent open walks', () => {
    const dirs: string[] = [];
    for (let d = 0; d < OPEN_STATE_WALKS_MAX + 2; d += 1) {
      const dir = join(root, `shared-${String(d)}`);
      mkdirSync(dir);
      for (let f = 1; f <= 3; f += 1) {
        writeFileSync(join(dir, `seg-${f.toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(10));
      }
      dirs.push(dir);
    }

    // Request 1 with shared budget of 2 entries: folder 0 steps 2 entries, folder 1 gets 0 budget.
    const req1 = createStateTierScanBudget({ maxEntries: 2 });
    const d0r1 = scanStateTierCached(dirs[0]!, null, { budget: req1 });
    const d1r1 = scanStateTierCached(dirs[1]!, null, { budget: req1 });
    expect(d0r1).toMatchObject({ segmentCount: 2, complete: false });
    expect(d1r1).toMatchObject({ segmentCount: 0, complete: false });
    expect(req1.remainingEntries).toBe(0);

    // Open up to OPEN_STATE_WALKS_MAX walks (1 entry each); the (OPEN_STATE_WALKS_MAX + 1)th defers without throwing.
    for (let d = 1; d < OPEN_STATE_WALKS_MAX; d += 1) {
      expect(scanStateTierCached(dirs[d]!, null, { maxEntries: 1 }).complete).toBe(false);
    }
    const deferred = scanStateTierCached(dirs[OPEN_STATE_WALKS_MAX]!, null, { maxEntries: 10 });
    expect(deferred).toMatchObject({ segmentCount: 0, complete: false });

    // Pruning unlisted walks frees slots so the deferred folder can complete cleanly.
    pruneStateTierWalks(new Set([dirs[OPEN_STATE_WALKS_MAX]!]));
    const completed = scanStateTierCached(dirs[OPEN_STATE_WALKS_MAX]!, null, { maxEntries: 10 });
    expect(completed).toMatchObject({ segmentCount: 3, totalBytes: 30, complete: true });
  });

  it('does not report opendirSync or readSync errors as complete and preserves prior completed snapshots', () => {
    const tier = join(root, 'errored-tier');
    mkdirSync(tier);
    const seg1 = `seg-${(1).toString(16).padStart(16, '0')}.coldseg`;
    const seg2 = `seg-${(2).toString(16).padStart(16, '0')}.coldseg`;
    const seg3 = `seg-${(3).toString(16).padStart(16, '0')}.coldseg`;
    writeFileSync(join(tier, seg1), Buffer.alloc(10));
    writeFileSync(join(tier, seg2), Buffer.alloc(10));
    writeFileSync(join(tier, seg3), Buffer.alloc(10));

    let now = 1_750_000_000_000;
    const baseTime = new Date(now - 600_000);
    utimesSync(tier, baseTime, baseTime);

    const makeErrno = (code: string): NodeJS.ErrnoException => {
      const err = new Error(code) as NodeJS.ErrnoException;
      err.code = code;
      return err;
    };

    // Uncached scanStateTier also reports complete: false + readError on opendir failure.
    const uncachedErr = scanStateTier(tier, null, {
      openDir: () => {
        throw makeErrno('EACCES');
      },
    });
    expect(uncachedErr).toMatchObject({ exists: true, totalBytes: 0, complete: false, readError: 'EACCES' });

    // Cached scan with opendirSync error on a never-scanned folder returns complete: false and does not cache done.
    const firstErr = scanStateTierCached(tier, null, {
      now: () => now,
      openDir: () => {
        throw makeErrno('EIO');
      },
    });
    expect(firstErr).toMatchObject({ exists: true, segmentCount: 0, totalBytes: 0, complete: false, readError: 'EIO' });

    // A healthy scan immediately succeeds (the earlier EIO was not stored as a completed snapshot).
    const clean = scanStateTierCached(tier, null, { now: () => now });
    expect(clean).toMatchObject({ exists: true, segmentCount: 3, totalBytes: 30, complete: true });
    expect(clean.readError).toBeUndefined();

    // Mid-walk readSync error after TTL expiry closes the broken cursor and preserves the prior complete snapshot.
    now += STATE_TIER_SCAN_TTL_MS;
    let closed = false;
    let reads = 0;
    const failingDir = {
      readSync: () => {
        reads += 1;
        if (reads === 1) return { name: seg1 } as Dirent;
        throw makeErrno('EIO');
      },
      closeSync: () => {
        closed = true;
      },
    } as unknown as Dir;
    const midWalkErr = scanStateTierCached(tier, null, {
      now: () => now,
      openDir: () => failingDir,
    });
    expect(closed).toBe(true);
    expect(midWalkErr).toMatchObject({
      exists: true,
      segmentCount: 3,
      totalBytes: 30,
      complete: false,
      readError: 'EIO',
    });

    // Mid-walk readSync error on a never-scanned folder returns partial count with complete: false + readError.
    const freshTier = join(root, 'fresh-errored-tier');
    mkdirSync(freshTier);
    writeFileSync(join(freshTier, seg1), Buffer.alloc(10));
    writeFileSync(join(freshTier, seg2), Buffer.alloc(10));
    let freshClosed = false;
    let freshReads = 0;
    const freshFailingDir = {
      readSync: () => {
        freshReads += 1;
        if (freshReads === 1) return { name: seg1 } as Dirent;
        throw makeErrno('EIO');
      },
      closeSync: () => {
        freshClosed = true;
      },
    } as unknown as Dir;
    const freshPartialErr = scanStateTierCached(freshTier, null, {
      now: () => now,
      openDir: () => freshFailingDir,
    });
    expect(freshClosed).toBe(true);
    expect(freshPartialErr).toMatchObject({
      exists: true,
      segmentCount: 1,
      totalBytes: 10,
      complete: false,
      readError: 'EIO',
    });

    // Real filesystem chmod 0o000 check on non-root POSIX hosts.
    if (process.platform !== 'win32' && process.geteuid?.() !== 0) {
      const permTier = join(root, 'chmod-tier');
      mkdirSync(permTier);
      writeFileSync(join(permTier, seg1), Buffer.alloc(40));
      const initial = scanStateTierCached(permTier, null, { now: () => now });
      expect(initial).toMatchObject({ exists: true, segmentCount: 1, totalBytes: 40, complete: true });
      try {
        chmodSync(permTier, 0o000);
        const denied = scanStateTierCached(permTier, null, { now: () => now });
        expect(denied).toMatchObject({
          exists: true,
          segmentCount: 1,
          totalBytes: 40,
          complete: false,
          readError: 'EACCES',
        });
      } finally {
        chmodSync(permTier, 0o755);
      }
      const recovered = scanStateTierCached(permTier, null, { now: () => now });
      expect(recovered).toMatchObject({ exists: true, segmentCount: 1, totalBytes: 40, complete: true });
      expect(recovered.readError).toBeUndefined();
    }
  });

  it('converges all >256 folders in scanStateTiersBatch without LRU eviction or starvation', () => {
    const count = STATE_TIER_SCAN_CACHE_MAX + 14; // 270 folders (> 256 LRU base cap)
    const items: Array<{ root: string; limitBytes: number | null }> = [];
    for (let i = 0; i < count; i += 1) {
      const dir = join(root, `batch-${String(i).padStart(3, '0')}`);
      mkdirSync(dir);
      writeFileSync(join(dir, `seg-${(1).toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(10));
      writeFileSync(join(dir, `seg-${(2).toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(15));
      items.push({ root: dir, limitBytes: (i + 1) * 100 });
    }

    const now = 1_750_000_000_000;
    let walks = 0;
    let results = scanStateTiersBatch(items, {
      maxEntries: 20,
      now: () => now,
      onWalk: () => {
        walks += 1;
      },
    });
    let calls = 1;
    while (results.some((disk) => disk.complete !== true) && calls < 100) {
      results = scanStateTiersBatch(items, {
        maxEntries: 20,
        now: () => now,
        onWalk: () => {
          walks += 1;
        },
      });
      calls += 1;
    }

    expect(results).toHaveLength(count);
    expect(calls).toBeLessThan(100);
    for (let i = 0; i < count; i += 1) {
      expect(results[i]).toMatchObject({
        root: items[i]!.root,
        exists: true,
        segmentCount: 2,
        totalBytes: 25,
        quotaBytes: (i + 1) * 100,
        complete: true,
      });
      expect(results[i]!.readError).toBeUndefined();
    }

    // Subsequent call reuses all 270 cached snapshots with zero filesystem walks (no LRU thrash).
    const walksBeforeReuse = walks;
    const reused = scanStateTiersBatch(items, {
      maxEntries: 20,
      now: () => now,
      onWalk: () => {
        walks += 1;
      },
    });
    expect(walks).toBe(walksBeforeReuse);
    expect(reused.every((disk) => disk.complete === true)).toBe(true);
  });

  it('prevents starvation of later folders behind a continuously mutating earlier folder', () => {
    const busyDir = join(root, 'tier-0-busy');
    const laterDirs = [join(root, 'tier-1'), join(root, 'tier-2'), join(root, 'tier-3')];
    mkdirSync(busyDir);
    for (let f = 1; f <= 6; f += 1) {
      writeFileSync(join(busyDir, `seg-${f.toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(10));
    }
    for (const dir of laterDirs) {
      mkdirSync(dir);
      writeFileSync(join(dir, `seg-${(1).toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(10));
      writeFileSync(join(dir, `seg-${(2).toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(10));
    }
    const items = [busyDir, ...laterDirs].map((dir) => ({ root: dir, limitBytes: null }));

    let now = 1_750_000_000_000;
    const touchBusy = (): void => {
      now += 100;
      const when = new Date(now);
      utimesSync(busyDir, when, when);
    };

    // Group 1 (initial scans): later folders complete even while tier-0 mutates before every call.
    let results = scanStateTiersBatch(items, { maxEntries: 3, now: () => now });
    for (let step = 0; step < 10 && results.slice(1).some((d) => d.complete !== true); step += 1) {
      touchBusy();
      results = scanStateTiersBatch(items, { maxEntries: 3, now: () => now });
    }
    for (const disk of results.slice(1)) {
      expect(disk).toMatchObject({ exists: true, segmentCount: 2, totalBytes: 20, complete: true });
    }

    // Group 2 (refresh scans): once tier-0 also has a completed snapshot, mutating tier-0 on every call
    // still allows mutated later folders to refresh to completion.
    scanStateTiersBatch(items, { maxEntries: 20, now: () => now });
    for (const dir of laterDirs.slice(0, 2)) {
      writeFileSync(join(dir, `seg-${(3).toString(16).padStart(16, '0')}.coldseg`), Buffer.alloc(15));
      const mutated = new Date(now + 50);
      utimesSync(dir, mutated, mutated);
    }

    let refreshed = results;
    for (let step = 0; step < 10; step += 1) {
      touchBusy();
      refreshed = scanStateTiersBatch(items, { maxEntries: 3, now: () => now });
      if (
        refreshed[1]!.complete &&
        refreshed[1]!.totalBytes === 35 &&
        refreshed[2]!.complete &&
        refreshed[2]!.totalBytes === 35
      ) {
        break;
      }
    }
    expect(refreshed[1]).toMatchObject({ segmentCount: 3, totalBytes: 35, complete: true });
    expect(refreshed[2]).toMatchObject({ segmentCount: 3, totalBytes: 35, complete: true });
  });
});

describe('clearColdCache', () => {
  it('removes only canonical blocks and leaves foreign files intact', () => {
    stage(Date.now());

    const result = clearColdCache(root);
    expect(result.removed).toBe(4);
    expect(result.freedBytes).toBe(100);

    for (const block of STAGED) expect(existsSync(join(root, block.name))).toBe(false);
    for (const stranger of STRANGERS) expect(existsSync(join(root, stranger))).toBe(true);

    // A rescan now sees no canonical blocks but the directory still exists.
    const after = scanColdCache(root);
    expect(after.exists).toBe(true);
    expect(after.entryCount).toBe(0);
    expect(after.totalBytes).toBe(0);
  });

  it('is a no-op for a missing root', () => {
    const result = clearColdCache(join(root, 'nope'));
    expect(result).toEqual({ removed: 0, freedBytes: 0 });
  });
});

describe('evictOlderThan', () => {
  it('removes only blocks older than the cutoff, leaving newer blocks and strangers', () => {
    stage(Date.now());

    const result = evictOlderThan(7, root);
    expect(result.removed).toBe(2); // 10d + 40d
    expect(result.freedBytes).toBe(70); // 30 + 40

    expect(existsSync(join(root, hexName(1)))).toBe(true); // 0.5d kept
    expect(existsSync(join(root, hexName(2)))).toBe(true); // 3d kept
    expect(existsSync(join(root, hexName(3)))).toBe(false); // 10d evicted
    expect(existsSync(join(root, hexName(4)))).toBe(false); // 40d evicted
    for (const stranger of STRANGERS) expect(existsSync(join(root, stranger))).toBe(true);

    // Remaining canonical blocks are exactly the two kept ones.
    const names = readdirSync(root).filter(isCanonicalBlockName);
    expect(names.sort()).toEqual([hexName(1), hexName(2)].sort());
  });

  it('is a no-op for a missing root', () => {
    const result = evictOlderThan(7, join(root, 'nope'));
    expect(result).toEqual({ removed: 0, freedBytes: 0 });
  });
});

// Finding 3: a symlinked cache root must be refused, matching the native tier's
// opener (cold_cache.rs `symlink_metadata` root check). clear/evict must never
// unlink through the symlink into foreign files.
describe('symlinked cold-cache root (Finding 3)', () => {
  it('is not traversed and its target block is never deleted by clear/evict', () => {
    const victimBase = mkdtempSync(join(tmpdir(), 'dash-cold-victim-'));
    try {
      // A foreign canonical-looking block behind a symlinked root, aged well past
      // any eviction cutoff so a followed symlink would definitely delete it.
      const block = join(victimBase, hexName(1));
      const segment = join(victimBase, `seg-${'0'.repeat(15)}1.coldseg`);
      writeFileSync(block, Buffer.alloc(10));
      writeFileSync(segment, Buffer.alloc(20));
      const old = new Date(Date.now() - 40 * DAY_MS);
      utimesSync(block, old, old);
      utimesSync(segment, old, old);

      const linkRoot = join(root, 'link-to-victim');
      symlinkSync(victimBase, linkRoot);

      // Not traversed: nothing listed, nothing removed.
      expect(scanColdCache(linkRoot).entryCount).toBe(0);
      expect(clearColdCache(linkRoot)).toEqual({ removed: 0, freedBytes: 0 });
      expect(evictOlderThan(7, linkRoot)).toEqual({ removed: 0, freedBytes: 0 });

      // The foreign targets survive untouched.
      expect(existsSync(block)).toBe(true);
      expect(existsSync(segment)).toBe(true);
    } finally {
      rmSync(victimBase, { recursive: true, force: true });
    }
  });
});

// Finding 11: the Cache page's "Clear all" builds `{ all: true }` (not
// `undefined`). The `mutate` client omits the request body entirely when it is
// `undefined`, so the old clear-all body reached the server as an empty payload
// that `handleCacheDelete` rejects with 400 (its explicit `{all:true}` guard).
// This pins the client contract for both the clear and evict request bodies.
describe('cache DELETE request body (Cache page → mutate)', () => {
  it('sends {all:true} for clear and {olderThanDays} for evict, and no body for undefined', async () => {
    // Driven over a real port pair, so what is asserted is the `ApiCall` that
    // actually reaches the runtime after a structured clone — not an intermediate
    // the client happens to build.
    const calls: ApiCall[] = [];
    const { port1, port2 } = new MessageChannel();
    port1.unref();
    port2.unref();
    const dispose = serveRuntimeOverPort(
      {
        call: async (call: ApiCall) => {
          calls.push(call);
          return { ok: true, status: 200, body: { removed: 0, freedBytes: 0 } };
        },
        subscribe: () => () => {},
        watchLive: () => () => {},
      },
      bindEventTargetPort(port2),
    );
    connectDashboardApi(bindEventTargetPort(port1));

    try {
      // The bodies cache.tsx constructs per action kind.
      await mutate('DELETE', '/cache', { all: true });
      await mutate('DELETE', '/cache', { olderThanDays: 7 });
      // The OLD clear-all body: an omitted payload the server rejects.
      await mutate('DELETE', '/cache', undefined);
    } finally {
      disconnectDashboardApi();
      dispose();
    }

    expect(calls).toHaveLength(3);
    expect(calls[0]).toEqual({ method: 'DELETE', path: '/api/cache', body: { all: true } });
    expect(calls[1]).toEqual({ method: 'DELETE', path: '/api/cache', body: { olderThanDays: 7 } });
    // An omitted body must not become `{}` or `null` on the way across: the
    // handler's ambiguous-body 400 is what distinguishes it from a real clear-all.
    expect(calls[2]).toEqual({ method: 'DELETE', path: '/api/cache' });
    expect('body' in calls[2]).toBe(false);
  });
});

/**
 * F2 — the Blocks tile and the Blocks-by-age chart disagreed by exactly
 * `sidecarCount` (136 vs 138). Both numbers were correct; both were LABELLED
 * "blocks". `entryCount` is KV blocks alone, while the histogram (and
 * `totalBytes`, and both mtimes) covers blocks AND sidecars because clear/evict
 * remove both.
 *
 * These run the real filesystem scan and then the real UI counting helpers on
 * its output, so the invariant is asserted end-to-end rather than against a
 * hand-written literal that could agree with itself.
 */
describe('cold-tier object counting (Cache page ↔ scan)', () => {
  it('reports the histogram total as OBJECTS, matching blocks + sidecars', () => {
    const now = Date.now();
    stage(now);
    // Two sidecars beside the four blocks — the 138-vs-136 shape, in miniature.
    for (const [index, group, ageDays] of [
      [5, 'conv_state', 0.5],
      [6, 'sliding_window', 10],
    ] as const) {
      const path = join(root, sidecarName(index, group));
      writeFileSync(path, Buffer.alloc(5));
      const when = new Date(now - ageDays * DAY_MS);
      utimesSync(path, when, when);
    }

    const info = scanColdCache(root);
    const counts = coldObjectCounts(info);

    // The tile's own number, unchanged and still blocks-only.
    expect(counts.blocks).toBe(info.entryCount);
    expect(counts.sidecars).toBe(info.sidecarCount);
    // THE INVARIANT: whatever the chart totals is what `objects` reports. A
    // tile driven by `blocks` disagrees with this chart by `sidecars`.
    expect(counts.objects).toBe(info.ageHistogram.reduce((n, b) => n + b.count, 0));
    expect(counts.objects).toBe(6);
    expect(counts.blocks).toBe(4);
    expect(counts.sidecars).toBe(2);
    // And the two really are different numbers here, so the assertion above is
    // not passing by coincidence on an all-blocks fixture.
    expect(counts.objects).not.toBe(counts.blocks);
  });

  it('counts sidecars in the eviction preview, matching what evictOlderThan unlinks', () => {
    const now = Date.now();
    stage(now);
    // One sidecar older than 7 days: it WILL be unlinked, so the preview the
    // confirm dialog shows has to include it.
    const old = join(root, sidecarName(6, 'sliding_window'));
    writeFileSync(old, Buffer.alloc(5));
    const when = new Date(now - 10 * DAY_MS);
    utimesSync(old, when, when);

    const preview = evictPreview(scanColdCache(root).ageHistogram, 7);
    const actual = evictOlderThan(7, root);
    expect(preview.count).toBe(actual.removed);
    expect(preview.bytes).toBe(actual.freedBytes);
    // blocks #3 (10d) + #4 (40d) + the sidecar.
    expect(actual.removed).toBe(3);
  });

  /**
   * `startIndex` has THREE arms and only the middle one was reachable from a
   * test: `days = 7` maps to 2 under both `days >= 30 ? 3 : days >= 7 ? 2 : 1`
   * and the collapsed `days >= 30 ? 3 : 2`, so the obvious mutation was a no-op
   * and the 1-day and 30-day arms shipped unexercised. Both are reachable from
   * the page's own `EVICT_OPTIONS`.
   *
   * Each case is oracled against `evictOlderThan` at the same threshold — the
   * function the dialog is predicting — rather than against a hand-computed
   * number, so the preview cannot drift from the deletion.
   */
  for (const [days, removed, freed] of [
    [1, 3, 90], // #2 (3d) + #3 (10d) + #4 (40d)
    [7, 2, 70], // #3 + #4
    [30, 1, 40], // #4
  ] as const) {
    it(`previews exactly what evictOlderThan(${days}) removes`, () => {
      stage(Date.now());
      const preview = evictPreview(scanColdCache(root).ageHistogram, days);
      const actual = evictOlderThan(days, root);
      expect(preview.count).toBe(actual.removed);
      expect(preview.bytes).toBe(actual.freedBytes);
      // Pinned so a fixture that stopped straddling the boundary (making the
      // oracle agree trivially at 0) would be caught too.
      expect(actual.removed).toBe(removed);
      expect(actual.freedBytes).toBe(freed);
    });
  }

  it('does not grey out the Evict button when the only evictable objects sit in the 1-7d bucket', () => {
    // The live consequence of the untested 1-day arm: the page disables Evict
    // on `evictP.count === 0`, so a preview that skipped the 1-7d bucket left
    // occupied quota with no way to clear it — the same dead end the
    // sidecar-only fix closed.
    const histogram = [
      { label: '<1d', count: 1, bytes: 25 },
      { label: '1-7d', count: 5, bytes: 500 },
      { label: '7-30d', count: 0, bytes: 0 },
      { label: '>30d', count: 0, bytes: 0 },
    ];
    expect(evictPreview(histogram, 1)).toEqual({ count: 5, bytes: 500 });
    // …and the other two thresholds genuinely have nothing to offer here, so
    // the 1-day arm is the only thing standing between the user and the quota.
    expect(evictPreview(histogram, 7)).toEqual({ count: 0, bytes: 0 });
    expect(evictPreview(histogram, 30)).toEqual({ count: 0, bytes: 0 });
  });

  it('counts and clears the Flash Next state objects as sidecars', () => {
    writeFileSync(join(root, sidecarName(10, 'dflash2_state')), Buffer.alloc(5));
    writeFileSync(join(root, sidecarName(11, 'hybrid_draft')), Buffer.alloc(6));

    const info = scanColdCache(root);
    expect(info.sidecarCount).toBe(2);
    expect(info.sidecarBytes).toBe(11);
    expect(clearColdCache(root)).toEqual({ removed: 2, freedBytes: 11 });
  });

  it('treats a sidecar-only tier as non-empty so its quota is clearable', () => {
    // Reachable state: blocks evicted, sidecars left behind. Gating the
    // destructive controls on `entryCount` showed occupied quota the UI refused
    // to clear, and the age chart claimed "no blocks persisted yet".
    const solo = join(root, sidecarName(9, 'dflash2_state'));
    writeFileSync(solo, Buffer.alloc(64));

    const info = scanColdCache(root);
    expect(info.entryCount).toBe(0);
    expect(info.totalBytes).toBeGreaterThan(0);
    expect(coldObjectCounts(info).objects).toBe(1);
    expect(clearColdCache(root).removed).toBe(1);
  });

  const HEALTHY = {
    sidecarCaptureReached: 20,
    sidecarChainEmpty: 1,
    sidecarBoundarySkips: 2,
    sidecarAlreadyPersisted: 16,
    sidecarEnqueued: 1,
    sidecarInstalled: 15,
  };

  it('reads a healthy hybrid run with no alarm', () => {
    const reading = sidecarReading(HEALTHY, { unrootedSidecarCaptures: 0 }, 100);
    expect(reading).toMatchObject({ captures: 20, written: 1, persisted: 16, noAnchor: 3, installed: 15 });
    expect(reading.replayed).toBe(false);
    expect(reading.stranded).toBe(false);
  });

  it('flags restored prefixes whose state was on disk but never installed', () => {
    expect(sidecarReading({ ...HEALTHY, sidecarInstalled: 0 }, undefined, 5).replayed).toBe(true);
    // No restore happened, so nothing was replayed in its place.
    expect(sidecarReading({ ...HEALTHY, sidecarInstalled: 0 }, undefined, 0).replayed).toBe(false);
  });

  it('flags captures that never wrote nor found a sidecar', () => {
    const reading = sidecarReading({ ...HEALTHY, sidecarEnqueued: 0, sidecarAlreadyPersisted: 0 }, undefined, 0);
    expect(reading.stranded).toBe(true);
  });

  it('reads a dense family as zero captures and no alarm, and keeps unrooted captures apart', () => {
    const dense = sidecarReading(
      {
        sidecarCaptureReached: 0,
        sidecarChainEmpty: 0,
        sidecarBoundarySkips: 0,
        sidecarAlreadyPersisted: 0,
        sidecarEnqueued: 0,
        sidecarInstalled: 0,
      },
      { unrootedSidecarCaptures: 0 },
      50,
    );
    expect(dense).toMatchObject({ captures: 0, stranded: false, replayed: false, unrooted: 0 });
    expect(sidecarReading(undefined, { unrootedSidecarCaptures: 34 }, 0).unrooted).toBe(34);
  });

  it('gives a day with no lookup a null hit rate, never 0 %', () => {
    const series = hitRateSeries(
      [
        { t: 100, hits: 3, misses: 1 },
        { t: 100, hits: 1, misses: 0 },
        { t: 300, hits: 0, misses: 2 },
      ],
      [100, 200, 300],
    );
    expect(series).toEqual([
      { t: 100, rate: 80, lookups: 5, hits: 4 },
      { t: 200, rate: null, lookups: 0, hits: 0 },
      { t: 300, rate: 0, lookups: 2, hits: 0 },
    ]);
  });
});
