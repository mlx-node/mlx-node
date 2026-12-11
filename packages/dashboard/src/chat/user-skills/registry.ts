/**
 * Atomic `0600` provenance registry (`~/.mlx-node/chat/skills-registry.json`).
 *
 * Tracks Portato-installed user and project skills (source, commit SHA, timestamps, and installed file hashes)
 * without polluting user git repositories with hidden metadata files.
 */

import { chmod, mkdir, readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';

import { ApiError } from '../../api/errors.js';
import { writeFileAtomic } from '../paths.js';
import { realFolder } from '../work-folder.js';
import { normalizeRelSubdir } from './scanner.js';
import type { SkillProvenance, SkillProvenanceSource, SkillScope } from './types.js';

interface RegistryFile {
  version: 1;
  entries: SkillProvenance[];
}

type LoadResult = { ok: true; entries: SkillProvenance[] } | { ok: false; corrupt: true };

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function parseSource(raw: unknown): SkillProvenanceSource | null {
  if (!isPlainObject(raw)) return null;
  if (raw.kind === 'git') {
    if (typeof raw.raw !== 'string' || typeof raw.url !== 'string' || typeof raw.sha !== 'string') return null;
    if (raw.ref !== undefined && typeof raw.ref !== 'string') return null;
    if (raw.subdir !== undefined && typeof raw.subdir !== 'string') return null;
    return {
      kind: 'git',
      raw: raw.raw,
      url: raw.url,
      ...(raw.ref === undefined ? {} : { ref: raw.ref }),
      ...(raw.subdir === undefined ? {} : { subdir: raw.subdir }),
      sha: raw.sha,
    };
  }
  if (raw.kind === 'marketplace') {
    if (typeof raw.marketplace !== 'string' || typeof raw.plugin !== 'string') return null;
    if (raw.sourceKind !== undefined && raw.sourceKind !== 'local' && raw.sourceKind !== 'external-git') return null;
    if (raw.marketplaceUrl !== undefined && typeof raw.marketplaceUrl !== 'string') return null;
    if (raw.marketplacePath !== undefined && typeof raw.marketplacePath !== 'string') return null;
    if (raw.sourceUrl !== undefined && typeof raw.sourceUrl !== 'string') return null;
    if (raw.subdir !== undefined && typeof raw.subdir !== 'string') return null;
    if (raw.sha !== undefined && typeof raw.sha !== 'string') return null;
    return {
      kind: 'marketplace',
      marketplace: raw.marketplace,
      plugin: raw.plugin,
      ...(raw.sourceKind === undefined ? {} : { sourceKind: raw.sourceKind }),
      ...(raw.marketplaceUrl === undefined ? {} : { marketplaceUrl: raw.marketplaceUrl }),
      ...(raw.marketplacePath === undefined ? {} : { marketplacePath: raw.marketplacePath }),
      ...(raw.sourceUrl === undefined ? {} : { sourceUrl: raw.sourceUrl }),
      ...(raw.subdir === undefined ? {} : { subdir: raw.subdir }),
      ...(raw.sha === undefined ? {} : { sha: raw.sha }),
    };
  }
  if (raw.kind === 'local') {
    if (typeof raw.path !== 'string') return null;
    return { kind: 'local', path: raw.path };
  }
  return null;
}

function parseFilesMap(raw: unknown): Record<string, string> | null {
  if (!isPlainObject(raw)) return null;
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(raw)) {
    if (typeof v !== 'string') return null;
    out[k] = v;
  }
  return out;
}

function parseExecutablesList(raw: unknown): string[] | null {
  if (!Array.isArray(raw)) return null;
  const out = new Set<string>();
  for (const item of raw) {
    if (typeof item !== 'string' || item === '') return null;
    const normalized = normalizeRelSubdir(item);
    if (normalized === null || normalized !== item) return null;
    out.add(item);
  }
  return [...out].sort();
}

function parseEntry(raw: unknown): SkillProvenance | null {
  if (!isPlainObject(raw)) return null;
  const scope = raw.scope;
  if (scope !== 'user' && scope !== 'project') return null;
  if (typeof raw.targetRoot !== 'string' || raw.targetRoot === '') return null;
  if (typeof raw.name !== 'string' || raw.name === '') return null;
  const source = parseSource(raw.source);
  if (source === null) return null;
  if (typeof raw.installedAt !== 'number' || !Number.isFinite(raw.installedAt)) return null;
  if (typeof raw.updatedAt !== 'number' || !Number.isFinite(raw.updatedAt)) return null;
  const files = parseFilesMap(raw.files);
  if (files === null) return null;
  let executables: string[] | undefined;
  if (raw.executables !== undefined) {
    const parsedExec = parseExecutablesList(raw.executables);
    if (parsedExec === null) return null;
    executables = parsedExec;
  }
  let skippedHooksOrMcp: string[] | undefined;
  if (raw.skippedHooksOrMcp !== undefined) {
    if (!Array.isArray(raw.skippedHooksOrMcp) || !raw.skippedHooksOrMcp.every((item) => typeof item === 'string')) {
      return null;
    }
    skippedHooksOrMcp = [...raw.skippedHooksOrMcp];
  }
  let lastTxId: string | undefined;
  if (raw.lastTxId !== undefined) {
    if (typeof raw.lastTxId !== 'string' || raw.lastTxId === '' || raw.lastTxId.includes('\0')) {
      return null;
    }
    lastTxId = raw.lastTxId;
  }
  return {
    scope,
    targetRoot: raw.targetRoot,
    name: raw.name,
    source,
    installedAt: raw.installedAt,
    updatedAt: raw.updatedAt,
    files,
    ...(executables === undefined ? {} : { executables }),
    ...(skippedHooksOrMcp === undefined ? {} : { skippedHooksOrMcp }),
    ...(lastTxId === undefined ? {} : { lastTxId }),
  };
}

/** Normalizes a target root path so macOS symlinks/firmlinks (`/var` vs `/private/var`) match consistently. */
export function normalizeTargetRoot(targetRoot: string): string {
  return realFolder(resolve(targetRoot));
}

function entryKey(scope: SkillScope, targetRoot: string, name: string): string {
  return `${scope}\0${normalizeTargetRoot(targetRoot)}\0${name}`;
}

export class SkillsRegistry {
  private readonly filePath: string;

  constructor(filePath: string) {
    this.filePath = filePath;
  }

  private async load(): Promise<LoadResult> {
    let text: string;
    try {
      text = await readFile(this.filePath, 'utf8');
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') {
        return { ok: true, entries: [] };
      }
      throw error;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      return { ok: false, corrupt: true };
    }
    if (!isPlainObject(parsed) || parsed.version !== 1 || !Array.isArray(parsed.entries)) {
      return { ok: false, corrupt: true };
    }
    const entries: SkillProvenance[] = [];
    for (const raw of parsed.entries) {
      const entry = parseEntry(raw);
      if (entry === null) return { ok: false, corrupt: true };
      entries.push(entry);
    }
    return { ok: true, entries };
  }

  private async save(entries: readonly SkillProvenance[]): Promise<void> {
    const dir = dirname(this.filePath);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700);
    const payload: RegistryFile = { version: 1, entries: [...entries] };
    await writeFileAtomic(this.filePath, `${JSON.stringify(payload, null, 2)}\n`, 0o600);
  }

  async list(): Promise<SkillProvenance[]> {
    const loaded = await this.load();
    return loaded.ok ? loaded.entries : [];
  }

  async find(scope: SkillScope, targetRoot: string, name: string): Promise<SkillProvenance | null> {
    const loaded = await this.load();
    if (!loaded.ok) return null;
    const wanted = entryKey(scope, targetRoot, name);
    return loaded.entries.find((entry) => entryKey(entry.scope, entry.targetRoot, entry.name) === wanted) ?? null;
  }

  async forTarget(scope: SkillScope, targetRoot: string): Promise<SkillProvenance[]> {
    const loaded = await this.load();
    if (!loaded.ok) return [];
    const normalizedRoot = normalizeTargetRoot(targetRoot);
    return loaded.entries.filter(
      (entry) => entry.scope === scope && normalizeTargetRoot(entry.targetRoot) === normalizedRoot,
    );
  }

  /** Validates that the registry file can be read and parsed before mutating skill directories on disk. */
  async assertWritable(): Promise<void> {
    const loaded = await this.load();
    if (!loaded.ok) {
      throw ApiError.internal('Skills registry file is corrupt and cannot be updated.');
    }
  }

  /** Atomically upserts multiple provenance entries in a single write. */
  async upsertMany(entries: readonly SkillProvenance[]): Promise<void> {
    const loaded = await this.load();
    if (!loaded.ok) {
      throw ApiError.internal('Skills registry file is corrupt and cannot be updated.');
    }
    if (entries.length === 0) return;
    const deduped = new Map<string, SkillProvenance>();
    for (const entry of entries) {
      const normalized: SkillProvenance = {
        ...entry,
        targetRoot: normalizeTargetRoot(entry.targetRoot),
      };
      deduped.set(entryKey(normalized.scope, normalized.targetRoot, normalized.name), normalized);
    }
    const next = loaded.entries.filter((item) => !deduped.has(entryKey(item.scope, item.targetRoot, item.name)));
    next.push(...deduped.values());
    await this.save(next);
  }

  async upsert(entry: SkillProvenance): Promise<void> {
    await this.upsertMany([entry]);
  }

  async remove(scope: SkillScope, targetRoot: string, name: string): Promise<boolean> {
    const loaded = await this.load();
    if (!loaded.ok) {
      throw ApiError.internal('Skills registry file is corrupt and cannot be updated.');
    }
    const wanted = entryKey(scope, targetRoot, name);
    const next = loaded.entries.filter((item) => entryKey(item.scope, item.targetRoot, item.name) !== wanted);
    if (next.length === loaded.entries.length) return false;
    await this.save(next);
    return true;
  }
}
