/**
 * Atomic `0600` multi-target transaction journal (`~/.mlx-node/chat/skills-journal.json`) for user-skills
 * crash recovery.
 *
 * Stores at most one pending transaction per `(scope, targetRoot)` target and records the exact temporary and
 * backup, and rollback quarantine paths allocated by Portato BEFORE creating or renaming skill directories on disk,
 * so crash recovery cleans up or restores ONLY journaled paths and never touches unrelated user `.tmp-*`, `.old-*`,
 * `.rollback-*`, or `.deleting-*` folders or pending entries belonging to other targets (e.g. an unmounted external
 * project drive).
 */

import { type Stats } from 'node:fs';
import { chmod, lstat, mkdir, readFile, unlink } from 'node:fs/promises';
import { dirname } from 'node:path';

import { ApiError } from '../../api/errors.js';
import { writeFileAtomic } from '../paths.js';
import { normalizeTargetRoot } from './registry.js';
import { isValidSkillName, normalizeRelSubdir } from './scanner.js';
import { SKILL_REFUSAL_REASONS, type SkillScope } from './types.js';

export interface SkillJournalOp {
  name: string;
  dest: string;
  tmpPath?: string;
  backupPath?: string;
  quarantinePath?: string;
  existedBefore: boolean;
  /** Expected file hashes of the newly installed/updated skill (for recovery checks). */
  expectedPostHashes?: Record<string, string>;
  /** Expected sorted POSIX executable paths of the newly installed/updated skill (for recovery checks). */
  expectedPostExecutables?: string[];
  /** For `remove` ops: whether a managed provenance entry existed before removal began. */
  wasManaged?: boolean;
}

export interface SkillTransactionJournal {
  version: 1;
  txId: string;
  kind: 'install' | 'update' | 'remove';
  /** For `remove` transactions: persisted commit marker written before recursive deletion begins. */
  committed?: boolean;
  scope: SkillScope;
  targetRoot: string;
  targetDir: string;
  projectRoot?: string;
  /** Non-symlink directory identity (`dev:ino`) of `projectRoot` captured when the transaction was journaled. */
  projectIdentity?: string;
  /** Non-symlink directory identity (`dev:ino`) of `targetRoot` captured when the transaction was journaled. */
  targetRootIdentity?: string;
  ops: SkillJournalOp[];
}

export interface SkillTransactionJournalFile {
  version: 1;
  transactions: SkillTransactionJournal[];
}

export type JournalReadAllResult = { ok: true; transactions: SkillTransactionJournal[] } | { ok: false };

/** Canonical per-target key so macOS symlinks/firmlinks (`/var` vs `/private/var`) match consistently. */
export function targetKey(scope: SkillScope, targetRoot: string): string {
  return `${scope}\0${normalizeTargetRoot(targetRoot)}`;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isValidTxId(value: unknown): value is string {
  return typeof value === 'string' && value !== '' && !value.includes('\0');
}

function parseHashesMap(raw: unknown): Record<string, string> | null {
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

function parseJournalOp(raw: unknown): SkillJournalOp | null {
  if (!isPlainObject(raw)) return null;
  if (typeof raw.name !== 'string' || !isValidSkillName(raw.name)) return null;
  if (typeof raw.dest !== 'string' || raw.dest === '' || raw.dest.includes('\0')) return null;
  if (
    raw.tmpPath !== undefined &&
    (typeof raw.tmpPath !== 'string' || raw.tmpPath === '' || raw.tmpPath.includes('\0'))
  ) {
    return null;
  }
  if (
    raw.backupPath !== undefined &&
    (typeof raw.backupPath !== 'string' || raw.backupPath === '' || raw.backupPath.includes('\0'))
  ) {
    return null;
  }
  if (
    raw.quarantinePath !== undefined &&
    (typeof raw.quarantinePath !== 'string' || raw.quarantinePath === '' || raw.quarantinePath.includes('\0'))
  ) {
    return null;
  }
  if (typeof raw.existedBefore !== 'boolean') return null;
  let expectedPostHashes: Record<string, string> | undefined;
  if (raw.expectedPostHashes !== undefined) {
    const parsed = parseHashesMap(raw.expectedPostHashes);
    if (parsed === null) return null;
    expectedPostHashes = parsed;
  }
  let expectedPostExecutables: string[] | undefined;
  if (raw.expectedPostExecutables !== undefined) {
    const parsed = parseExecutablesList(raw.expectedPostExecutables);
    if (parsed === null) return null;
    expectedPostExecutables = parsed;
  }
  if (raw.wasManaged !== undefined && typeof raw.wasManaged !== 'boolean') return null;
  return {
    name: raw.name,
    dest: raw.dest,
    ...(raw.tmpPath === undefined ? {} : { tmpPath: raw.tmpPath }),
    ...(raw.backupPath === undefined ? {} : { backupPath: raw.backupPath }),
    ...(raw.quarantinePath === undefined ? {} : { quarantinePath: raw.quarantinePath }),
    existedBefore: raw.existedBefore,
    ...(expectedPostHashes === undefined ? {} : { expectedPostHashes }),
    ...(expectedPostExecutables === undefined ? {} : { expectedPostExecutables }),
    ...(raw.wasManaged === undefined ? {} : { wasManaged: raw.wasManaged }),
  };
}

function parseTransaction(raw: unknown, opts: { allowMissingTxId: boolean }): SkillTransactionJournal | null {
  if (!isPlainObject(raw) || raw.version !== 1) return null;
  let txId: string;
  if (isValidTxId(raw.txId)) {
    txId = raw.txId;
  } else if (opts.allowMissingTxId && raw.txId === undefined) {
    txId = 'legacy';
  } else {
    return null;
  }
  const kind = raw.kind;
  if (kind !== 'install' && kind !== 'update' && kind !== 'remove') return null;
  if (raw.committed !== undefined && typeof raw.committed !== 'boolean') return null;
  const scope = raw.scope;
  if (scope !== 'user' && scope !== 'project') return null;
  if (typeof raw.targetRoot !== 'string' || raw.targetRoot === '' || raw.targetRoot.includes('\0')) return null;
  if (typeof raw.targetDir !== 'string' || raw.targetDir === '' || raw.targetDir.includes('\0')) return null;
  if (
    raw.projectRoot !== undefined &&
    (typeof raw.projectRoot !== 'string' || raw.projectRoot === '' || raw.projectRoot.includes('\0'))
  ) {
    return null;
  }
  if (
    raw.projectIdentity !== undefined &&
    (typeof raw.projectIdentity !== 'string' || raw.projectIdentity === '' || raw.projectIdentity.includes('\0'))
  ) {
    return null;
  }
  if (
    raw.targetRootIdentity !== undefined &&
    (typeof raw.targetRootIdentity !== 'string' ||
      raw.targetRootIdentity === '' ||
      raw.targetRootIdentity.includes('\0'))
  ) {
    return null;
  }
  if (!Array.isArray(raw.ops)) return null;
  const ops: SkillJournalOp[] = [];
  for (const item of raw.ops) {
    const parsed = parseJournalOp(item);
    if (parsed === null) return null;
    ops.push(parsed);
  }
  return {
    version: 1,
    txId,
    kind,
    ...(raw.committed === undefined ? {} : { committed: raw.committed }),
    scope,
    targetRoot: raw.targetRoot,
    targetDir: raw.targetDir,
    ...(raw.projectRoot === undefined ? {} : { projectRoot: raw.projectRoot }),
    ...(raw.projectIdentity === undefined ? {} : { projectIdentity: raw.projectIdentity }),
    ...(raw.targetRootIdentity === undefined ? {} : { targetRootIdentity: raw.targetRootIdentity }),
    ops,
  };
}

function parseJournalFile(raw: unknown): SkillTransactionJournal[] | null {
  if (!isPlainObject(raw) || raw.version !== 1) return null;

  if (Array.isArray(raw.transactions)) {
    const transactions: SkillTransactionJournal[] = [];
    const seenTxIds = new Set<string>();
    const seenTargets = new Set<string>();
    for (const item of raw.transactions) {
      const tx = parseTransaction(item, { allowMissingTxId: false });
      if (tx === null) return null;
      const key = targetKey(tx.scope, tx.targetRoot);
      if (seenTxIds.has(tx.txId) || seenTargets.has(key)) return null;
      seenTxIds.add(tx.txId);
      seenTargets.add(key);
      transactions.push(tx);
    }
    return transactions;
  }

  // Accept legacy single-object journal format cleanly so interrupted pre-upgrade transactions still recover.
  if (raw.kind !== undefined) {
    const legacy = parseTransaction(raw, { allowMissingTxId: true });
    return legacy === null ? null : [legacy];
  }

  return null;
}

export class SkillsJournal {
  private readonly filePath: string;

  constructor(filePath: string) {
    this.filePath = filePath;
  }

  async exists(): Promise<boolean> {
    try {
      await lstat(this.filePath);
      return true;
    } catch (error) {
      return (error as NodeJS.ErrnoException).code !== 'ENOENT';
    }
  }

  async readAll(): Promise<JournalReadAllResult> {
    let st: Stats;
    try {
      st = await lstat(this.filePath);
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { ok: true, transactions: [] };
      return { ok: false };
    }
    if (st.isSymbolicLink() || !st.isFile()) return { ok: false };
    let text: string;
    try {
      text = await readFile(this.filePath, 'utf8');
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return { ok: true, transactions: [] };
      return { ok: false };
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      return { ok: false };
    }
    const transactions = parseJournalFile(parsed);
    return transactions === null ? { ok: false } : { ok: true, transactions };
  }

  private async saveAll(transactions: readonly SkillTransactionJournal[]): Promise<void> {
    if (transactions.length === 0) {
      try {
        await unlink(this.filePath);
      } catch (error) {
        if ((error as NodeJS.ErrnoException).code !== 'ENOENT') throw error;
      }
      return;
    }
    const dir = dirname(this.filePath);
    await mkdir(dir, { recursive: true, mode: 0o700 });
    await chmod(dir, 0o700);
    const payload: SkillTransactionJournalFile = { version: 1, transactions: [...transactions] };
    await writeFileAtomic(this.filePath, `${JSON.stringify(payload, null, 2)}\n`, 0o600);
  }

  async put(tx: SkillTransactionJournal): Promise<void> {
    if (!isValidTxId(tx.txId)) {
      throw ApiError.internal('Invalid skills transaction ID.');
    }
    const read = await this.readAll();
    if (!read.ok) {
      throw ApiError.internal('Skills transaction journal is corrupt and cannot be updated.');
    }
    const key = targetKey(tx.scope, tx.targetRoot);
    for (const existing of read.transactions) {
      if (targetKey(existing.scope, existing.targetRoot) === key || existing.txId === tx.txId) {
        throw ApiError.conflict(
          'An unresolved skills transaction already exists for this target and must be recovered first.',
          SKILL_REFUSAL_REASONS.conflict,
        );
      }
    }
    await this.saveAll([...read.transactions, tx]);
  }

  async markCommitted(txId: string): Promise<void> {
    const read = await this.readAll();
    if (!read.ok) {
      throw ApiError.internal('Skills transaction journal is corrupt and cannot be updated.');
    }
    let found = false;
    const next = read.transactions.map((tx) => {
      if (tx.txId !== txId) return tx;
      found = true;
      return { ...tx, committed: true };
    });
    if (!found) {
      throw ApiError.internal('Skills transaction journal entry was not found.');
    }
    await this.saveAll(next);
  }

  async remove(txId: string): Promise<void> {
    const read = await this.readAll();
    if (!read.ok) {
      throw ApiError.internal('Skills transaction journal is corrupt and cannot be updated.');
    }
    const next = read.transactions.filter((tx) => tx.txId !== txId);
    if (next.length === read.transactions.length) return;
    await this.saveAll(next);
  }
}
