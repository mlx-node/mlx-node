/**
 * Read-only view of grok-build (`mlx agent`) sessions under `<agentHome>/sessions`.
 *
 * Every call re-walks the folders (cheap: readdir + lstat) and reuses parsed
 * files whose (mtimeMs, size) did not change. Synchronous by design: it runs on
 * the dashboard's database worker, where blocking is expected.
 */

import { closeSync, type Dirent, lstatSync, openSync, readdirSync, readFileSync, readSync, type Stats } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join, resolve, sep } from 'node:path';

import { base64Bytes } from '../chat/attachment-rule.js';
import { readBrowserShotChecked, statBrowserShot } from '../chat/browser-shots.js';
import { browserShotPixels, parseBrowserResultText } from '../chat/browser/result-text.js';
import { resolveTitle } from '../chat/titles.js';
import { type ParsedEvents, parseEvents } from './events.js';
import {
  type ActiveRegistry,
  isPidAlive,
  type LiveVerdict,
  NOT_LIVE,
  ownLiveness,
  readActiveRegistry,
} from './liveness.js';
import { MAX_RUN_STATE_BYTES, mergeRunState, parseRunState, type RunState, runStatePath } from './run-state.js';
import {
  DELEGATE_AGENT_NAME,
  DELEGATE_PROMPT_PREFIX,
  displayTitle,
  type GrokSummary,
  instantKey,
  isHeadless,
  isHidden,
  isUnusedHusk,
  lastActive,
  parseSubagentMeta,
  parseSummary,
  type SubagentMeta,
} from './summary.js';
import {
  buildTimeline,
  type ChildEvents,
  digestUpdates,
  type LaneSource,
  type TimelineChildInfo,
  timelineChildReads,
  type TimelineInput,
} from './timeline.js';
import {
  hasBrowserShotCall,
  type ParsedUpdates,
  parseUpdates,
  promptPictureBlocks,
  toolPictureBlocks,
} from './transcript.js';
import type {
  SessionDetail,
  SessionDetailResponse,
  SessionListQuery,
  SessionListResponse,
  SessionOrigin,
  SessionRow,
  SessionTimelineResponse,
  SessionTokens,
  SubagentRef,
  TranscriptEntry,
} from './types.js';

/** Larger `updates.jsonl` files are not parsed (typical is ≤ 3 MB). */
export const MAX_UPDATES_BYTES = 64 * 1024 * 1024;
/** Larger pictures are not served; the agent sends at most about 768 KiB of base64 a picture. */
export const MAX_PICTURE_BYTES = 4 * 1024 * 1024;
/** The only picture types served: an SVG could carry script. */
const PICTURE_TYPES: ReadonlySet<string> = new Set(['image/png', 'image/jpeg', 'image/webp', 'image/gif']);

/** One picture of a tool call, read from disk: its bytes as the agent stored them (base64), or why there are none. */
export type PictureRead = PromptPictureRead | { ok: false; error: 'no-session' };
/** One picture of a session that was found: its bytes, or why they are not served. */
export type PromptPictureRead =
  | { ok: true; mediaType: string; data: string }
  | { ok: false; error: 'not-found' | 'unsupported' | 'too-large' };
export const DEFAULT_LIST_LIMIT = 100;
export const MAX_LIST_LIMIT = 500;
const TRANSCRIPT_CACHE_ENTRIES = 4;
/** Larger subagent event files are not read for a timeline; the lane says so. */
export const MAX_TIMELINE_CHILD_BYTES = 8 * 1024 * 1024;
const DIGEST_CACHE_ENTRIES = 32;
const EVENT_CACHE_ENTRIES = 32;
/** Bytes inspected from a legacy headless session's `system_prompt.txt` to recognize `mlx delegate`. */
const DELEGATE_PROMPT_READ_BYTES = 256;

export interface SessionRef {
  id: string;
  /** `<sessionsRoot>/<encodedCwd>/<id>`, a real directory (not a symlink). */
  dir: string;
  summary: GrokSummary;
  /** True when this is an `mlx delegate` run under the user's `agent` home. */
  isDelegate: boolean;
}

export interface ChildLink {
  parentId: string;
  childId: string;
  meta: SubagentMeta;
}

export interface SessionIndex {
  sessions: Map<string, SessionRef>;
  /** Ids present under more than one cwd folder; grok skips these and so do we. */
  ambiguous: Set<string>;
  /** child id → link, from `<parent>/subagents/<child>/meta.json`. */
  parentOf: Map<string, ChildLink>;
  childrenOf: Map<string, ChildLink[]>;
  /**
   * child id → every session folder name with a `subagents/<child>/` dir, whether
   * or not its summary or meta parses. Write guards walk this, not `parentOf`.
   */
  spawnedBy: Map<string, Set<string>>;
  /** Folders under the sessions root that exist but cannot be listed: ancestry is unknown. */
  unreadable: string[];
}

interface Stamp {
  mtimeMs: number;
  size: number;
}

interface Cached<T> extends Stamp {
  value: T;
}

interface UpdateStats {
  tokens: SessionTokens | null;
  /** `null` when `updates.jsonl` could not be parsed (too large, unreadable). */
  openTurn: boolean | null;
  /** The first typed prompt (not an interjection), at most {@link FIRST_PROMPT_CHARS} characters. */
  firstPrompt: string | null;
}

const FIRST_PROMPT_CHARS = 400;

type UpdatesResult = { ok: true; parsed: ParsedUpdates } | { ok: false; error: string };

const EMPTY_PARSED: ParsedUpdates = {
  transcript: [],
  turns: [],
  turnsWithUsage: 0,
  openTurn: false,
  retries: [],
  lastTs: 0,
  toolNames: new Map(),
  contextUsed: null,
  endUsed: null,
};

function fresh(entry: Stamp | undefined, st: Stats): boolean {
  return entry !== undefined && entry.mtimeMs === st.mtimeMs && entry.size === st.size;
}

function readDirents(dir: string): Dirent[] {
  try {
    return readdirSync(dir, { withFileTypes: true });
  } catch {
    return [];
  }
}

/** Like `readDirents`, but a folder that exists and cannot be listed goes to `unreadable`. */
function readDirentsNoted(dir: string, unreadable: string[]): Dirent[] {
  try {
    return readdirSync(dir, { withFileTypes: true });
  } catch (err) {
    const code = (err as NodeJS.ErrnoException).code;
    if (code !== 'ENOENT' && code !== 'ENOTDIR') unreadable.push(dir);
    return [];
  }
}

function regularFile(path: string): Stats | null {
  try {
    const st = lstatSync(path);
    return st.isFile() ? st : null;
  } catch {
    return null;
  }
}

function readHeadUtf8(path: string, maxBytes: number): string | null {
  let fd: number | undefined;
  try {
    fd = openSync(path, 'r');
    const buf = Buffer.allocUnsafe(maxBytes);
    const bytesRead = readSync(fd, buf, 0, maxBytes, 0);
    return buf.subarray(0, bytesRead).toString('utf8');
  } catch {
    return null;
  } finally {
    if (fd !== undefined) {
      try {
        closeSync(fd);
      } catch {
        // Ignore close failure on read-only probe.
      }
    }
  }
}

/** POSIX single-quote: no expansion of any kind; `'` becomes `'\''`. */
export function shQuote(s: string): string {
  return `'${s.replace(/'/g, "'\\''")}'`;
}

/**
 * The command that reopens a session: `cd '<cwd>' && mlx agent --resume <id>`,
 * with `MLX_AGENT_HOME='<home>'` when the home is not the default `~/.mlx-agent`.
 */
export function resumeCommand(
  cwd: string,
  id: string,
  agentHome: string,
  defaultAgentHome: string = join(homedir(), '.mlx-agent'),
): string {
  const env = resolve(agentHome) === resolve(defaultAgentHome) ? '' : `MLX_AGENT_HOME=${shQuote(agentHome)} `;
  const arg = /^[A-Za-z0-9._-]+$/.test(id) ? id : shQuote(id);
  return `cd ${shQuote(cwd)} && ${env}mlx agent --resume ${arg}`;
}

export interface AgentSessionsReaderOptions {
  agentHome: string;
  /** Test seam; defaults to `~/.mlx-agent`. */
  defaultAgentHome?: string;
  /** Test seam for the liveness clock. */
  now?: () => number;
  /** Test seam for the registry pid probe. */
  isPidAlive?: (pid: number) => boolean;
  /** Test seam; defaults to {@link MAX_TIMELINE_CHILD_BYTES}. */
  maxTimelineChildBytes?: number;
  /**
   * The origin of every row: `chat` or `personal` for the home of that agent. Work rows are tagged by the caller from
   * the Work index, and delegate runs are tagged automatically under the default `agent` reader.
   */
  origin?: Exclude<SessionOrigin, 'work' | 'delegate'>;
  /** Sidecar JPEG directory for `use_tool` browser screenshot calls (`ChatPaths.browserShots`). */
  browserShotsDir?: string;
}

export class AgentSessionsReader {
  readonly agentHome: string;
  readonly sessionsRoot: string;
  readonly browserShotsDir: string | undefined;
  private readonly defaultAgentHome: string | undefined;
  private readonly now: () => number;
  private readonly alive: (pid: number) => boolean;
  private readonly summaries = new Map<string, Cached<GrokSummary | null>>();
  private readonly metas = new Map<string, Cached<SubagentMeta | null>>();
  private readonly stats = new Map<string, Cached<UpdateStats>>();
  private readonly transcripts = new Map<string, Cached<ParsedUpdates> & { helper: boolean }>();
  /** Child event digests for timelines; text-free, so child files never enter `transcripts`. */
  private readonly digests = new Map<string, Cached<LaneSource>>();
  /** Parsed `events.jsonl` timing digests for main and child timeline lanes. */
  private readonly eventDigests = new Map<string, Cached<ParsedEvents>>();
  /** Each run's `state.json` by path: a detail merges it into the parse of `updates.jsonl`, which never holds it. */
  private readonly runStates = new Map<string, Cached<RunState | null>>();
  /** Legacy delegate probe of `<dir>/system_prompt.txt`, cached by `(mtimeMs, size)`. */
  private readonly delegatePrompts = new Map<string, Cached<boolean>>();
  private readonly ownWrites = new Map<string, number>();
  private readonly maxTimelineChildBytes: number;
  private readonly origin: Exclude<SessionOrigin, 'work' | 'delegate'>;

  constructor(options: AgentSessionsReaderOptions) {
    this.agentHome = options.agentHome;
    this.sessionsRoot = join(options.agentHome, 'sessions');
    this.defaultAgentHome = options.defaultAgentHome;
    this.now = options.now ?? Date.now;
    this.alive = options.isPidAlive ?? isPidAlive;
    this.maxTimelineChildBytes = options.maxTimelineChildBytes ?? MAX_TIMELINE_CHILD_BYTES;
    this.origin = options.origin ?? 'agent';
    this.browserShotsDir = options.browserShotsDir;
  }

  /** Walk `<sessionsRoot>/<encodedCwd>/<id>/summary.json` like grok's `RelocationView`. */
  scan(): SessionIndex {
    const candidates = new Map<string, { dir: string; summaryPath: string; st: Stats }[]>();
    const spawnedBy = new Map<string, Set<string>>();
    const unreadable: string[] = [];
    let cwdEntries: Dirent[];
    try {
      cwdEntries = readdirSync(this.sessionsRoot, { withFileTypes: true });
    } catch (err) {
      if ((err as NodeJS.ErrnoException).code !== 'ENOENT') throw err;
      cwdEntries = [];
    }
    for (const cwdEntry of cwdEntries) {
      if (!cwdEntry.isDirectory()) continue;
      const cwdDir = join(this.sessionsRoot, cwdEntry.name);
      for (const entry of readDirentsNoted(cwdDir, unreadable)) {
        if (entry.name.startsWith('.') || !entry.isDirectory()) continue;
        const dir = join(cwdDir, entry.name);
        for (const sub of readDirentsNoted(join(dir, 'subagents'), unreadable)) {
          if (!sub.isDirectory() || sub.name === entry.name) continue;
          const parents = spawnedBy.get(sub.name);
          if (parents === undefined) spawnedBy.set(sub.name, new Set([entry.name]));
          else parents.add(entry.name);
        }
        const summaryPath = join(dir, 'summary.json');
        const st = regularFile(summaryPath);
        if (st === null) continue;
        const list = candidates.get(entry.name);
        if (list === undefined) candidates.set(entry.name, [{ dir, summaryPath, st }]);
        else list.push({ dir, summaryPath, st });
      }
    }

    const sessions = new Map<string, SessionRef>();
    const ambiguous = new Set<string>();
    const seenSummaries = new Set<string>();
    const seenDelegatePrompts = new Set<string>();
    for (const [id, list] of [...candidates].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) {
      if (list.length !== 1) {
        ambiguous.add(id);
        continue;
      }
      const { dir, summaryPath, st } = list[0]!;
      seenSummaries.add(summaryPath);
      const summary = this.cachedRead(this.summaries, summaryPath, st, parseSummary);
      if (summary === null || summary.id !== id) continue;
      let isDelegate = false;
      if (this.origin === 'agent') {
        if (summary.agentName === DELEGATE_AGENT_NAME) {
          isDelegate = true;
        } else if (isHeadless(summary)) {
          const promptPath = join(dir, 'system_prompt.txt');
          const promptSt = regularFile(promptPath);
          if (promptSt !== null) {
            seenDelegatePrompts.add(promptPath);
            const hit = this.delegatePrompts.get(promptPath);
            if (fresh(hit, promptSt)) {
              isDelegate = hit!.value;
            } else {
              const head = readHeadUtf8(promptPath, DELEGATE_PROMPT_READ_BYTES);
              isDelegate = head !== null && head.trimStart().startsWith(DELEGATE_PROMPT_PREFIX);
              this.delegatePrompts.set(promptPath, {
                mtimeMs: promptSt.mtimeMs,
                size: promptSt.size,
                value: isDelegate,
              });
            }
          }
        }
      }
      sessions.set(id, { id, dir, summary, isDelegate });
    }

    const parentOf = new Map<string, ChildLink>();
    const childrenOf = new Map<string, ChildLink[]>();
    const seenMetas = new Set<string>();
    for (const ref of sessions.values()) {
      const subagentsDir = join(ref.dir, 'subagents');
      for (const entry of readDirents(subagentsDir)) {
        if (entry.name.startsWith('.') || !entry.isDirectory()) continue;
        const metaPath = join(subagentsDir, entry.name, 'meta.json');
        const st = regularFile(metaPath);
        if (st === null) continue;
        seenMetas.add(metaPath);
        const meta = this.cachedRead(this.metas, metaPath, st, parseSubagentMeta);
        // grok checks the meta's parent before following it; the dir name is the child id.
        if (meta === null || meta.parentSessionId !== ref.id || meta.childSessionId !== entry.name) continue;
        if (meta.childSessionId === ref.id || parentOf.has(meta.childSessionId)) continue;
        const link: ChildLink = { parentId: ref.id, childId: meta.childSessionId, meta };
        parentOf.set(link.childId, link);
        const siblings = childrenOf.get(ref.id);
        if (siblings === undefined) childrenOf.set(ref.id, [link]);
        else siblings.push(link);
      }
    }

    for (const key of this.summaries.keys()) if (!seenSummaries.has(key)) this.summaries.delete(key);
    for (const key of this.delegatePrompts.keys()) if (!seenDelegatePrompts.has(key)) this.delegatePrompts.delete(key);
    for (const key of this.metas.keys()) if (!seenMetas.has(key)) this.metas.delete(key);
    const liveUpdates = new Set([...sessions.values()].map((r) => join(r.dir, 'updates.jsonl')));
    const liveEvents = new Set([...sessions.values()].map((r) => join(r.dir, 'events.jsonl')));
    for (const key of this.stats.keys()) if (!liveUpdates.has(key)) this.stats.delete(key);
    for (const key of this.transcripts.keys()) if (!liveUpdates.has(key)) this.transcripts.delete(key);
    for (const key of this.digests.keys()) if (!liveUpdates.has(key)) this.digests.delete(key);
    for (const key of this.eventDigests.keys()) if (!liveEvents.has(key)) this.eventDigests.delete(key);
    const liveDirs = new Set([...sessions.values()].map((r) => r.dir));
    for (const key of this.runStates.keys()) {
      if (!liveDirs.has(dirname(dirname(dirname(key))))) this.runStates.delete(key);
    }

    return { sessions, ambiguous, parentOf, childrenOf, spawnedBy, unreadable };
  }

  list(query: SessionListQuery = {}): SessionListResponse {
    const index = this.scan();
    const top = [...index.sessions.values()].filter(
      (r) =>
        !isHidden(r.summary) &&
        (!isHeadless(r.summary) || r.isDelegate) &&
        !isUnusedHusk(r.summary) &&
        !index.parentOf.has(r.id),
    );
    const cwds = [...new Set(top.map((r) => r.summary.cwd))].sort();
    const needle = query.q?.trim().toLowerCase() ?? '';
    const filtered = top.filter((r) => {
      if (query.cwd !== undefined && query.cwd !== '' && r.summary.cwd !== query.cwd) return false;
      if (needle === '') return true;
      const named = displayTitle(r.summary);
      const shown = named.trim() !== '' ? named : this.title(r);
      return shown.toLowerCase().includes(needle) || r.summary.cwd.toLowerCase().includes(needle);
    });
    filtered.sort((a, b) => {
      const d = instantKey(lastActive(b.summary)) - instantKey(lastActive(a.summary));
      if (d !== 0) return d;
      return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
    });
    const limit = Math.min(
      MAX_LIST_LIMIT,
      Math.max(1, Math.trunc(Number.isFinite(query.limit) ? query.limit! : DEFAULT_LIST_LIMIT)),
    );
    const offset = Math.max(0, Math.trunc(Number.isFinite(query.offset) ? query.offset! : 0));
    const registry = readActiveRegistry(this.agentHome, this.alive);
    const now = this.now();
    return {
      sessions: filtered.slice(offset, offset + limit).map((r) => this.row(r, index, registry, now)),
      total: filtered.length,
      cwds,
    };
  }

  /** Any indexed session, hidden subagent children included. `null` = unknown or ambiguous id. */
  detail(id: string): SessionDetailResponse | null {
    const index = this.scan();
    const ref = index.sessions.get(id);
    if (ref === undefined) return null;
    const registry = readActiveRegistry(this.agentHome, this.alive);
    const row = this.row(ref, index, registry, this.now());
    const s = ref.summary;
    const parentRef = row.parentId === null ? undefined : index.sessions.get(row.parentId);
    const subagents: SubagentRef[] = [...(index.childrenOf.get(id) ?? [])]
      .sort((a, b) => {
        const d = instantKey(a.meta.startedAt ?? '') - instantKey(b.meta.startedAt ?? '');
        return d !== 0 ? d : a.childId < b.childId ? -1 : a.childId > b.childId ? 1 : 0;
      })
      .map((link) => {
        const child = index.sessions.get(link.childId);
        const childTitle = child === undefined ? '' : this.title(child);
        return {
          id: link.childId,
          title: childTitle !== '' ? childTitle : link.meta.description,
          type: link.meta.subagentType,
          description: link.meta.description,
          status: link.meta.status,
          model: link.meta.effectiveModelId,
          exists: child !== undefined,
        };
      });
    const session: SessionDetail = {
      ...row,
      gitRoot: s.gitRootDir,
      headCommit: s.headCommit,
      remotes: s.gitRemotes,
      agentName: s.agentName,
      reasoningEffort: s.reasoningEffort,
      lastTurnSummary: s.lastTurnSummary,
      parent:
        row.parentId === null
          ? null
          : { id: row.parentId, title: parentRef === undefined ? null : this.title(parentRef) },
      subagents,
    };
    const updates = this.updates(ref, true, index.parentOf.has(id));
    // Forks copy `updates.jsonl`, so a spawn line can name a child that was never ours or is gone.
    const transcript = updates.ok
      ? updates.parsed.transcript.map((e) =>
          e.kind === 'subagent'
            ? { ...e, exists: index.sessions.has(e.childId) }
            : e.kind === 'workflow'
              ? this.withRunState(ref.dir, e)
              : e.kind === 'tool'
                ? this.withBrowserShot(id, e)
                : e,
        )
      : [];
    return {
      session,
      transcript,
      turns: updates.ok ? updates.parsed.turns : [],
      ...(updates.ok ? {} : { transcriptError: updates.error }),
      ...(updates.ok && updates.parsed.contextUsed !== null ? { contextUsed: updates.parsed.contextUsed } : {}),
      ...(updates.ok && updates.parsed.endUsed !== null ? { endUsed: updates.parsed.endUsed } : {}),
      resumeCommand: this.origin === 'agent' ? resumeCommand(s.cwd, id, this.agentHome, this.defaultAgentHome) : null,
    };
  }

  /**
   * The `n`-th picture (from 0) of a tool call, read from `updates.jsonl` with rewinds applied: `no-session` = unknown
   * or ambiguous session; `not-found` = no such call, picture or readable file (also past {@link MAX_UPDATES_BYTES});
   * `unsupported` = not png, jpeg, webp or gif; `too-large` = over {@link MAX_PICTURE_BYTES}. Reads the whole file and
   * keeps nothing.
   */
  picture(id: string, callId: string, n: number): PictureRead {
    const ref = this.scan().sessions.get(id);
    if (ref === undefined) return { ok: false, error: 'no-session' };
    const text = readUpdatesText(ref);
    if (text === null) return { ok: false, error: 'not-found' };
    const block = toolPictureBlocks(text, callId)?.[n];
    if (block !== undefined) return served(block);
    if (this.browserShotsDir !== undefined && n === 0 && hasBrowserShotCall(text, callId)) {
      const shot = readBrowserShotChecked(this.browserShotsDir, id, callId);
      if (!shot.ok) return { ok: false, error: shot.error };
      return { ok: true, mediaType: 'image/jpeg', data: shot.bytes.toString('base64') };
    }
    return { ok: false, error: 'not-found' };
  }

  /**
   * Pictures of typed prompts, each by its prompt index and its `block`, from one read of `updates.jsonl` with rewinds
   * applied, by the rules of {@link picture}; one answer per picture asked, in order. `no-session` = unknown or
   * ambiguous session.
   */
  promptPictures(
    id: string,
    wanted: ReadonlyArray<{ prompt: number; block: number }>,
  ): { ok: true; pictures: PromptPictureRead[] } | { ok: false; error: 'no-session' } {
    const ref = this.scan().sessions.get(id);
    if (ref === undefined) return { ok: false, error: 'no-session' };
    const text = readUpdatesText(ref);
    const blocks = text === null ? null : promptPictureBlocks(text, new Set(wanted.map((w) => w.prompt)));
    return { ok: true, pictures: wanted.map((w) => served(blocks?.get(w.prompt)?.[w.block])) };
  }

  /**
   * One turn of a session as lanes: `null` = unknown or ambiguous session; `'no-turn'` = the
   * transcript was read and has no such turn. Reads at most `MAX_TIMELINE_LANES` child event files.
   */
  timeline(id: string, turn: number): SessionTimelineResponse | 'no-turn' | null {
    const index = this.scan();
    const ref = index.sessions.get(id);
    if (ref === undefined) return null;
    const now = this.now();
    const live = this.livenessIn(index, id, readActiveRegistry(this.agentHome, this.alive), now, false).live;
    const updates = this.updates(ref, true, index.parentOf.has(id));
    if (!updates.ok) {
      return {
        turn,
        turns: 0,
        open: false,
        live,
        stopReason: null,
        asOfMs: now,
        range: null,
        lanes: [],
        spans: [],
        handoffs: [],
        notes: { untimedEvents: 0, foldedSubagents: 0, droppedSpans: 0, unplacedRetries: 0 },
        transcriptError: updates.error,
      };
    }
    const parent = withEvents(digestUpdates(updates.parsed), this.readEvents(ref.dir, MAX_UPDATES_BYTES));
    const children = new Map<string, TimelineChildInfo>();
    for (const e of parent.entries) {
      if (e.kind !== 'subagent' || children.has(e.childId)) continue;
      const link = index.parentOf.get(e.childId);
      const meta = link !== undefined && link.parentId === id ? link.meta : null;
      const child = index.sessions.get(e.childId);
      children.set(e.childId, {
        status: meta?.status ?? null,
        type: meta?.subagentType ?? '',
        description: meta?.description ?? '',
        model: meta?.effectiveModelId ?? child?.summary.currentModelId ?? null,
        exists: child !== undefined,
        subagents: index.childrenOf.get(e.childId)?.length ?? 0,
      });
    }
    const ownLink = index.parentOf.get(id);
    const ownType = ownLink === undefined || ownLink.meta.subagentType === '' ? null : ownLink.meta.subagentType;
    const input: TimelineInput = {
      turn,
      parent,
      live,
      asOfMs: now,
      main: {
        name: ownLink === undefined ? 'Main agent' : (ownType ?? 'Subagent'),
        type: ownType,
        model: ref.summary.currentModelId,
        sessionId: id,
      },
      children,
    };
    const reads = timelineChildReads(input);
    if (reads === 'no-turn') return reads;
    const events = new Map<string, ChildEvents>();
    for (const childId of reads) {
      const child = index.sessions.get(childId);
      events.set(
        childId,
        child === undefined ? { ok: false, noSteps: 'missing', fileBytes: null } : this.childEvents(child),
      );
    }
    return buildTimeline(input, events);
  }

  /** A `use_tool` browser screenshot enriched with its sidecar JPEG size; the cached entry is never mutated. */
  private withBrowserShot(sessionId: string, entry: Extract<TranscriptEntry, { kind: 'tool' }>): TranscriptEntry {
    if (
      this.browserShotsDir === undefined ||
      entry.pictures !== undefined ||
      entry.output === undefined ||
      !entry.output.startsWith('BROWSER_SHOT\n')
    ) {
      return entry;
    }
    const pixels = browserShotPixels(parseBrowserResultText(entry.output));
    if (pixels === null) return entry;
    const bytes = statBrowserShot(this.browserShotsDir, sessionId, entry.id);
    return bytes === null ? entry : { ...entry, pictures: [{ n: 0, mediaType: 'image/jpeg', bytes, ...pixels }] };
  }

  /** A run's entry merged with its `state.json`, read again whenever the file's stamp moved; the entry is not changed. */
  private withRunState(dir: string, entry: Extract<TranscriptEntry, { kind: 'workflow' }>): TranscriptEntry {
    const path = runStatePath(dir, entry.runId);
    const st = path === null ? null : regularFile(path);
    if (path === null || st === null || st.size > MAX_RUN_STATE_BYTES) return entry;
    const state = this.cachedRead(this.runStates, path, st, parseRunState);
    return state === null || state.runId !== entry.runId ? entry : mergeRunState(entry, state, Math.floor(st.mtimeMs));
  }

  /** A child's event digest for a timeline lane, cached by stamp; a file over the size cap is not read. */
  private childEvents(ref: SessionRef): ChildEvents {
    const path = join(ref.dir, 'updates.jsonl');
    let st: Stats;
    try {
      st = lstatSync(path);
    } catch (err) {
      const missing = (err as NodeJS.ErrnoException).code === 'ENOENT';
      return { ok: false, noSteps: missing ? 'empty' : 'unreadable', fileBytes: null };
    }
    if (!st.isFile()) return { ok: false, noSteps: 'unreadable', fileBytes: null };
    if (st.size > this.maxTimelineChildBytes) return { ok: false, noSteps: 'too-large', fileBytes: st.size };
    if (st.size === 0) return { ok: false, noSteps: 'empty', fileBytes: null };
    const hit = this.digests.get(path);
    if (fresh(hit, st)) {
      this.digests.delete(path);
      this.digests.set(path, hit!);
      return { ok: true, source: withEvents(hit!.value, this.readEvents(ref.dir, this.maxTimelineChildBytes)) };
    }
    let text: string;
    try {
      text = readFileSync(path, 'utf8');
    } catch {
      return { ok: false, noSteps: 'unreadable', fileBytes: null };
    }
    const source = digestUpdates(parseUpdates(text, { helper: true }));
    this.digests.set(path, { mtimeMs: st.mtimeMs, size: st.size, value: source });
    while (this.digests.size > DIGEST_CACHE_ENTRIES) this.digests.delete(this.digests.keys().next().value!);
    return { ok: true, source: withEvents(source, this.readEvents(ref.dir, this.maxTimelineChildBytes)) };
  }

  /** Sibling `events.jsonl` timing digest for a lane, cached by `(mtimeMs, size)`; fails open to `null`. */
  private readEvents(dir: string, maxBytes: number): ParsedEvents | null {
    const path = join(dir, 'events.jsonl');
    const st = regularFile(path);
    if (st === null || st.size === 0 || st.size > maxBytes) return null;
    const hit = this.eventDigests.get(path);
    if (fresh(hit, st)) {
      this.eventDigests.delete(path);
      this.eventDigests.set(path, hit!);
      return hit!.value;
    }
    let text: string;
    try {
      text = readFileSync(path, 'utf8');
    } catch {
      return null;
    }
    const parsed = parseEvents(text);
    this.eventDigests.set(path, { mtimeMs: st.mtimeMs, size: st.size, value: parsed });
    while (this.eventDigests.size > EVENT_CACHE_ENTRIES) {
      this.eventDigests.delete(this.eventDigests.keys().next().value!);
    }
    return parsed;
  }

  /**
   * Live verdict for `id` and its subagent ancestors (older mlx-agent binaries
   * never register subagent children). `failClosed` turns an unreadable
   * registry or session dir, an ancestor whose summary does not index, or an
   * unlistable folder into "live", for write guards.
   */
  liveness(id: string, failClosed: boolean, index: SessionIndex = this.scan()): LiveVerdict {
    return this.livenessIn(index, id, readActiveRegistry(this.agentHome, this.alive), this.now(), failClosed);
  }

  private livenessIn(
    index: SessionIndex,
    id: string,
    registry: ActiveRegistry,
    now: number,
    failClosed: boolean,
  ): LiveVerdict {
    if (failClosed && index.unreadable.length > 0) return { live: true, reason: 'ancestry-unknown', sessionId: id };
    const visited = new Set([id]);
    const queue = [id];
    for (let i = 0; i < queue.length; i++) {
      const cur = queue[i]!;
      const ref = index.sessions.get(cur);
      if (ref !== undefined) {
        // An unparsed transcript may hide an open turn: write guards assume one.
        const openTurn = this.updateStats(ref).openTurn ?? failClosed;
        const verdict = ownLiveness(
          { id: cur, dir: ref.dir, openTurn, ownWrites: this.ownWrites },
          registry,
          now,
          failClosed,
        );
        if (verdict.live) return verdict;
      } else if (registry.ok && registry.ids.has(cur)) {
        return { live: true, reason: 'registered', sessionId: cur };
      } else if (failClosed && cur !== id) {
        // A real folder spawned this chain but its summary does not index (corrupt, ambiguous, absent).
        return { live: true, reason: 'ancestry-unknown', sessionId: cur };
      }
      for (const parent of index.spawnedBy.get(cur) ?? []) {
        if (visited.has(parent)) continue;
        visited.add(parent);
        queue.push(parent);
      }
    }
    return NOT_LIVE;
  }

  /** Record a file the dashboard itself just wrote, so the recent-write rule skips it. */
  noteOwnWrite(path: string): void {
    try {
      this.ownWrites.set(path, lstatSync(path).mtimeMs);
    } catch {
      this.ownWrites.delete(path);
    }
  }

  /** Drop every cached parse and own-write mark under a session dir after we changed it. */
  invalidate(dir: string): void {
    const prefix = dir.endsWith(sep) ? dir : dir + sep;
    for (const cache of [
      this.summaries,
      this.delegatePrompts,
      this.metas,
      this.stats,
      this.transcripts,
      this.digests,
      this.eventDigests,
      this.runStates,
      this.ownWrites,
    ] as Map<string, unknown>[]) {
      for (const key of cache.keys()) if (key.startsWith(prefix)) cache.delete(key);
    }
  }

  /** The agent's title, else the first prompt's title (`resolveTitle`), else ''. */
  private title(ref: SessionRef): string {
    return resolveTitle(displayTitle(ref.summary), this.updateStats(ref).firstPrompt);
  }

  private row(ref: SessionRef, index: SessionIndex, registry: ActiveRegistry, now: number): SessionRow {
    const s = ref.summary;
    const stats = this.updateStats(ref);
    return {
      id: ref.id,
      origin: this.origin === 'agent' && ref.isDelegate ? 'delegate' : this.origin,
      title: resolveTitle(displayTitle(s), stats.firstPrompt),
      cwd: s.cwd,
      model: s.currentModelId,
      branch: s.headBranch,
      createdAt: s.createdAt,
      lastActiveAt: lastActive(s),
      messageCount: s.numMessages,
      live: this.livenessIn(index, ref.id, registry, now, false).live,
      kind: s.sessionKind,
      parentId: parentIdOf(ref, index),
      subagentCount: subagentDescendants(index, ref.id).length,
      tokens: stats.tokens,
    };
  }

  private cachedRead<T>(
    cache: Map<string, Cached<T | null>>,
    path: string,
    st: Stats,
    parse: (text: string) => T | null,
  ): T | null {
    const hit = cache.get(path);
    if (fresh(hit, st)) return hit!.value;
    let value: T | null;
    try {
      value = parse(readFileSync(path, 'utf8'));
    } catch {
      value = null;
    }
    cache.set(path, { mtimeMs: st.mtimeMs, size: st.size, value });
    return value;
  }

  private updateStats(ref: SessionRef): UpdateStats {
    const path = join(ref.dir, 'updates.jsonl');
    const st = statUpdates(path);
    if (st !== null && !(st instanceof Error)) {
      const hit = this.stats.get(path);
      if (fresh(hit, st)) return hit!.value;
    }
    const result = this.updates(ref, false);
    return result.ok ? statsOf(result.parsed) : { tokens: null, openTurn: null, firstPrompt: null };
  }

  /**
   * Parse `updates.jsonl`, refreshing the stats cache; `keep` also retains the transcript. `helper`: the session has a
   * parent link, so its bare user chunks (its parent's messages) stay messages.
   */
  private updates(ref: SessionRef, keep: boolean, helper = false): UpdatesResult {
    const path = join(ref.dir, 'updates.jsonl');
    const st = statUpdates(path);
    if (st === null) return { ok: true, parsed: EMPTY_PARSED };
    if (st instanceof Error) return { ok: false, error: st.message };
    const hit = this.transcripts.get(path);
    if (fresh(hit, st) && hit!.helper === helper) {
      this.transcripts.delete(path);
      this.transcripts.set(path, hit!);
      if (!fresh(this.stats.get(path), st)) {
        this.stats.set(path, { mtimeMs: st.mtimeMs, size: st.size, value: statsOf(hit!.value) });
      }
      return { ok: true, parsed: hit!.value };
    }
    let text: string;
    try {
      text = readFileSync(path, 'utf8');
    } catch (err) {
      return { ok: false, error: `cannot read updates.jsonl: ${(err as Error).message}` };
    }
    const parsed = parseUpdates(text, helper ? { helper, sessionId: ref.id } : {});
    this.stats.set(path, { mtimeMs: st.mtimeMs, size: st.size, value: statsOf(parsed) });
    if (keep) {
      this.transcripts.set(path, { mtimeMs: st.mtimeMs, size: st.size, value: parsed, helper });
      while (this.transcripts.size > TRANSCRIPT_CACHE_ENTRIES) {
        this.transcripts.delete(this.transcripts.keys().next().value!);
      }
    }
    return { ok: true, parsed };
  }
}

/**
 * Every indexed session under `id` through subagent `meta.json` links, breadth
 * first, skipping children whose folder is gone. This is what delete removes.
 */
export function subagentDescendants(index: SessionIndex, id: string): SessionRef[] {
  const out: SessionRef[] = [];
  const seen = new Set([id]);
  const queue = [id];
  for (let i = 0; i < queue.length; i++) {
    for (const link of index.childrenOf.get(queue[i]!) ?? []) {
      if (seen.has(link.childId)) continue;
      seen.add(link.childId);
      const child = index.sessions.get(link.childId);
      if (child === undefined) continue;
      out.push(child);
      queue.push(child.id);
    }
  }
  return out;
}

function withEvents(source: LaneSource, events: ParsedEvents | null): LaneSource {
  if (events === null || (events.segments.length === 0 && events.lastTs <= source.lastTs)) return source;
  return {
    ...source,
    lastTs: Math.max(source.lastTs, events.lastTs),
    ...(events.segments.length > 0 ? { eventSpans: events.segments } : {}),
  };
}

/** A session's whole `updates.jsonl`; null when it is missing, unusable or past {@link MAX_UPDATES_BYTES}. */
function readUpdatesText(ref: SessionRef): string | null {
  const path = join(ref.dir, 'updates.jsonl');
  const st = statUpdates(path);
  if (st === null || st instanceof Error) return null;
  try {
    return readFileSync(path, 'utf8');
  } catch {
    return null;
  }
}

/** A stored picture as served: never SVG (it could carry script), never past {@link MAX_PICTURE_BYTES}. */
function served(block: { mediaType: string; data: string } | undefined): PromptPictureRead {
  if (block === undefined) return { ok: false, error: 'not-found' };
  const mediaType = block.mediaType.toLowerCase();
  if (!PICTURE_TYPES.has(mediaType)) return { ok: false, error: 'unsupported' };
  if (base64Bytes(block.data) > MAX_PICTURE_BYTES) return { ok: false, error: 'too-large' };
  return { ok: true, mediaType, data: block.data };
}

/** `null` = no file; an `Error` = present but unusable. */
function statUpdates(path: string): Stats | Error | null {
  let st: Stats;
  try {
    st = lstatSync(path);
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code === 'ENOENT') return null;
    return new Error(`cannot stat updates.jsonl: ${(err as Error).message}`);
  }
  if (!st.isFile()) return new Error('updates.jsonl is not a regular file');
  if (st.size > MAX_UPDATES_BYTES) {
    return new Error(`updates.jsonl is too large to display (${Math.round(st.size / 1_048_576)} MB)`);
  }
  return st;
}

function statsOf(parsed: ParsedUpdates): UpdateStats {
  const prompt = parsed.transcript.find((e) => e.kind === 'user' && e.interjection !== true && e.note !== true);
  const firstPrompt = prompt?.kind === 'user' ? prompt.text.slice(0, FIRST_PROMPT_CHARS) : null;
  if (parsed.turnsWithUsage === 0) return { tokens: null, openTurn: parsed.openTurn, firstPrompt };
  const tokens: SessionTokens = { input: 0, output: 0, cached: 0 };
  for (const t of parsed.turns) {
    tokens.input += t.inputTokens;
    tokens.output += t.outputTokens;
    tokens.cached += t.cachedTokens;
  }
  return { tokens, openTurn: parsed.openTurn, firstPrompt };
}

/**
 * Subagent parent from the parent's `meta.json`; else the summary's
 * `parent_session_id`, except for `subagent_resume`, where it names the resumed
 * SOURCE child rather than a parent.
 */
function parentIdOf(ref: SessionRef, index: SessionIndex): string | null {
  const link = index.parentOf.get(ref.id);
  if (link !== undefined) return link.parentId;
  if (ref.summary.sessionKind === 'subagent_resume') return null;
  return ref.summary.parentSessionId;
}
