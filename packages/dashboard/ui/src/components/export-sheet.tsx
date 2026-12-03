import { ExternalLink, FolderOpen, TriangleAlert } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type ReactElement } from 'react';
import { Link } from 'react-router-dom';

import type { SessionDetailResponse, TranscriptEntry } from '../../../src/agent-sessions/types.js';
import { AGENT_CHECK_PROMPT, parseAgentCheck } from '../../../src/export/agent-check.js';
import { maskValue } from '../../../src/export/mask.js';
import {
  DEFAULT_GROUPS,
  EXPORT_EXPIRED,
  EXPORT_GROUPS,
  NO_REVEAL,
  type AgentKind,
  type ExportFinding,
  type ExportGroup,
  type ExportSaveResponse,
  type ExportScanResponse,
  type FindingKind,
} from '../../../src/export/types.js';
import { DashboardApiError, getJson, mutate } from '../lib/api';
import type { ChatHostState } from '../lib/chat-types';
import { errMessage } from '../lib/errors';
import { EXPORT, fillCount, ISSUE_URL, KIND_LABELS } from '../lib/export-strings';
import { formatBytes } from '../lib/format';
import { toast } from '../lib/toast';
import { ButtonLink } from './arc-x/button-link/button-link';
import { PathText } from './arc-x/path-text/path-text';
import { RedactionReview, type ReviewGroup, type ReviewTone } from './arc-x/redaction-review/redaction-review';
import { StepSheet } from './arc-x/step-sheet/step-sheet';
import { Button } from './arc/button/button';
import { Switch } from './arc/switch/switch';
import styles from './export-sheet.module.css';

export interface ExportSheetProps {
  /** The session to export: a Chat or Work conversation id. */
  sessionId: string;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** The page knows a turn runs now (the scan's view can be a moment old). */
  busy?: boolean;
}

/** One row the agent's check named. */
interface ExtraRow {
  id: string;
  kind: AgentKind;
  text: string;
  message: number | null;
  redacted: boolean;
}

type AgentState = { at: 'idle' } | { at: 'asking' } | { at: 'done'; found: number } | { at: 'failed'; why: string };

const STEPS = [
  { id: 'export-contents', title: EXPORT.steps.contents },
  { id: 'export-review', title: EXPORT.steps.review },
  { id: 'export-save', title: EXPORT.steps.save },
] as const;

const KIND_ORDER = Object.keys(KIND_LABELS) as FindingKind[];

const TONES: Record<FindingKind, ReviewTone> = {
  secret: 'danger',
  token: 'amber',
  secret_field: 'amber',
  url_credentials: 'amber',
  email: 'violet',
  user: 'violet',
  name: 'violet',
  home: 'sky',
  host: 'sky',
  path: 'sky',
  hostname: 'sky',
  code: 'teal',
  codename: 'teal',
  other: 'teal',
};

const POLL_MS = 2_000;
const AGENT_WAIT_MS = 10 * 60 * 1_000;

/** Whether a finding's file is in the zip: every content of one of its files is picked. */
function shown(finding: ExportFinding, contents: ReadonlySet<ExportGroup>): boolean {
  return finding.groups.some((groups) => groups.every((g) => contents.has(g)));
}

/** The answer of the last check turn: the assistant text after the prompt, once its turn ended. */
function checkAnswer(entries: readonly TranscriptEntry[]): string | null {
  let start = -1;
  for (let i = entries.length - 1; i >= 0; i--) {
    const entry = entries[i]!;
    if (entry.kind === 'user' && entry.text.trim() === AGENT_CHECK_PROMPT.trim()) {
      start = i;
      break;
    }
  }
  if (start === -1) return null;
  const parts: string[] = [];
  for (let i = start + 1; i < entries.length; i++) {
    const entry = entries[i]!;
    if (entry.kind === 'assistant') parts.push(entry.text);
    if (entry.kind === 'turn-end') return parts.join('\n');
  }
  return null;
}

function stepCount(n: number, count: number): string {
  return EXPORT.stepCount.split('{n}').join(String(n)).split('{count}').join(String(count));
}

/**
 * Export for debug: pick the contents, review what goes out, save a zip in Downloads. The scan and the zip are made by
 * the host; this sheet only shows them and sends the choices back.
 */
export function ExportSheet({ sessionId, open, onOpenChange, busy = false }: ExportSheetProps): ReactElement {
  const [scan, setScan] = useState<ExportScanResponse | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [step, setStep] = useState(0);
  const [contents, setContents] = useState<ReadonlySet<ExportGroup>>(new Set(DEFAULT_GROUPS));
  const [kept, setKept] = useState<ReadonlySet<string>>(new Set());
  const [extra, setExtra] = useState<readonly ExtraRow[]>([]);
  const [agent, setAgent] = useState<AgentState>({ at: 'idle' });
  const [saving, setSaving] = useState(false);
  const [saved, setSaved] = useState<ExportSaveResponse | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const asking = useRef<{ stop: () => void } | null>(null);

  useEffect(() => {
    if (!open) return;
    let live = true;
    setScan(null);
    setLoadError(null);
    setStep(0);
    setKept(new Set());
    setExtra([]);
    setAgent({ at: 'idle' });
    setSaved(null);
    setSaveError(null);
    setSaving(false);
    mutate<ExportScanResponse>('POST', `/api/sessions/${encodeURIComponent(sessionId)}/export/scan`).then(
      (result) => {
        if (!live) return;
        setScan(result);
        const picked = new Set<ExportGroup>();
        for (const group of result.groups) {
          if (group.id !== 'pictures' && (group.files > 0 || group.id === 'setup')) picked.add(group.id);
        }
        setContents(picked);
      },
      (err: unknown) => {
        if (live) setLoadError(errMessage(err));
      },
    );
    return () => {
      live = false;
    };
  }, [open, sessionId, attempt]);

  useEffect(() => {
    if (open) return;
    asking.current?.stop();
    asking.current = null;
  }, [open]);
  useEffect(() => () => asking.current?.stop(), []);

  const groups = useMemo((): ReviewGroup[] => {
    if (scan === null) return [];
    const byKind = new Map<FindingKind, ReviewGroup['rows'][number][]>();
    for (const finding of scan.findings) {
      if (!shown(finding, contents)) continue;
      const rows = byKind.get(finding.kind) ?? [];
      rows.push({
        id: finding.id,
        where: finding.where,
        preview: finding.preview,
        count: finding.count,
        locked: finding.locked,
        redacted: finding.locked || !kept.has(finding.id),
      });
      byKind.set(finding.kind, rows);
    }
    for (const row of extra) {
      const rows = byKind.get(row.kind) ?? [];
      rows.push({
        id: row.id,
        where: row.message !== null ? fillCount(EXPORT.review.agentWhere, row.message) : EXPORT.review.agentNoWhere,
        preview: `\u0001${maskValue(row.kind, row.text)}\u0002`,
        locked: false,
        redacted: row.redacted,
      });
      byKind.set(row.kind, rows);
    }
    return KIND_ORDER.filter((kind) => byKind.has(kind)).map((kind) => ({
      kind,
      label: KIND_LABELS[kind],
      tone: TONES[kind],
      rows: byKind.get(kind) ?? [],
    }));
  }, [scan, contents, kept, extra]);

  const setRow = (id: string, redacted: boolean): void => {
    if (extra.some((row) => row.id === id)) {
      setExtra((rows) => rows.map((row) => (row.id === id ? { ...row, redacted } : row)));
      return;
    }
    setKept((prev) => {
      const next = new Set(prev);
      if (redacted) next.delete(id);
      else next.add(id);
      return next;
    });
  };
  const setKind = (kind: string, redacted: boolean): void => {
    const group = groups.find((g) => g.kind === kind);
    if (group === undefined) return;
    const ids = new Set(group.rows.filter((r) => !r.locked).map((r) => r.id));
    setExtra((rows) => rows.map((row) => (ids.has(row.id) ? { ...row, redacted } : row)));
    setKept((prev) => {
      const next = new Set(prev);
      for (const id of ids) {
        if (extra.some((row) => row.id === id)) continue;
        if (redacted) next.delete(id);
        else next.add(id);
      }
      return next;
    });
  };

  const agentOff =
    scan === null
      ? EXPORT.layers.agentCold
      : !scan.agent.live
        ? EXPORT.layers.agentCold
        : scan.agent.busy || busy
          ? EXPORT.layers.agentBusy
          : null;

  const askAgent = (): void => {
    if (agentOff !== null || agent.at === 'asking') return;
    setAgent({ at: 'asking' });
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const stop = (): void => {
      stopped = true;
      if (timer !== null) clearTimeout(timer);
    };
    asking.current = { stop };
    const started = Date.now();
    const finish = (state: AgentState): void => {
      if (stopped) return;
      stop();
      asking.current = null;
      setAgent(state);
    };
    const poll = (): void => {
      if (stopped) return;
      if (Date.now() - started > AGENT_WAIT_MS) {
        finish({ at: 'failed', why: EXPORT.layers.agentLate });
        return;
      }
      Promise.all([
        getJson<SessionDetailResponse>(`/api/sessions/${encodeURIComponent(sessionId)}`),
        getJson<ChatHostState>('/api/chat/state'),
      ]).then(
        ([detail, host]) => {
          if (stopped) return;
          const answer = checkAnswer(detail.transcript);
          if (answer === null && host.active.some((a) => a.conversationId === sessionId && a.waiting)) {
            finish({ at: 'failed', why: EXPORT.layers.agentWaiting });
            return;
          }
          if (answer === null) {
            timer = setTimeout(poll, POLL_MS);
            return;
          }
          const rows = parseAgentCheck(answer);
          setExtra((prev) => {
            const seen = new Set(prev.map((row) => `${row.kind}\u0000${row.text}`));
            const added: ExtraRow[] = [];
            for (const row of rows) {
              const key = `${row.kind}\u0000${row.text}`;
              if (seen.has(key)) continue;
              seen.add(key);
              added.push({ id: `a${prev.length + added.length}`, ...row, redacted: true });
            }
            return [...prev, ...added];
          });
          finish({ at: 'done', found: rows.length });
        },
        () => {
          timer = setTimeout(poll, POLL_MS);
        },
      );
    };
    mutate('POST', `/api/chat/conversations/${encodeURIComponent(sessionId)}/prompt`, {
      text: AGENT_CHECK_PROMPT,
    }).then(
      () => {
        timer = setTimeout(poll, POLL_MS);
      },
      (err: unknown) => finish({ at: 'failed', why: `${EXPORT.layers.agentFailed} ${errMessage(err)}` }),
    );
  };
  const stopAsking = (): void => {
    asking.current?.stop();
    asking.current = null;
    setAgent({ at: 'idle' });
  };

  const save = (): void => {
    if (scan === null || saving) return;
    setStep(2);
    setSaving(true);
    setSaveError(null);
    const body = {
      snapshot: scan.snapshot,
      contents: EXPORT_GROUPS.filter((g) => contents.has(g)),
      keep: scan.findings.filter((f) => !f.locked && kept.has(f.id)).map((f) => f.id),
      extra: extra.filter((row) => row.redacted).map((row) => ({ text: row.text, kind: row.kind })),
    };
    mutate<ExportSaveResponse>('POST', `/api/sessions/${encodeURIComponent(sessionId)}/export`, body).then(
      (result) => {
        setSaving(false);
        setSaved(result);
      },
      (err: unknown) => {
        setSaving(false);
        setSaveError(
          err instanceof DashboardApiError && err.reason === EXPORT_EXPIRED
            ? EXPORT.expired
            : `${EXPORT.saveFailed} ${errMessage(err)}`,
        );
      },
    );
  };

  const reveal = (): void => {
    if (saved === null) return;
    mutate('POST', '/api/app/reveal', { path: saved.path }).catch((err: unknown) => {
      if (err instanceof DashboardApiError && err.reason === NO_REVEAL) return;
      toast.error(EXPORT.revealFailed, { description: errMessage(err) });
    });
  };

  const close = (): void => onOpenChange(false);
  const busyNow = saving;

  let body: ReactElement;
  let actions: ReactElement;
  if (scan === null) {
    body =
      loadError === null ? (
        <p className={styles.muted} aria-live="polite">
          {EXPORT.reading}
        </p>
      ) : (
        <div className={styles.stack}>
          <p className={styles.error} role="alert">
            {EXPORT.readFailed} {loadError}
          </p>
        </div>
      );
    actions = (
      <>
        <Button variant="ghost" onClick={close}>
          {EXPORT.cancel}
        </Button>
        {loadError !== null ? (
          <Button variant="secondary" onClick={() => setAttempt((n) => n + 1)}>
            {EXPORT.tryAgain}
          </Button>
        ) : null}
      </>
    );
  } else if (step === 0) {
    body = (
      <div className={styles.stack}>
        <p className={styles.muted}>{EXPORT.contentsHint}</p>
        <ul className={styles.contents}>
          {scan.groups.map((group) => {
            const words = EXPORT.groups[group.id];
            const empty = group.files === 0 && group.id !== 'setup';
            const label = group.id === 'subagents' ? `${words.label} (${scan.subagents})` : words.label;
            const note =
              group.id === 'subagents'
                ? fillCount(words.note, scan.subagents)
                : group.id === 'pictures'
                  ? fillCount(words.note, scan.pictures)
                  : words.note;
            const id = `export-group-${group.id}`;
            return (
              <li key={group.id} className={styles.content} data-empty={empty || undefined}>
                <span className={styles.contentText}>
                  <label htmlFor={id} className={styles.contentLabel}>
                    {label}
                  </label>
                  <span className={styles.contentNote}>{empty ? EXPORT.none : note}</span>
                </span>
                <span className={styles.size}>{empty ? '' : formatBytes(group.bytes)}</span>
                <Switch
                  id={id}
                  checked={contents.has(group.id)}
                  disabled={empty}
                  onCheckedChange={(on) =>
                    setContents((prev) => {
                      const next = new Set(prev);
                      if (on) next.add(group.id);
                      else next.delete(group.id);
                      return next;
                    })
                  }
                />
              </li>
            );
          })}
        </ul>
      </div>
    );
    actions = (
      <>
        <Button variant="ghost" onClick={close}>
          {EXPORT.cancel}
        </Button>
        <Button variant="primary" disabled={contents.size === 0} onClick={() => setStep(1)}>
          {EXPORT.next}
        </Button>
      </>
    );
  } else if (step === 1) {
    const locked = groups.find((g) => g.kind === 'secret')?.rows.length ?? 0;
    const ruleRows = scan.findings.filter((f) => !f.locked && shown(f, contents)).length;
    const personalNote =
      scan.personal.status === 'not-installed' ? EXPORT.layers.personalOffNote : EXPORT.layers.personalNaNote;
    body = (
      <div className={styles.stack}>
        <p className={styles.warning} role="note">
          <TriangleAlert size={14} strokeWidth={1.75} aria-hidden="true" className={styles.warningIcon} />
          <span>
            {EXPORT.warning} <span className={styles.warningMore}>{EXPORT.notAll}</span>
          </span>
        </p>
        <ul className={styles.layers}>
          <li className={styles.layer}>
            <span className={styles.layerName}>{EXPORT.layers.secrets}</span>
            <span className={styles.layerState}>
              {locked} · {EXPORT.layers.secretsNote}
            </span>
          </li>
          <li className={styles.layer}>
            <span className={styles.layerName}>{EXPORT.layers.rules}</span>
            <span className={styles.layerState}>
              {ruleRows} · {EXPORT.layers.rulesNote}
            </span>
          </li>
          <li className={styles.layer}>
            <span className={styles.layerName}>
              {EXPORT.layers.personal}:{' '}
              {scan.personal.status === 'not-installed' ? EXPORT.layers.personalOff : EXPORT.layers.personalNa}
            </span>
            <span className={styles.layerState}>
              {EXPORT.layers.personalWhat} {personalNote}{' '}
              <Link to="/models" className={styles.link} onClick={close}>
                {EXPORT.layers.models}
              </Link>
            </span>
          </li>
          <li className={styles.layer}>
            <span className={styles.layerName}>{EXPORT.layers.agent}</span>
            <span className={styles.layerState}>
              {agent.at === 'asking'
                ? EXPORT.layers.agentAsking
                : agent.at === 'done'
                  ? agent.found === 0
                    ? EXPORT.layers.agentNone
                    : fillCount(EXPORT.layers.agentFound, agent.found)
                  : agent.at === 'failed'
                    ? agent.why
                    : (agentOff ?? EXPORT.layers.agentNote)}
            </span>
            <span className={styles.layerAction}>
              {agent.at === 'asking' ? (
                <Button variant="ghost" size="sm" onClick={stopAsking}>
                  {EXPORT.layers.stop}
                </Button>
              ) : (
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={agentOff !== null}
                  title={agentOff ?? undefined}
                  onClick={askAgent}
                >
                  {EXPORT.layers.agent}
                </Button>
              )}
            </span>
          </li>
        </ul>
        {groups.length === 0 ? (
          <p className={styles.muted}>{EXPORT.review.empty}</p>
        ) : (
          <RedactionReview
            groups={groups}
            onChange={setRow}
            onGroup={setKind}
            labels={{
              list: EXPORT.review.label,
              redacted: EXPORT.review.redacted,
              keep: EXPORT.review.keep,
              locked: EXPORT.review.locked,
              keepAll: EXPORT.review.keepAll,
              redactAll: EXPORT.review.redactAll,
              count: (n) => fillCount(EXPORT.review.count, n),
              summary: (redacted, total) => `${redacted} / ${total} ${EXPORT.review.redacted.toLowerCase()}`,
            }}
          />
        )}
        {scan.moreFindings > 0 ? (
          <p className={styles.muted}>{fillCount(EXPORT.review.more, scan.moreFindings)}</p>
        ) : null}
      </div>
    );
    actions = (
      <>
        <Button variant="ghost" onClick={() => setStep(0)}>
          {EXPORT.back}
        </Button>
        <Button variant="primary" disabled={agent.at === 'asking'} onClick={save}>
          {EXPORT.save}
        </Button>
      </>
    );
  } else {
    body =
      saved !== null ? (
        <div className={styles.stack}>
          <div className={styles.saved}>
            <span className={styles.savedLabel}>{EXPORT.savedTo}</span>
            <PathText path={saved.path} wrap className={styles.savedPath} />
            <span className={styles.size}>{formatBytes(saved.bytes)}</span>
          </div>
          <p className={styles.muted}>{EXPORT.attach}</p>
        </div>
      ) : saveError !== null ? (
        <p className={styles.error} role="alert">
          {saveError}
        </p>
      ) : (
        <p className={styles.muted} aria-live="polite">
          {EXPORT.saving}
        </p>
      );
    actions =
      saved !== null ? (
        <>
          {saved.canReveal ? (
            <Button variant="secondary" onClick={reveal}>
              <FolderOpen size={14} strokeWidth={1.75} aria-hidden="true" />
              {EXPORT.reveal}
            </Button>
          ) : null}
          <ButtonLink href={ISSUE_URL} variant="secondary">
            <ExternalLink size={14} strokeWidth={1.75} aria-hidden="true" />
            {EXPORT.issue}
          </ButtonLink>
          <Button variant="primary" onClick={close}>
            {EXPORT.done}
          </Button>
        </>
      ) : (
        <>
          <Button variant="ghost" disabled={saving} onClick={() => setStep(1)}>
            {EXPORT.back}
          </Button>
          {saveError !== null ? (
            <Button variant="primary" onClick={save}>
              {EXPORT.tryAgain}
            </Button>
          ) : null}
        </>
      );
  }

  return (
    <StepSheet
      open={open}
      onOpenChange={onOpenChange}
      title={EXPORT.title}
      description={EXPORT.description}
      steps={STEPS}
      step={step}
      complete={saved !== null}
      progressLabel={EXPORT.progress}
      countLabel={stepCount}
      actions={actions}
      busy={busyNow}
    >
      {body}
    </StepSheet>
  );
}
