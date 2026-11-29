import { ExternalLink } from 'lucide-react';
import { type ReactElement, type ReactNode, useEffect, useId, useState } from 'react';

import { GithubMark } from '../../components/arc-x/brand-mark/brand-mark';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { LiveLabel } from '../../components/arc-x/live-label/live-label';
import { MorphLoader } from '../../components/arc-x/morph-loader/morph-loader';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Badge } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Switch } from '../../components/arc/switch/switch';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { formatClock } from '../../lib/format';
import { githubAuthChanged, githubRechecked } from '../../lib/github-refs';
import type { GhAuthState } from '../../lib/github-types';
import { SETTINGS } from '../../lib/settings-strings';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import styles from './settings.module.css';

const GH = SETTINGS.github;
const WORK = SETTINGS.work;

/** What sits under the sentence: a command to run in a terminal, or the link to get `gh`. */
type HeadExtra = { command: string } | 'get-cli' | null;

interface Head {
  badge: ReactNode;
  sentence: string;
  extra: HeadExtra;
}

function headOf(state: GhAuthState): Head {
  switch (state.kind) {
    case 'signed-in':
      return {
        badge: (
          <Badge tone="success" dot>
            {GH.badges.signedIn}
          </Badge>
        ),
        sentence: GH.sentences.signedIn,
        extra: null,
      };
    case 'signed-out':
      if (state.reason === 'bad-token') {
        return {
          badge: (
            <Badge tone="warning" dot>
              {GH.badges.signedOut}
            </Badge>
          ),
          sentence:
            state.login === null ? GH.sentences.badTokenNoLogin : fill(GH.sentences.badToken, { login: state.login }),
          extra: { command: GH.loginCommand },
        };
      }
      return {
        badge: <Badge outline>{GH.badges.signedOut}</Badge>,
        sentence: GH.sentences.noAccount,
        extra: { command: GH.loginCommand },
      };
    case 'not-installed':
      return {
        badge: <Badge outline>{GH.badges.notInstalled}</Badge>,
        sentence: GH.sentences.notInstalled,
        extra: 'get-cli',
      };
    case 'outdated':
      return {
        badge: (
          <Badge tone="warning" dot>
            {GH.badges.outdated}
          </Badge>
        ),
        sentence: GH.sentences.outdated,
        extra: 'get-cli',
      };
    case 'error': {
      const badge = (
        <Badge tone="danger" dot>
          {GH.badges.failed}
        </Badge>
      );
      if (state.reason === 'timeout') return { badge, sentence: GH.sentences.timeout, extra: null };
      if (state.reason === 'unreadable') {
        return { badge, sentence: GH.sentences.unreadable, extra: { command: GH.statusCommand } };
      }
      return { badge, sentence: GH.sentences.failed, extra: { command: GH.statusCommand } };
    }
  }
}

function rowsOf(state: GhAuthState): KeyValueItem[] {
  const rows: KeyValueItem[] = [];
  if (state.login !== null) {
    rows.push({ key: 'account', label: GH.rows.account, value: fill(GH.rows.accountValue, { login: state.login }) });
  }
  if (state.path !== null) {
    rows.push({
      key: 'command',
      label: GH.rows.command,
      value: <PathText path={state.path} />,
      mono: true,
      copy: state.path,
    });
  }
  if (state.version !== null) rows.push({ key: 'version', label: GH.rows.version, value: state.version });
  rows.push({
    key: 'checked',
    label: GH.rows.checked,
    value: formatClock(state.checkedAt, true),
    hint: state.kind === 'error' ? GH.rows.retried : GH.rows.kept,
  });
  return rows;
}

const LOADING_ROWS: KeyValueItem[] = [
  { key: 'account', label: GH.rows.account, value: null },
  { key: 'command', label: GH.rows.command, value: null },
  { key: 'version', label: GH.rows.version, value: null },
  { key: 'checked', label: GH.rows.checked, value: null },
];

function Extra({ extra }: { extra: HeadExtra }): ReactNode {
  if (extra === null) return null;
  if (extra === 'get-cli') {
    return (
      <p className={styles.command}>
        <a className="link inline-flex items-center gap-1" href={GH.getCliUrl} target="_blank" rel="noreferrer">
          {GH.getCli}
          <ExternalLink size={12} aria-hidden="true" />
        </a>
      </p>
    );
  }
  return (
    <div className={styles.command}>
      <code>{extra.command}</code>
      <CopyButton value={extra.command} label={GH.copyCommand} />
    </div>
  );
}

/** The newer of the state the page read and the one a Recheck returned. */
function newest(read: GhAuthState | undefined, rechecked: GhAuthState | null): GhAuthState | undefined {
  if (rechecked === null) return read;
  if (read === undefined) return rechecked;
  return read.checkedAt > rechecked.checkedAt ? read : rechecked;
}

function GithubSection(): ReactElement {
  const titleId = useId();
  const auth = useJson<GhAuthState>('/github/auth');
  const [rechecked, setRechecked] = useState<GhAuthState | null>(null);
  const [checking, setChecking] = useState(false);
  const [recheckFailed, setRecheckFailed] = useState(false);
  const state = newest(auth.data, rechecked);

  useEffect(() => {
    if (state !== undefined) githubAuthChanged(state);
  }, [state]);

  const recheck = (): void => {
    if (checking) return;
    setChecking(true);
    setRecheckFailed(false);
    mutate<GhAuthState>('POST', '/github/auth/recheck').then(
      (next) => {
        githubRechecked(next);
        setRechecked(next);
        setChecking(false);
      },
      () => {
        setRecheckFailed(true);
        setChecking(false);
      },
    );
  };

  const head: Head =
    state !== undefined
      ? headOf(state)
      : auth.error !== undefined
        ? {
            badge: (
              <Badge tone="danger" dot>
                {GH.badges.failed}
              </Badge>
            ),
            sentence: '',
            extra: null,
          }
        : {
            badge: (
              <Badge icon={<MorphLoader status="loading" size={14} />}>
                <LiveLabel active>{GH.badges.checking}</LiveLabel>
              </Badge>
            ),
            sentence: GH.sentences.checking,
            extra: null,
          };
  const unreachable =
    state === undefined ? auth.error !== undefined : recheckFailed || (auth.error !== undefined && rechecked === null);

  return (
    <PageSection
      title={GH.title}
      description={GH.description}
      actions={
        <Button variant="secondary" loading={checking} onClick={recheck}>
          {checking ? GH.checking : GH.recheck}
        </Button>
      }
    >
      <section className={styles.group} aria-labelledby={titleId} aria-busy={checking || undefined}>
        <div className={styles.groupHead} role="status" aria-live="polite">
          <div className={styles.groupHeadRow}>
            <span className={styles.mark}>
              <GithubMark size={16} />
            </span>
            <h3 id={titleId} className={styles.groupTitle}>
              {GH.group}
            </h3>
            <span className={styles.groupBadge}>{head.badge}</span>
          </div>
          {head.sentence === '' ? null : <p className={styles.groupDescription}>{head.sentence}</p>}
        </div>
        {unreachable ? (
          <p className={styles.groupAlert} role="alert">
            {GH.sentences.unreachable}
          </p>
        ) : null}
        <Extra extra={head.extra} />
        {state !== undefined || auth.error === undefined ? (
          <div className={styles.rowsBody}>
            <KeyValue
              layout="rows"
              ariaLabel={GH.rows.label}
              loading={state === undefined}
              items={state === undefined ? LOADING_ROWS : rowsOf(state)}
            />
          </div>
        ) : null}
      </section>
    </PageSection>
  );
}

interface WorkSettings {
  claudeCode: boolean;
}

function WorkSection(): ReactElement {
  const titleId = useId();
  const noteId = useId();
  const work = useJson<WorkSettings>('/chat/work/settings');
  const [saved, setSaved] = useState<WorkSettings | null>(null);
  const shown = saved ?? work.data ?? null;

  const save = (next: WorkSettings): void => {
    const before = shown;
    setSaved(next);
    mutate<WorkSettings>('PUT', '/chat/work/settings', next).then(setSaved, () => {
      setSaved(before);
      toast.error(WORK.saveFailed);
    });
  };

  return (
    <PageSection title={WORK.title}>
      <div className={styles.group}>
        {shown === null && work.error !== undefined ? (
          <p className={styles.status}>{WORK.unavailable}</p>
        ) : (
          <div className={styles.toggleRow}>
            <div className={styles.toggleText}>
              <span id={titleId} className={styles.toggleTitle}>
                {WORK.claudeCode}
              </span>
              <p id={noteId} className={styles.groupDescription}>
                {shown === null ? <Placeholder width="70%" inline /> : shown.claudeCode ? WORK.on : WORK.off}
              </p>
            </div>
            <Switch
              aria-labelledby={titleId}
              aria-describedby={noteId}
              checked={shown?.claudeCode ?? false}
              disabled={shown === null}
              onCheckedChange={(claudeCode) => save({ claudeCode })}
            />
          </div>
        )}
      </div>
    </PageSection>
  );
}

/** Settings, Coding: the GitHub CLI sign-in that GitHub link chips use, and Claude Code in Work. */
export function CodingTab(): ReactElement {
  return (
    <div className={styles.body}>
      <GithubSection />
      <WorkSection />
    </div>
  );
}
