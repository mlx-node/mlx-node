import { type ReactElement, useId, useState } from 'react';

import { CodePanel } from '../../components/arc-x/code-panel/code-panel';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Button } from '../../components/arc/button/button';
import { getJson } from '../../lib/api';
import { cn } from '../../lib/cn';
import { SETTINGS } from '../../lib/settings-strings';
import { toast } from '../../lib/toast';
import type { HealthResponse } from '../../lib/types';
import { useJson } from '../../lib/use-api';
import { PageSection } from '../../shell/page';
import { storedMode, storedModel } from '../chat/drafts';
import styles from './settings.module.css';

const DATA = SETTINGS.data;
const REPORT = SETTINGS.debugReport;

function pathItem(key: string, label: string, path: string | undefined): KeyValueItem {
  if (path === undefined) return { key, label, value: null };
  return { key, label, value: <PathText path={path} />, mono: true, copy: path };
}

/** The report for the model the composer has selected now; the host keeps the name only when it knows the model. */
function fetchReport(): Promise<string> {
  const model = storedModel(storedMode());
  const query = model === null ? '' : `?${new URLSearchParams({ model }).toString()}`;
  return getJson<{ text: string }>(`/app/debug-report${query}`).then((body) => body.text);
}

function DebugReportGroup(): ReactElement {
  const titleId = useId();
  const noteId = useId();
  const [text, setText] = useState<string | null>(null);
  const [shown, setShown] = useState(false);
  const [busy, setBusy] = useState<'show' | 'copy' | null>(null);

  const show = (): void => {
    if (shown) {
      setShown(false);
      return;
    }
    if (busy !== null) return;
    setBusy('show');
    fetchReport().then(
      (next) => {
        setText(next);
        setShown(true);
        setBusy(null);
      },
      () => {
        toast.error(REPORT.failed);
        setBusy(null);
      },
    );
  };

  const copy = (): void => {
    if (busy !== null) return;
    setBusy('copy');
    const read = shown && text !== null ? Promise.resolve(text) : fetchReport();
    read.then(
      (next) =>
        navigator.clipboard.writeText(next).then(
          () => {
            toast.success(REPORT.copied, { description: REPORT.copiedNote });
            setBusy(null);
          },
          () => {
            toast.error(REPORT.copyFailed);
            setBusy(null);
          },
        ),
      () => {
        toast.error(REPORT.failed);
        setBusy(null);
      },
    );
  };

  return (
    <section className={styles.group} aria-labelledby={titleId} aria-busy={busy !== null || undefined}>
      <div className={cn(styles.toggleRow, styles.reportRow)}>
        <div className={styles.toggleText}>
          <span id={titleId} className={styles.toggleTitle}>
            {REPORT.title}
          </span>
          <p id={noteId} className={styles.groupDescription}>
            {REPORT.note}
          </p>
        </div>
        <div className={styles.reportActions}>
          <Button
            variant="ghost"
            aria-expanded={shown}
            aria-describedby={noteId}
            loading={busy === 'show'}
            onClick={show}
          >
            {shown ? REPORT.hide : REPORT.show}
          </Button>
          <Button variant="secondary" aria-describedby={noteId} loading={busy === 'copy'} onClick={copy}>
            {REPORT.copy}
          </Button>
        </div>
      </div>
      {shown && text !== null ? (
        <div className={styles.reportPanel}>
          <CodePanel code={text} label={REPORT.label} maxLines={20} wrap keepToggleInPlace />
        </div>
      ) : null}
    </section>
  );
}

/** Settings, Data: the folders this app reads and writes, and the debug report for an issue. */
export function DataTab(): ReactElement {
  const health = useJson<HealthResponse>('/health');
  const paths = health.data;
  return (
    <div className={styles.body}>
      <PageSection title={DATA.title} description={DATA.description}>
        <div className={styles.group}>
          {paths === undefined && health.error !== undefined ? (
            <p className={styles.status}>{DATA.unavailable}</p>
          ) : (
            <div className={styles.rowsBody}>
              <KeyValue
                layout="rows"
                ariaLabel={DATA.label}
                loading={paths === undefined}
                items={[
                  pathItem('models', DATA.models, paths?.modelsDir),
                  pathItem('traces', DATA.traces, paths?.tracesDir),
                  pathItem('runtime', DATA.runtime, paths?.runtimeDir),
                ]}
              />
            </div>
          )}
        </div>
        <DebugReportGroup />
      </PageSection>
    </div>
  );
}
