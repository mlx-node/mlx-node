import { Terminal } from 'lucide-react';
import { type ReactElement, useState } from 'react';

import { CodePanel } from '../../components/arc-x/code-panel/code-panel';
import { LiveDot } from '../../components/arc-x/live-dot/live-dot';
import { CopyButton } from '../../components/arc/copy-button/copy-button';
import { Drawer, DrawerContent } from '../../components/arc/drawer/drawer';
import SegmentedControl from '../../components/arc/segmented-control/segmented-control';
import type { CodeLang } from '../../lib/code-lang';
import { storeText } from '../../lib/gmail-view';
import { clampUnit, type DecisionPolicy, type SystemOneMode } from '../../lib/system-one';
import styles from './system-one.module.css';

export type ApiGuideLanguage = 'ts' | 'python' | 'curl' | 'sdk';

export interface ApiGuideDrawerProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  mode: SystemOneMode;
  modelId: string;
  endpointUrl: string;
  /** Non-null when an external `mlx serve` process is already live on localhost. */
  liveServePort: number | null;
  policy: DecisionPolicy;
  tsSnippet: string;
  pythonSnippet: string;
  curlSnippet: string;
  sdkSnippet: string;
}

function pct(value: number): string {
  return `${String(Math.round(clampUnit(value) * 100))} %`;
}

/** How to call System One from an app: start the server, send the request, route by confidence. */
export function ApiGuideDrawer({
  open,
  onOpenChange,
  mode,
  modelId,
  endpointUrl,
  liveServePort,
  policy,
  tsSnippet,
  pythonSnippet,
  curlSnippet,
  sdkSnippet,
}: ApiGuideDrawerProps): ReactElement {
  const [lang, setLang] = useState<ApiGuideLanguage>('ts');

  const serveCommand = 'mlx serve --port 8080';
  const activeCode =
    lang === 'ts' ? tsSnippet : lang === 'python' ? pythonSnippet : lang === 'curl' ? curlSnippet : sdkSnippet;
  const activeLabel =
    lang === 'ts'
      ? 'TypeScript fetch snippet'
      : lang === 'python'
        ? 'Python requests snippet'
        : lang === 'curl'
          ? 'cURL snippet'
          : '@mlx-node/lm in-process SDK snippet';
  const activeLanguage: CodeLang = lang === 'python' ? 'python' : lang === 'curl' ? 'shell' : 'typescript';
  const routeLine =
    mode === 'decide'
      ? `Auto-Yes at ${pct(policy.yesThreshold)} or more, Auto-No at ${pct(policy.noThreshold)} or less, choices at ${pct(policy.minConfidence)} or more; the rest goes to review.`
      : `Auto-accept at ${pct(policy.minConfidence)} or more; the rest goes to review.`;

  return (
    <Drawer open={open} onOpenChange={onOpenChange}>
      <DrawerContent
        side="right"
        title="Call System One from your app"
        description={
          mode === 'decide'
            ? 'Send the same questions to your local CLEF model over HTTP.'
            : 'Send the same fields to your local Clairic model over HTTP.'
        }
      >
        <ol className={styles.apiSteps}>
          <li className={styles.apiStep}>
            <span className={styles.apiStepNum} aria-hidden="true">
              1
            </span>
            <div className={styles.apiStepBody}>
              <h3 className={styles.apiStepTitle}>Start the server</h3>
              {liveServePort !== null ? (
                <div className={styles.apiCmdLine}>
                  <LiveDot tone="success" size={6} label="Live" />
                  <span className={styles.apiCmdText}>{`mlx serve is live on :${String(liveServePort)}`}</span>
                  <CopyButton value={endpointUrl} label="Copy URL" />
                </div>
              ) : (
                <div className={styles.apiCmdLine}>
                  <Terminal size={13} strokeWidth={1.75} aria-hidden="true" className="shrink-0 text-muted" />
                  <code className={styles.apiCmdText}>{serveCommand}</code>
                  <CopyButton value={serveCommand} label="Copy command" />
                </div>
              )}
              <p className={styles.apiStepNote}>
                {`POST ${endpointUrl} with model "${modelId}". Models load on the first request. Add `}
                <code>--auth-token &lt;secret&gt;</code>
                {storeText(' before you open the port beyond {device}.')}
              </p>
            </div>
          </li>

          <li className={styles.apiStep}>
            <span className={styles.apiStepNum} aria-hidden="true">
              2
            </span>
            <div className={styles.apiStepBody}>
              <h3 className={styles.apiStepTitle}>Send a request</h3>
              <SegmentedControl
                label="API snippet language"
                options={[
                  { value: 'ts', label: 'TypeScript' },
                  { value: 'python', label: 'Python' },
                  { value: 'curl', label: 'cURL' },
                  { value: 'sdk', label: 'Node SDK' },
                ]}
                value={lang}
                onValueChange={(next) => setLang(next as ApiGuideLanguage)}
              />
              <CodePanel code={activeCode} label={activeLabel} language={activeLanguage} ownText wrap maxLines={22} />
              {lang === 'sdk' ? (
                <p className={styles.apiStepNote}>
                  The Node SDK loads the model inside your process with <code>@mlx-node/lm</code>, with no server.
                </p>
              ) : null}
            </div>
          </li>

          <li className={styles.apiStep}>
            <span className={styles.apiStepNum} aria-hidden="true">
              3
            </span>
            <div className={styles.apiStepBody}>
              <h3 className={styles.apiStepTitle}>Route by confidence</h3>
              <p className={styles.apiStepNote}>{routeLine}</p>
            </div>
          </li>
        </ol>
      </DrawerContent>
    </Drawer>
  );
}
