import { AppWindow } from 'lucide-react';
import { useEffect, useRef, useState, type ReactElement } from 'react';

import { requestPreview, type PreviewKind } from '../../../lib/preview';
import { WEB } from '../../../lib/web-strings';
import { openPreview } from '../../../lib/web-view';
import { Button } from '../../arc/button/button';
import styles from './preview-button.module.css';

/** MAIN answers in a few milliseconds; the spinner shows only for an answer slower than this, so it never flickers. */
const BUSY_AFTER_MS = 120;

/** Runs a finished `html` or `svg` block in a Peek tab. Drawn in the code panel's corner, beside Copy. */
export function PreviewButton({ kind, code }: { kind: PreviewKind; code: string }): ReactElement {
  const [busy, setBusy] = useState(false);
  const pending = useRef(false);
  const live = useRef(true);

  useEffect(() => {
    live.current = true;
    return () => {
      live.current = false;
    };
  }, []);

  const run = async (): Promise<void> => {
    if (pending.current) return;
    pending.current = true;
    const timer = setTimeout(() => {
      if (live.current) setBusy(true);
    }, BUSY_AFTER_MS);
    const address = await requestPreview(kind, code);
    clearTimeout(timer);
    pending.current = false;
    if (!live.current) return;
    setBusy(false);
    if (address !== null) openPreview({ url: address.url, previewId: address.id, code });
  };

  return (
    <Button variant="ghost" size="sm" className={styles.button} loading={busy} onClick={() => void run()}>
      <AppWindow size={16} strokeWidth={1.75} aria-hidden="true" />
      {WEB.preview.button}
    </Button>
  );
}
