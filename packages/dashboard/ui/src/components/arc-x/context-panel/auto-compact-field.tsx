// After the model menu of the Arc Pro item context-window (uiarc.dev): a quiet button, radio rows, a number at the end.
import { ChevronDown } from 'lucide-react';
import { useId, useState, type ReactElement } from 'react';

import { AUTO_COMPACT_CHOICES, compactsAtPercent } from '../../../../../src/chat/auto-compact.js';
import { CHAT, fill } from '../../../lib/chat-strings';
import { formatTokenSize } from '../../../lib/format';
import { Button } from '../../arc/button/button';
import { Menu, MenuGroup, MenuRadio } from '../menu/menu';
import styles from './auto-compact-field.module.css';

export interface AutoCompactFieldProps {
  /** The base model the limit is for. */
  model: string;
  /** The saved limit in tokens; null is Auto. */
  tokens: number | null;
  /** The window of the conversation's model. */
  window: number;
  /** Tokens in the context now; null while unknown. */
  used: number | null;
  /** The running agent has an older limit until its work ends. */
  waits: boolean;
  onChange: (tokens: number | null) => void;
}

export interface LimitRow {
  tokens: number | null;
  label: string;
  end?: string;
  disabled?: boolean;
}

/**
 * Auto, then each limit under the line where Auto compacts, largest first. One the context is already past is off:
 * Compact now does that. The saved limit is always a row, also when it does nothing for this model.
 */
export function limitRows(saved: number | null, window: number, used: number | null): LimitRow[] {
  const auto = compactsAtPercent(null, window);
  const under = AUTO_COMPACT_CHOICES.filter((tokens) => compactsAtPercent(tokens, window) < auto);
  if (saved !== null && !under.includes(saved)) under.push(saved);
  const rows: LimitRow[] = [
    { tokens: null, label: CHAT.history.contextLimitAuto, end: formatTokenSize(Math.round((window * auto) / 100)) },
  ];
  for (const tokens of under.sort((a, b) => b - a)) {
    const percent = compactsAtPercent(tokens, window);
    const label = formatTokenSize(tokens);
    if (percent >= auto) rows.push({ tokens, label, end: CHAT.history.contextLimitOver });
    else if (tokens !== saved && used !== null && used * 100 >= window * percent) {
      rows.push({ tokens, label, end: CHAT.history.contextLimitNow, disabled: true });
    } else rows.push({ tokens, label });
  }
  return rows;
}

/** Where a conversation compacts by itself. Not drawn for a window too small for any limit, unless one is saved. */
export function AutoCompactField({
  model,
  tokens,
  window,
  used,
  waits,
  onChange,
}: AutoCompactFieldProps): ReactElement | null {
  const [open, setOpen] = useState(false);
  const noteId = useId();
  const rows = limitRows(tokens, window, used);
  if (rows.length < 2) return null;
  const shown = tokens === null ? CHAT.history.contextLimitAuto : formatTokenSize(tokens);
  return (
    <div className={styles.field}>
      <span className={styles.label}>{CHAT.history.contextLimit}</span>
      <Menu
        label={CHAT.history.contextLimit}
        open={open}
        onOpenChange={setOpen}
        side="bottom"
        align="end"
        trigger={
          <Button
            type="button"
            variant="secondary"
            size="sm"
            className={styles.trigger}
            aria-label={`${CHAT.history.contextLimit} ${shown}`}
            aria-describedby={noteId}
          >
            {shown}
            <ChevronDown className={styles.chevron} size={14} strokeWidth={1.75} aria-hidden="true" />
          </Button>
        }
      >
        <MenuGroup label={CHAT.history.contextLimit}>
          {rows.map((row) => (
            <MenuRadio
              key={row.tokens ?? 'auto'}
              label={row.label}
              name={row.end === undefined ? undefined : `${row.label}, ${row.end}`}
              end={row.end}
              disabled={row.disabled}
              checked={row.tokens === tokens}
              onSelect={() => {
                setOpen(false);
                if (row.tokens !== tokens) onChange(row.tokens);
              }}
            />
          ))}
        </MenuGroup>
      </Menu>
      <p id={noteId} className={styles.note}>
        {waits ? CHAT.history.contextLimitWaits : fill(CHAT.history.contextLimitNote, { model })}
      </p>
    </div>
  );
}
