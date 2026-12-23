import { Maximize2 } from 'lucide-react';
import type { ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import type { UiFenceState } from '../../../lib/ui-store';
import { IconButton } from '../icon-button/icon-button';
import styles from './gen-ui-page.module.css';
import { pageTitle } from './page-view';

/**
 * The way from a view to its page, on the top edge of the view: there it stands over no words and no icon of the view.
 * `inSight`: all the time, else while the pointer is on the view or the button has the keyboard focus.
 */
export function PageButton(props: {
  fence: UiFenceState;
  inSight: boolean;
  /** The view was on the page before the button. */
  arrives: boolean;
  onOpen: (opener: HTMLElement) => void;
}): ReactElement {
  return (
    <span
      className={styles.corner}
      data-in-sight={props.inSight ? '' : undefined}
      data-arrives={props.arrives ? '' : undefined}
    >
      <IconButton
        label={fill(CHAT.genui.openPageOf, { title: pageTitle(props.fence) })}
        tooltip={CHAT.genui.openPage}
        className={styles.open}
        icon={<Maximize2 size={14} strokeWidth={1.75} aria-hidden="true" />}
        onFocus={(event) => {
          // The focus that comes back from the page: no tooltip.
          if (event.relatedTarget?.closest('[data-ui-page]') != null) event.preventDefault();
        }}
        onClick={(event) => props.onOpen(event.currentTarget)}
      />
    </span>
  );
}
