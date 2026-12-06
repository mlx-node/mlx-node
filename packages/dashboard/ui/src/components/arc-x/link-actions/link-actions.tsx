import { Compass, Link as LinkIcon, PanelRight } from 'lucide-react';
import type { MouseEvent, ReactElement } from 'react';

import { useBrowserInfo } from '../../../lib/browser-info';
import { cn } from '../../../lib/cn';
import { useLinkTarget } from '../../../lib/link-target';
import { WEB } from '../../../lib/web-strings';
import { canPeek, openInBrowser, openWebView } from '../../../lib/web-view';
import {
  ExpandingButtonGroup,
  type ExpandingButtonGroupItem,
} from '../../arc/expanding-button-group/expanding-button-group';
import { writeClipboard } from '../../arc/lib/use-copy-feedback';
import styles from './link-actions.module.css';

export interface LinkActionsProps {
  url: string;
  /** After Peek or the browser opened the link, so the surface holding the actions can go. */
  onOpened?: () => void;
  className?: string;
}

/** Keeps the focus where it was: the actions sit on a hover surface that never takes it. */
function keepFocus(event: MouseEvent<HTMLDivElement>): void {
  event.preventDefault();
}

/**
 * Peek, the default browser and Copy for one link, as an Arc expanding button group with no chrome of its own. The
 * action a plain click runs shows its label at rest; Peek is absent for a page Peek cannot show.
 */
export function LinkActions({ url, onOpened, className }: LinkActionsProps): ReactElement {
  const browser = useBrowserInfo();
  const target = useLinkTarget();
  const peek = canPeek(url);
  const items: ExpandingButtonGroupItem[] = [];
  if (peek) {
    items.push({
      id: 'peek',
      label: WEB.peek,
      icon: <PanelRight />,
      onSelect: () => {
        openWebView(url, { via: 'actions' });
        onOpened?.();
      },
    });
  }
  items.push(
    {
      id: 'browser',
      label: browser.name,
      icon: browser.icon === null ? <Compass /> : <img className={styles.appIcon} src={browser.icon} alt="" />,
      onSelect: () => {
        openInBrowser(url);
        onOpened?.();
      },
    },
    { id: 'copy', label: WEB.copy, doneLabel: WEB.copied, icon: <LinkIcon />, onSelect: () => writeClipboard(url) },
  );
  return (
    <div className={cn(styles.root, className)} onMouseDown={keepFocus}>
      <ExpandingButtonGroup
        className={styles.group}
        label={WEB.linkActions}
        size="sm"
        items={items}
        defaultExpanded={target === 'peek' && peek ? 'peek' : 'browser'}
      />
    </div>
  );
}
