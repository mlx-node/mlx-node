import { PanelLeft, PanelRight, Search } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { ReactElement } from 'react';

import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { Breadcrumb, type BreadcrumbItem } from '../components/arc/breadcrumb/breadcrumb';
import { motionTokens } from '../components/arc/motion-tokens';
import { titleWhileCut } from '../lib/hover-title';
import { truncateMiddle } from '../lib/labels';
import { hasInsetTrafficLights, isMacPlatform } from '../lib/platform';
import { paneToggleTooltip, WEB } from '../lib/web-strings';
import { togglePane, useAgentDrivingConvs, useWebPaneHasTabs, useWebPaneShown } from '../lib/web-view';
import { useChatHost } from '../pages/chat/use-chat-host';
import { PEEK_TOGGLE_CLASS, PeekLiveDot } from './agent-bar';
import styles from './app-shell.module.css';
import type { Crumb } from './crumbs';
import { HostSwitcher } from './host-switcher';

const PARENT_CRUMB_CHARS = 24;

export interface TitleBarProps {
  crumbs: readonly Crumb[];
  /** Below 880 px the sidebar is always a rail: no toggle, and search shrinks to an icon. */
  narrow: boolean;
  rail: boolean;
  /** Reserve the left inset for macOS traffic lights and drag region; defaults to the host platform. */
  insetTrafficLights?: boolean;
  onToggleSidebar: () => void;
  onSearch: () => void;
}

export function breadcrumbItems(crumbs: readonly Crumb[]): BreadcrumbItem[] {
  return crumbs.map((crumb, index) => {
    const last = index === crumbs.length - 1;
    // The last crumb is cut by the width of the bar (app-shell.module.css), so it never wraps.
    const label = last ? crumb.label : truncateMiddle(crumb.label, PARENT_CRUMB_CHARS);
    return crumb.to === undefined || last ? { label } : { label, href: crumb.to };
  });
}

/** Mounted only while Peek is hidden and an agent tab drives, so TitleBar subscribes to chat host state only then. */
function AgentPeekDot({ convs }: { convs: readonly string[] }): ReactElement {
  const active = useChatHost().state?.active;
  const asking = convs.some((conv) => active?.some((item) => item.conversationId === conv && item.waiting) === true);
  return <PeekLiveDot view={asking ? 'asking' : 'driving'} />;
}

/**
 * Peek's show and hide, at the bar's far right while the pane has tabs. While the pane is hidden and the agent drives
 * or waits on one of its tabs, a pulsing dot sits on it.
 */
function PaneToggle(): ReactElement {
  const hasTabs = useWebPaneHasTabs();
  const shown = useWebPaneShown();
  const drivingConvs = useAgentDrivingConvs();
  const still = useStaticMotion();
  const fade = { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard };
  return (
    <AnimatePresence initial={false}>
      {hasTabs ? (
        <motion.span
          key="pane"
          className={styles.paneToggle}
          initial={still ? { opacity: 0 } : { opacity: 0, scale: 0.9 }}
          animate={{ opacity: 1, scale: 1, transition: still ? fade : motionTokens.spring.snappy }}
          exit={still ? { opacity: 0, transition: fade } : { opacity: 0, scale: 0.9, transition: fade }}
        >
          <span className={PEEK_TOGGLE_CLASS}>
            <IconButton
              className={styles.noDrag}
              label={WEB.pane.region}
              tooltip={paneToggleTooltip(shown, isMacPlatform())}
              aria-pressed={shown}
              icon={<PanelRight size={16} strokeWidth={1.75} aria-hidden />}
              onClick={togglePane}
            />
            {drivingConvs.length > 0 && !shown ? <AgentPeekDot convs={drivingConvs} /> : null}
          </span>
        </motion.span>
      ) : null}
    </AnimatePresence>
  );
}

/** Full-width 40 px bar: optional macOS traffic-light gap, sidebar toggle, breadcrumb, search, Peek's toggle. */
export function TitleBar({
  crumbs,
  narrow,
  rail,
  insetTrafficLights,
  onToggleSidebar,
  onSearch,
}: TitleBarProps): ReactElement {
  const insetLights = insetTrafficLights ?? hasInsetTrafficLights();
  return (
    <header data-titlebar="" data-inset-lights={insetLights ? '' : undefined} className={styles.titlebar}>
      {insetLights ? <div className={styles.lights} aria-hidden="true" /> : null}
      {narrow ? null : (
        <IconButton
          className={styles.noDrag}
          label={rail ? 'Expand sidebar' : 'Collapse sidebar'}
          icon={<PanelLeft size={16} strokeWidth={1.75} aria-hidden />}
          onClick={onToggleSidebar}
        />
      )}
      <div
        className={styles.crumbs}
        onPointerOver={(event) => {
          const node = event.target instanceof Element ? event.target.closest('li:last-child > span') : null;
          if (node !== null) titleWhileCut(node, node.getAttribute('data-label') ?? '');
        }}
      >
        <Breadcrumb ariaLabel="Location" items={breadcrumbItems(crumbs)} />
      </div>
      <HostSwitcher />
      {narrow ? (
        <IconButton
          className={styles.noDrag}
          label="Search"
          icon={<Search size={16} strokeWidth={1.75} aria-hidden />}
          onClick={onSearch}
        />
      ) : (
        <button type="button" className={styles.search} onClick={onSearch}>
          <Search size={14} strokeWidth={1.75} aria-hidden />
          <span className={styles.searchText}>Search or jump to…</span>
          <span className={styles.keys} aria-hidden="true">
            <kbd>{insetLights ? '⌘' : 'Ctrl'}</kbd>
            <kbd>K</kbd>
          </span>
        </button>
      )}
      <PaneToggle />
    </header>
  );
}
