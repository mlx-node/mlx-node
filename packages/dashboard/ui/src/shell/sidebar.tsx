import { ArrowDown } from 'lucide-react';
import { LayoutGroup, motion } from 'motion/react';
import { type ReactElement, type ReactNode, useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';

import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { CHAT, fill } from '../lib/chat-strings';
import { IMAGES } from '../lib/images/strings';
import { PERSONAL } from '../lib/personal/personal-strings';
import { chatEntryPath, useChatHost } from '../pages/chat/use-chat-host';
import { type AppRoute, NAV_SECTIONS, navRoutes } from './routes';
import styles from './sidebar.module.css';
import { StatusFooter } from './status-footer';
import { UpdateNotice } from './update-notice';
import type { ShellStatus } from './use-shell-status';

export interface SidebarProps {
  status: ShellStatus;
  rail: boolean;
}

interface Badge {
  node: ReactNode;
  /** Tooltip addition in the rail. */
  text: string;
  tone: 'accent' | 'success' | 'warning';
}

function badgeFor(route: AppRoute, status: ShellStatus): Badge | null {
  if (route.id === 'chat' && status.chat !== null) {
    const { waiting, running } = status.chat;
    if (waiting > 0) {
      const label = fill(CHAT.badgeWaiting, { n: waiting });
      return { node: <LiveDot tone="warning" pulse size={6} label={label} />, text: label, tone: 'warning' };
    }
    if (running > 0) {
      const label = fill(CHAT.badgeRunning, { n: running });
      return { node: <LiveDot tone="success" pulse size={6} label={label} />, text: label, tone: 'success' };
    }
  }
  if (route.id === 'personal' && status.personal !== undefined && status.personal !== null) {
    const { needs, unread } = status.personal;
    if (needs > 0) {
      const label = needs === 1 ? PERSONAL.badge.needOne : fill(PERSONAL.badge.needs, { n: needs });
      return {
        node: (
          <span className={styles.count} data-needs="">
            <span aria-hidden="true">{needs}</span>
            <span className={styles.srOnly}>{label}</span>
          </span>
        ),
        text: label,
        tone: 'accent',
      };
    }
    if (unread > 0) {
      const label = unread === 1 ? PERSONAL.badge.unreadOne : fill(PERSONAL.badge.unread, { n: unread });
      return { node: <LiveDot tone="accent" size={6} label={label} />, text: label, tone: 'accent' };
    }
  }
  if (route.id === 'images' && status.image !== undefined && status.image !== null) {
    const label = IMAGES.run.badge;
    return { node: <LiveDot tone="success" pulse size={6} label={label} />, text: label, tone: 'success' };
  }
  if (route.id === 'models' && status.runningDownloads !== null && status.runningDownloads > 0) {
    const count = status.runningDownloads;
    return {
      node: (
        <span className={styles.count}>
          {count}
          <ArrowDown size={12} strokeWidth={1.75} aria-hidden />
        </span>
      ),
      text: `${count} ${count === 1 ? 'download' : 'downloads'} running`,
      tone: 'accent',
    };
  }
  if (route.id === 'engine' && status.primary !== null && status.primary.inFlight > 0) {
    const label = `${status.primary.inFlight} active`;
    return { node: <LiveDot tone="success" pulse size={6} label={label} />, text: label, tone: 'success' };
  }
  return null;
}

function NavItem({
  route,
  to,
  badge,
  rail,
}: {
  route: AppRoute;
  to: string;
  badge: Badge | null;
  rail: boolean;
}): ReactElement {
  const still = useStaticMotion();
  const Icon = route.icon;
  const link = (
    <NavLink to={to} end={route.end} className={styles.item}>
      {({ isActive }) => (
        <>
          {isActive ? (
            still ? (
              <span className={styles.highlight} aria-hidden="true" />
            ) : (
              <motion.span
                // A mode switch remounts the link (the rail wraps it in a Tooltip): one id per mode keeps the
                // highlight from gliding there from the old row position.
                layoutId={rail ? 'nav-active-rail' : 'nav-active'}
                className={styles.highlight}
                transition={motionX.spring.glide}
                aria-hidden="true"
              />
            )
          ) : null}
          <span className={styles.icon} aria-hidden="true">
            {Icon === undefined ? null : <Icon size={16} strokeWidth={1.75} />}
            {badge !== null && rail ? <span className={styles.badgeDot} data-tone={badge.tone} /> : null}
          </span>
          <span className={styles.label}>{route.label}</span>
          {badge !== null && !rail ? <span className={styles.badge}>{badge.node}</span> : null}
        </>
      )}
    </NavLink>
  );
  if (!rail) return <li className={styles.row}>{link}</li>;
  const tip = badge === null ? route.label : `${route.label} · ${badge.text}`;
  return (
    <li className={styles.row}>
      <Tooltip content={tip} side="right">
        {link}
      </Tooltip>
    </li>
  );
}

/** Nav items in three sections, then the live status footer. */
export function Sidebar({ status, rail }: SidebarProps): ReactElement {
  const chatTo = chatEntryPath(useChatHost(), useLocation().pathname);
  const shownRoutes = navRoutes(status.personal?.isMissing !== true);
  // Labels fade only after a mode switch, never on the first paint.
  const [shownRail, setShownRail] = useState(rail);
  const [switched, setSwitched] = useState(false);
  if (shownRail !== rail) {
    setShownRail(rail);
    setSwitched(true);
  }
  return (
    <aside
      data-nav=""
      aria-label="Sidebar"
      className={styles.root}
      data-mode={rail ? 'rail' : 'expanded'}
      data-switched={switched ? '' : undefined}
    >
      <div className={styles.scroll}>
        <nav aria-label="Sections" className={styles.nav}>
          <LayoutGroup id="sidebar">
            {NAV_SECTIONS.map((section) => {
              const routes = shownRoutes.filter((route) => route.section === section.id);
              if (routes.length === 0) return null;
              return (
                <div key={section.id} className={styles.section}>
                  {section.label === null ? null : (
                    <p className={styles.sectionLabel}>
                      <span className={styles.sectionText}>{section.label}</span>
                    </p>
                  )}
                  <ul className={styles.list}>
                    {routes.map((route) => (
                      <NavItem
                        key={route.id}
                        route={route}
                        to={route.id === 'chat' ? chatTo : route.path}
                        badge={badgeFor(route, status)}
                        rail={rail}
                      />
                    ))}
                  </ul>
                </div>
              );
            })}
          </LayoutGroup>
        </nav>
      </div>
      <div className={styles.update} data-mode={rail ? 'rail' : 'expanded'}>
        <UpdateNotice rail={rail} activity={status.chat} />
      </div>
      <StatusFooter status={status} rail={rail} />
    </aside>
  );
}
