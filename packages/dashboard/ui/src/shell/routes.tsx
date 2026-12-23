import {
  Boxes,
  Cpu,
  Globe,
  HardDrive,
  Image,
  LayoutDashboard,
  type LucideIcon,
  MessageCircle,
  MessagesSquare,
  ScanSearch,
  Settings as SettingsIcon,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import type { ComponentType } from 'react';

import Cache from '../pages/cache';
import Chat from '../pages/chat';
import CodingAgents from '../pages/coding-agents';
import Engine from '../pages/engine';
import Images from '../pages/images';
import Metrics from '../pages/metrics';
import Models from '../pages/models';
import Overview from '../pages/overview';
import PasswordBook from '../pages/password-book';
import Personal from '../pages/personal';
import Providers from '../pages/providers';
import SessionDetail from '../pages/session-detail';
import Sessions from '../pages/sessions';
import Settings from '../pages/settings';
import SystemOne from '../pages/system-one';

export type NavSection = 'top' | 'observe' | 'manage';

export interface AppRoute {
  id:
    | 'overview'
    | 'chat'
    | 'personal'
    | 'personal-routines'
    | 'personal-memory'
    | 'personal-activity'
    | 'images'
    | 'system-one'
    | 'sessions'
    | 'session-detail'
    | 'metrics'
    | 'engine'
    | 'cache'
    | 'models'
    | 'coding-agents'
    | 'providers'
    | 'settings'
    | 'password-book';
  path: string;
  label: string;
  /** Present on nav items only. */
  icon?: LucideIcon;
  section?: NavSection;
  /** Parent route id for detail pages; drives the breadcrumb and the active nav item. */
  parent?: AppRoute['id'];
  element: ComponentType;
  /** Routes with the same frame are one page: it stays mounted between them. */
  frame?: string;
  end?: boolean;
}

/** The one route table: routes, sidebar, breadcrumb, ⌘1…9 and the palette read it. Nav items keep this order. */
export const APP_ROUTES: readonly AppRoute[] = [
  { id: 'overview', path: '/', label: 'Overview', icon: LayoutDashboard, section: 'top', element: Overview, end: true },
  { id: 'chat', path: '/chat', label: 'Chat', icon: MessageCircle, section: 'top', element: Chat },
  {
    id: 'personal',
    path: '/personal',
    label: 'Personal',
    icon: Sparkles,
    section: 'top',
    element: Personal,
    frame: 'personal',
  },
  {
    id: 'personal-routines',
    path: '/personal/routines',
    label: 'Routines',
    parent: 'personal',
    element: Personal,
    frame: 'personal',
  },
  {
    id: 'personal-memory',
    path: '/personal/memory',
    label: 'Memory',
    parent: 'personal',
    element: Personal,
    frame: 'personal',
  },
  {
    id: 'personal-activity',
    path: '/personal/activity',
    label: 'Activity',
    parent: 'personal',
    element: Personal,
    frame: 'personal',
  },
  { id: 'images', path: '/images', label: 'Images', icon: Image, section: 'top', element: Images },
  { id: 'system-one', path: '/system-one', label: 'System One', icon: ScanSearch, section: 'top', element: SystemOne },
  { id: 'sessions', path: '/sessions', label: 'Sessions', icon: MessagesSquare, section: 'observe', element: Sessions },
  { id: 'session-detail', path: '/sessions/:id', label: 'Session', parent: 'sessions', element: SessionDetail },
  { id: 'metrics', path: '/metrics', label: 'Metrics', icon: TrendingUp, section: 'observe', element: Metrics },
  { id: 'engine', path: '/engine', label: 'Engine', icon: Cpu, section: 'observe', element: Engine },
  { id: 'cache', path: '/cache', label: 'Cache', icon: HardDrive, section: 'observe', element: Cache },
  { id: 'models', path: '/models', label: 'Models', icon: Boxes, section: 'manage', element: Models },
  // Hidden until it is feature complete: no icon, so no sidebar item, palette entry or key; the route stays.
  { id: 'coding-agents', path: '/coding-agents', label: 'Coding Agents', element: CodingAgents },
  { id: 'providers', path: '/providers', label: 'Web Search', icon: Globe, section: 'manage', element: Providers },
  { id: 'settings', path: '/settings', label: 'Settings', icon: SettingsIcon, section: 'manage', element: Settings },
  {
    id: 'password-book',
    path: '/settings/password-book',
    label: 'Password book',
    parent: 'settings',
    element: PasswordBook,
  },
];

export const NAV_SECTIONS: ReadonlyArray<{ id: NavSection; label: string | null }> = [
  { id: 'top', label: null },
  { id: 'observe', label: 'Observe' },
  { id: 'manage', label: 'Manage' },
];

export const NAV_ROUTES: readonly AppRoute[] = APP_ROUTES.filter((route) => route.icon !== undefined);
const OLD_NAV_ROUTES = NAV_ROUTES.filter((route) => route.id !== 'personal');

/** The sidebar items in table order; item n answers ⌘n. Personal stays away when the runtime has none. */
export function navRoutes(hasPersonal = true): readonly AppRoute[] {
  return hasPersonal ? NAV_ROUTES : OLD_NAV_ROUTES;
}

function segments(path: string): string[] {
  return path.split('/').filter((part) => part.length > 0);
}

function matches(route: AppRoute, pathname: string): boolean {
  const want = segments(route.path);
  const have = segments(pathname);
  if (want.length !== have.length) return false;
  return want.every((part, index) => part.startsWith(':') || part === have[index]);
}

/** The route whose path matches `pathname` exactly (a `:param` matches one segment), or undefined. */
export function routeForPath(pathname: string): AppRoute | undefined {
  return APP_ROUTES.find((route) => matches(route, pathname));
}

/** What the page at `pathname` stays mounted for: its frame, else the address itself. */
export function frameOf(pathname: string): string {
  return routeForPath(pathname)?.frame ?? pathname;
}

export function routeById(id: AppRoute['id']): AppRoute | undefined {
  return APP_ROUTES.find((route) => route.id === id);
}
