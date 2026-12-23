// Served in place of the app's `shell/routes.tsx` (src/build/portato-swap.ts): the same exports, ids, paths, labels,
// icons and sections, but no page. The real table imports every page, so a mock of the sidebar would pull the
// whole app. scripts/check-portato-mock.mjs fails when the nav rows here and in the real table differ.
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
  icon?: LucideIcon;
  section?: NavSection;
  parent?: AppRoute['id'];
  element: ComponentType;
  frame?: string;
  end?: boolean;
}

const none: ComponentType = () => null;

export const APP_ROUTES: readonly AppRoute[] = [
  { id: 'overview', path: '/', label: 'Overview', icon: LayoutDashboard, section: 'top', element: none, end: true },
  { id: 'chat', path: '/chat', label: 'Chat', icon: MessageCircle, section: 'top', element: none },
  {
    id: 'personal',
    path: '/personal',
    label: 'Personal',
    icon: Sparkles,
    section: 'top',
    element: none,
    frame: 'personal',
  },
  {
    id: 'personal-routines',
    path: '/personal/routines',
    label: 'Routines',
    parent: 'personal',
    element: none,
    frame: 'personal',
  },
  {
    id: 'personal-memory',
    path: '/personal/memory',
    label: 'Memory',
    parent: 'personal',
    element: none,
    frame: 'personal',
  },
  {
    id: 'personal-activity',
    path: '/personal/activity',
    label: 'Activity',
    parent: 'personal',
    element: none,
    frame: 'personal',
  },
  { id: 'images', path: '/images', label: 'Images', icon: Image, section: 'top', element: none },
  { id: 'system-one', path: '/system-one', label: 'System One', icon: ScanSearch, section: 'top', element: none },
  { id: 'sessions', path: '/sessions', label: 'Sessions', icon: MessagesSquare, section: 'observe', element: none },
  { id: 'session-detail', path: '/sessions/:id', label: 'Session', parent: 'sessions', element: none },
  { id: 'metrics', path: '/metrics', label: 'Metrics', icon: TrendingUp, section: 'observe', element: none },
  { id: 'engine', path: '/engine', label: 'Engine', icon: Cpu, section: 'observe', element: none },
  { id: 'cache', path: '/cache', label: 'Cache', icon: HardDrive, section: 'observe', element: none },
  { id: 'models', path: '/models', label: 'Models', icon: Boxes, section: 'manage', element: none },
  { id: 'coding-agents', path: '/coding-agents', label: 'Coding Agents', element: none },
  { id: 'providers', path: '/providers', label: 'Web Search', icon: Globe, section: 'manage', element: none },
  { id: 'settings', path: '/settings', label: 'Settings', icon: SettingsIcon, section: 'manage', element: none },
  { id: 'password-book', path: '/settings/password-book', label: 'Password book', parent: 'settings', element: none },
];

export const NAV_SECTIONS: ReadonlyArray<{ id: NavSection; label: string | null }> = [
  { id: 'top', label: null },
  { id: 'observe', label: 'Observe' },
  { id: 'manage', label: 'Manage' },
];

export const NAV_ROUTES: readonly AppRoute[] = APP_ROUTES.filter((route) => route.icon !== undefined);

/** The pictures show an app that has every page. */
export function navRoutes(): readonly AppRoute[] {
  return NAV_ROUTES;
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

export function routeForPath(pathname: string): AppRoute | undefined {
  return APP_ROUTES.find((route) => matches(route, pathname));
}

export function routeById(id: AppRoute['id']): AppRoute | undefined {
  return APP_ROUTES.find((route) => route.id === id);
}
