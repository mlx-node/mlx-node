import {
  Bell,
  Blocks,
  Box,
  CodeXml,
  Download,
  Image,
  Brain,
  History,
  ImagePlus,
  ListChecks,
  type LucideIcon,
  MessageCircle,
  MessageCirclePlus,
  MessageSquare,
  Monitor,
  Moon,
  PaletteIcon,
  PanelLeft,
  Pencil,
  Radio,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Scale,
  SlidersHorizontal,
  SquareTerminal,
  Sun,
  Type,
} from 'lucide-react';
import { createElement, type ReactNode, useEffect, useSyncExternalStore } from 'react';

import type { CommandItem } from '../components/arc/command-palette/command-palette';
import { CHAT } from '../lib/chat-strings';
import { chatTitle } from '../lib/chat-turns';
import type { ChatHostState, ConversationRow } from '../lib/chat-types';
import { FONTS } from '../lib/fonts-strings';
import { formatBytes, formatRelativeTime } from '../lib/format';
import { familiesOf } from '../lib/images/families';
import { IMAGES } from '../lib/images/strings';
import type { ImageRecord } from '../lib/images/types';
import { IMESSAGE } from '../lib/imessage-strings';
import { IMESSAGE_SETTINGS_PATH } from '../lib/imessage-view';
import { INTEGRATIONS } from '../lib/integrations-strings';
import { LICENSES } from '../lib/licenses-strings';
import { parseModelDisplay } from '../lib/model-display';
import { tildePath } from '../lib/paths';
import { folderName } from '../lib/permission-text';
import { SETTINGS_PERSONAL } from '../lib/personal/personal-settings-strings';
import { PERSONAL } from '../lib/personal/personal-strings';
import { isoMs, sessionTitle } from '../lib/sessions';
import { SETTINGS } from '../lib/settings-strings';
import type { LocalModel, SessionRow } from '../lib/types';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { pinOpenWorkFolder } from '../pages/chat/drafts';
import { composerRequestCell } from '../pages/images/draft';
import type { ThemePreference } from '../theme/theme';
import { navRoutes } from './routes';

const glyph = (icon: LucideIcon): ReactNode => createElement(icon, { size: 16, strokeWidth: 1.75 });

const THEME_ICONS: Record<ThemePreference, LucideIcon> = { system: Monitor, light: Sun, dark: Moon };

export interface AppCommand extends CommandItem {
  run(): void | Promise<void>;
}

const registered = new Map<symbol, readonly AppCommand[]>();
let pageCommands: readonly AppCommand[] = [];
const listeners = new Set<() => void>();

function publish(): void {
  pageCommands = [...registered.values()].flat();
  for (const listener of listeners) listener();
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

function snapshot(): readonly AppCommand[] {
  return pageCommands;
}

/** A page registers its own commands while it is mounted. */
export function useCommands(commands: readonly AppCommand[]): void {
  useEffect(() => {
    const token = Symbol('page-commands');
    registered.set(token, commands);
    publish();
    return () => {
      registered.delete(token);
      publish();
    };
  }, [commands]);
}

/** Every command the mounted pages registered, in mount order. */
export function usePageCommands(): readonly AppCommand[] {
  return useSyncExternalStore(subscribe, snapshot, snapshot);
}

export interface GlobalCommandDeps {
  navigate: (to: string) => void;
  /** This device mid-sentence, for the Remote settings line. */
  device: string;
  /** Where Go to Chat leads; absent: the Chat start. */
  chatPath?: () => string;
  /** False when the runtime has no Personal. Default true. */
  hasPersonal?: boolean;
  refresh(): void | Promise<void>;
  /** Absent while the window is too narrow for an expanded sidebar. */
  toggleSidebar?: () => void;
  theme: ThemePreference;
  setTheme: (preference: ThemePreference) => void;
  resetColors: () => void;
  resetFonts: () => void;
  /** Opens the What's new window on the running version's notes. */
  openWhatsNew: () => void;
}

const THEMES: ReadonlyArray<{ value: ThemePreference; label: string }> = [
  { value: 'system', label: 'System' },
  { value: 'light', label: 'Light' },
  { value: 'dark', label: 'Dark' },
];

/** The shell's own groups: Go to and Actions. */
export function globalCommands(deps: GlobalCommandDeps): AppCommand[] {
  const hasPersonal = deps.hasPersonal !== false;
  const goTo: AppCommand[] = navRoutes(hasPersonal).map((route, index) => ({
    id: `go:${route.id}`,
    label: route.label,
    group: 'Go to',
    keywords: [
      ...(route.section === undefined || route.section === 'top' ? [] : [route.section]),
      ...(route.id === 'personal' ? PERSONAL.goTo.personal : []),
      ...(route.id === 'system-one' ? ['clairic', 'clef', 'extract', 'forecast', 'decide'] : []),
    ],
    shortcut: route.id === 'settings' ? '⌘ ,' : index < 9 ? `⌘ ${index + 1}` : undefined,
    icon: route.icon === undefined ? undefined : glyph(route.icon),
    run: () => deps.navigate(route.id === 'chat' && deps.chatPath !== undefined ? deps.chatPath() : route.path),
  }));
  if (hasPersonal) {
    const parts = [
      { id: 'routines', words: PERSONAL.goTo.routines, icon: ListChecks },
      { id: 'memory', words: PERSONAL.goTo.memory, icon: Brain },
      { id: 'activity', words: PERSONAL.goTo.activity, icon: History },
    ] as const;
    for (const { id, words, icon } of parts) {
      goTo.push({
        id: `go:personal-${id}`,
        label: words.label,
        description: words.description,
        group: 'Go to',
        keywords: ['personal', ...words.keywords],
        icon: glyph(icon),
        run: () => deps.navigate(`/personal/${id}`),
      });
    }
  }
  goTo.push({
    id: 'go:welcome',
    label: 'Choose a model',
    description: 'First-run setup',
    group: 'Go to',
    keywords: ['onboarding', 'welcome', 'download'],
    icon: glyph(Download),
    run: () => deps.navigate('/welcome'),
  });
  goTo.push({
    id: 'go:fonts',
    label: FONTS.goTo.label,
    description: FONTS.goTo.description,
    group: 'Go to',
    keywords: [...FONTS.goTo.keywords],
    icon: glyph(Type),
    run: () => deps.navigate('/settings'),
  });
  if (hasPersonal) {
    goTo.push({
      id: 'go:personal-settings',
      label: SETTINGS_PERSONAL.goTo.label,
      description: SETTINGS_PERSONAL.goTo.description,
      group: 'Go to',
      keywords: ['personal', ...SETTINGS_PERSONAL.goTo.keywords],
      icon: glyph(SlidersHorizontal),
      run: () => deps.navigate('/settings?section=personal'),
    });
  }
  goTo.push({
    id: 'go:notification-settings',
    label: SETTINGS.goToNotifications.label,
    description: SETTINGS.goToNotifications.description,
    group: 'Go to',
    keywords: [...SETTINGS.goToNotifications.keywords],
    icon: glyph(Bell),
    run: () => deps.navigate('/settings?section=notifications'),
  });
  goTo.push({
    id: 'go:coding-settings',
    label: SETTINGS.goToCoding.label,
    description: SETTINGS.goToCoding.description,
    group: 'Go to',
    keywords: [...SETTINGS.goToCoding.keywords],
    icon: glyph(CodeXml),
    run: () => deps.navigate('/settings?section=coding'),
  });
  goTo.push({
    id: 'go:integrations-settings',
    label: INTEGRATIONS.goTo.label,
    description: INTEGRATIONS.goTo.description,
    group: 'Go to',
    keywords: [...INTEGRATIONS.goTo.keywords],
    icon: glyph(Blocks),
    run: () => deps.navigate('/settings?section=integrations'),
  });
  goTo.push({
    id: 'imessage:settings',
    label: IMESSAGE.settings,
    description: IMESSAGE.settingsNote,
    group: 'Go to',
    keywords: ['imessage', 'messages', 'sms', 'text', 'permissions', 'remote control', 'integrations'],
    icon: glyph(MessageCircle),
    run: () => deps.navigate(IMESSAGE_SETTINGS_PATH),
  });
  goTo.push({
    id: 'go:remote-settings',
    label: SETTINGS.goToRemote.label,
    description: SETTINGS.goToRemote.description(deps.device),
    group: 'Go to',
    keywords: [...SETTINGS.goToRemote.keywords],
    icon: glyph(Radio),
    run: () => deps.navigate('/settings?section=remote'),
  });
  goTo.push({
    id: 'go:licenses',
    label: LICENSES.goTo.label,
    description: LICENSES.goTo.description,
    group: 'Go to',
    keywords: [...LICENSES.goTo.keywords],
    icon: glyph(Scale),
    run: () => deps.navigate('/settings?section=licenses'),
  });
  const actions: AppCommand[] = [
    {
      id: 'act:new-chat',
      label: CHAT.newChat,
      group: 'Actions',
      keywords: ['chat', 'conversation'],
      icon: glyph(MessageCirclePlus),
      shortcut: '⌘ ⇧ O',
      run: () => deps.navigate('/chat?mode=chat'),
    },
    {
      id: 'act:new-work',
      label: CHAT.newWork,
      group: 'Actions',
      keywords: ['work', 'agent', 'folder'],
      icon: glyph(SquareTerminal),
      run: () => {
        pinOpenWorkFolder();
        deps.navigate('/chat?mode=work');
      },
    },
    {
      id: 'act:new-picture',
      label: IMAGES.palette.newPicture,
      group: 'Actions',
      keywords: ['image', 'draw', 'generate', 'make'],
      icon: glyph(ImagePlus),
      run: () => {
        composerRequestCell.set('focus');
        deps.navigate('/images');
      },
    },
    {
      id: 'act:change-picture',
      label: IMAGES.palette.changePicture,
      group: 'Actions',
      keywords: ['image', 'edit', 'photo'],
      icon: glyph(Pencil),
      run: () => {
        composerRequestCell.set('pick');
        deps.navigate('/images');
      },
    },
    {
      id: 'act:refresh',
      label: 'Refresh data',
      description: 'Read new traces now',
      group: 'Actions',
      keywords: ['reload', 'ingest'],
      icon: glyph(RefreshCw),
      run: () => deps.refresh(),
    },
  ];
  if (deps.toggleSidebar !== undefined) {
    const toggle = deps.toggleSidebar;
    actions.push({
      id: 'act:sidebar',
      label: 'Toggle sidebar',
      group: 'Actions',
      keywords: ['collapse', 'rail'],
      icon: glyph(PanelLeft),
      shortcut: '⌘ B',
      run: () => toggle(),
    });
  }
  for (const theme of THEMES) {
    actions.push({
      id: `act:theme:${theme.value}`,
      label: `Theme: ${theme.label}`,
      description: deps.theme === theme.value ? 'Current' : undefined,
      group: 'Actions',
      keywords: ['appearance', 'dark mode'],
      icon: glyph(THEME_ICONS[theme.value]),
      run: () => deps.setTheme(theme.value),
    });
  }
  actions.push({
    id: 'act:reset-colors',
    label: 'Reset model colors',
    description: 'Reassign chart colors from scratch',
    group: 'Actions',
    keywords: ['palette'],
    icon: glyph(PaletteIcon),
    run: () => deps.resetColors(),
  });
  actions.push({
    id: 'act:reset-fonts',
    label: FONTS.resetAction.label,
    description: FONTS.resetAction.description,
    group: 'Actions',
    keywords: [...FONTS.resetAction.keywords],
    icon: glyph(RotateCcw),
    run: () => deps.resetFonts(),
  });
  actions.push({
    id: 'act:whats-new',
    label: WHATS_NEW.command.label,
    description: WHATS_NEW.command.description,
    group: 'Actions',
    keywords: [...WHATS_NEW.command.keywords],
    icon: glyph(Sparkles),
    run: () => deps.openWhatsNew(),
  });
  return [...goTo, ...actions];
}

export function modelCommands(models: readonly LocalModel[], navigate: (to: string) => void): AppCommand[] {
  return models.map((model) => {
    const displayName = parseModelDisplay(model.name).name;
    return {
      id: `model:${model.name}`,
      label: displayName,
      description: [model.modelType, model.quant ?? 'full precision', formatBytes(model.sizeBytes)].join(' · '),
      group: 'Models',
      icon: glyph(Box),
      keywords: [displayName !== model.name ? model.name : '', model.modelType, model.quant ?? ''].filter(
        (word) => word.length > 0,
      ),
      run: () => navigate(`/models?focus=${encodeURIComponent(model.name)}`),
    };
  });
}

/** A folder as a command names it: its own name, or `~` for the home folder. */
function commandFolder(path: string, home: string | null): string {
  return tildePath(path, home) === '~' ? '~' : folderName(path);
}

export function sessionCommands(
  sessions: readonly SessionRow[],
  navigate: (to: string) => void,
  home: string | null,
): AppCommand[] {
  return sessions.map((session) => {
    const when = formatRelativeTime(isoMs(session.lastActiveAt));
    const description = `${commandFolder(session.cwd, home)} · ${when}`;
    return {
      id: `session:${session.id}`,
      label: sessionTitle(session),
      description: session.live ? `${description} · live` : description,
      group: 'Sessions',
      icon: glyph(MessageSquare),
      keywords: [session.cwd, session.branch ?? '', session.model ?? ''].filter((word) => word.length > 0),
      run: () => navigate(`/sessions/${encodeURIComponent(session.id)}`),
    };
  });
}

/** The pictures of the Images page, newest first: the prompt is the name. */
export function pictureCommands(images: readonly ImageRecord[], navigate: (to: string) => void): AppCommand[] {
  return familiesOf(images)
    .slice(0, 50)
    .map(({ id, versions, newest }) => {
      const first = versions.find((record) => record.prompt !== '');
      return {
        id: `picture:${id}`,
        label: first?.prompt ?? IMAGES.tile.untitled,
        description: formatRelativeTime(newest.createdAt),
        group: IMAGES.palette.group,
        icon: glyph(Image),
        keywords: ['picture', ...versions.map((record) => record.prompt).filter((text) => text !== '')],
        run: () => navigate(`/images?picture=${encodeURIComponent(newest.id)}`),
      };
    });
}

/** The newest 20 conversations of both modes, by `updatedAt`, each with its mode, folder, age and live state. */
export function conversationCommands(
  rows: readonly ConversationRow[],
  active: ChatHostState['active'],
  navigate: (to: string) => void,
  home: string | null,
): AppCommand[] {
  return [...rows]
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, 20)
    .map((row) => {
      const parts: string[] = [row.mode === 'work' ? CHAT.modeWork : CHAT.modeChat];
      if (row.mode === 'work' && row.noFolder === true) parts.push(CHAT.folderNone);
      else if (row.mode === 'work' && row.cwd !== null) parts.push(commandFolder(row.cwd, home));
      parts.push(formatRelativeTime(row.updatedAt));
      const live = active.find((entry) => entry.conversationId === row.id);
      if (live?.waiting === true) parts.push(CHAT.waiting.toLowerCase());
      else if (live !== undefined && (live.busy || live.background || live.tasks > 0)) {
        parts.push(CHAT.running.toLowerCase());
      }
      return {
        id: `conversation:${row.id}`,
        label: chatTitle(row.title, row.mode),
        description: parts.join(' · '),
        group: CHAT.commands.conversations,
        icon: glyph(row.mode === 'work' ? SquareTerminal : MessageCircle),
        keywords: [row.mode, row.cwd ?? '', row.modelId].filter((word) => word.length > 0),
        run: () => navigate(`/chat?c=${encodeURIComponent(row.id)}`),
      };
    });
}
