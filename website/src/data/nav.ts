import { DOWNLOAD, REPO } from './links.ts';
import { packagesIn, type PackageRow } from './packages.ts';
import type { HeaderSection } from './routes.ts';

/**
 * The header's destinations (B2), as data. SiteTop turns the icon keys into icons; scripts/check-site.mjs reads every
 * href here, because a closed menu is not in the built HTML (J6). The `.ts` extensions let plain node import this file.
 */
export interface NavLink {
  label: string;
  description: string;
  href: string;
  /** A key of the icon table in SiteTop: a package's short name or one of the app keys. */
  icon: string;
}

export interface NavMenu {
  value: HeaderSection;
  label: string;
  groups: { title: string; links: NavLink[] }[];
  /** SiteTop draws the mlx-node mark on the card. */
  feature?: { title: string; description: string; cta: string; href: string };
}

export interface NavPage {
  value: HeaderSection;
  label: string;
  href: string;
}

const packageLink = (row: PackageRow): NavLink => ({
  label: row.name,
  description: row.menu,
  href: row.docs,
  icon: row.short,
});

export const navItems: (NavMenu | NavPage)[] = [
  {
    value: 'product',
    label: 'Apps',
    // Short descriptions: the three groups stand in one row from 768 px.
    groups: [
      {
        title: 'Portato',
        links: [
          {
            label: 'Chat and Work',
            description: 'Answers, and work in a folder',
            href: '/#chat-work',
            icon: 'chat',
          },
          {
            label: 'iPhone app',
            description: 'Your models, from your pocket',
            href: '/#iphone',
            icon: 'phone',
          },
          {
            label: 'Control Panel',
            description: 'Speed, sessions and caches',
            href: '/#control-panel',
            icon: 'panel',
          },
          {
            label: 'Remote',
            description: 'Use your bigger computer',
            href: '/#remote',
            icon: 'remote',
          },
        ],
      },
      {
        title: 'Legato',
        links: [
          {
            label: 'What it does',
            description: 'Fix, rewrite and translate',
            href: '/legato',
            icon: 'legato',
          },
          {
            label: 'On the Mac',
            description: 'A bar beside your selection',
            href: '/legato#mac',
            icon: 'desk',
          },
          {
            label: 'On the iPhone',
            description: 'It checks as you type',
            href: '/legato#iphone',
            icon: 'keyboard',
          },
          {
            label: 'Computer or key',
            description: 'Pick the model that answers',
            href: '/legato#model',
            icon: 'key',
          },
        ],
      },
      {
        title: 'Get started',
        links: [
          {
            label: 'Download',
            description: 'Every app, for each device',
            href: '/#download',
            icon: 'download',
          },
          {
            label: 'Portato guide',
            description: 'Install and first run',
            href: '/docs/portato',
            icon: 'guide',
          },
          {
            label: 'Privacy',
            description: 'What stays, and what leaves',
            href: '/#privacy',
            icon: 'local',
          },
          {
            label: 'Changelog',
            description: 'What changed in each release',
            href: '/changelog',
            icon: 'changelog',
          },
        ],
      },
    ],
  },
  {
    value: 'libraries',
    label: 'Libraries',
    groups: [
      { title: 'Run models', links: packagesIn('run').map(packageLink) },
      { title: 'More jobs', links: packagesIn('more').map(packageLink) },
    ],
    feature: {
      title: 'mlx-node',
      description: 'The open source engine inside Portato. Use it from the terminal, over HTTP or from TypeScript.',
      cta: 'Read the quickstart',
      href: '/docs',
    },
  },
  { value: 'docs', label: 'Docs', href: '/docs/portato' },
  { value: 'models', label: 'Models', href: '/docs/models' },
  { value: 'performance', label: 'Performance', href: '/docs/performance' },
];

export const navActions = [
  { label: 'GitHub', href: REPO },
  { label: 'Download', href: DOWNLOAD, variant: 'primary' as const },
];

/** Every destination of the header: menu links, feature cards, top-level pages and actions. */
export function navHrefs(): { label: string; href: string }[] {
  const out: { label: string; href: string }[] = [];
  for (const item of navItems) {
    if ('href' in item) out.push({ label: item.label, href: item.href });
    else {
      for (const group of item.groups) for (const link of group.links) out.push({ label: link.label, href: link.href });
      if (item.feature) out.push({ label: item.feature.cta, href: item.feature.href });
    }
  }
  for (const action of navActions) out.push({ label: action.label, href: action.href });
  return out;
}
