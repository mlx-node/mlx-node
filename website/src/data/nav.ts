import { DOWNLOAD, RELEASE, REPO } from './links.ts';
import { packagesIn, type PackageRow } from './packages.ts';
import type { HeaderSection } from './routes.ts';

/**
 * The header's destinations (B2), as data. SiteTop turns the icon keys into icons and the mark keys into the feature
 * card's picture; scripts/check-site.mjs reads every href here, because a closed menu is not in the built HTML (J6). The
 * `.ts` extensions let plain node import this file.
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
  /** `mark` picks the card's picture in SiteTop: the app icon or the mlx-node mark. */
  feature?: { title: string; description: string; cta: string; href: string; mark: 'app' | 'engine' };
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
    label: 'Product',
    groups: [
      {
        title: 'Features',
        links: [
          {
            label: 'Chat and Work',
            description: 'A local model, or an agent in a folder',
            href: '/#chat-work',
            icon: 'chat',
          },
          {
            label: 'Control Panel',
            description: 'Speed, sessions, models and caches',
            href: '/#control-panel',
            icon: 'panel',
          },
          {
            label: 'iPhone app',
            description: 'Your own models, from your pocket',
            href: '/#iphone',
            icon: 'phone',
          },
          {
            label: 'Remote',
            description: 'Use your bigger computer from your laptop',
            href: '/#remote',
            icon: 'remote',
          },
          {
            label: 'Privacy',
            description: 'What stays on your device, and what leaves it',
            href: '/#privacy',
            icon: 'local',
          },
        ],
      },
      {
        title: 'Get started',
        links: [
          {
            label: 'Download',
            description: 'macOS, and two preview builds',
            href: '/#download',
            icon: 'download',
          },
          {
            label: 'Portato guide',
            description: 'Install, first run, permissions',
            href: '/docs/portato',
            icon: 'guide',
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
    feature: {
      title: 'Download for Mac',
      description: 'Apple Silicon, macOS 26.2 or newer.',
      cta: 'Open the latest release',
      href: RELEASE,
      mark: 'app',
    },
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
      mark: 'engine',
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
