import { MlxMark } from '@/brand/MlxMark';
import { SiteFooter, type SiteFooterColumn } from '@/components/arc/blocks/site-footer/site-footer';
import { ThemeSwitch, type Theme } from '@/components/arc/theme-switch/theme-switch';
import { CONTRIBUTING, DOWNLOAD, ISSUES, LICENSE, NPM_ORG, RELEASES, REPO } from '@/data/links';
import { packagesIn } from '@/data/packages';
import { useSyncExternalStore } from 'react';

const pkg = (group: 'run' | 'more') => packagesIn(group).map((row) => ({ label: row.name, href: row.docs }));

/** Every link of the header menus is here too, as static HTML, because a closed menu is not in the page (B3). */
const COLUMNS: SiteFooterColumn[] = [
  {
    title: 'Portato',
    links: [
      { label: 'The app', href: '/portato' },
      { label: 'Download', href: DOWNLOAD },
      { label: 'Guide', href: '/docs/portato' },
      { label: 'Changelog', href: '/changelog' },
    ],
  },
  { title: 'Run models', links: pkg('run') },
  { title: 'More jobs', links: pkg('more') },
  {
    title: 'Reference',
    links: [
      { label: 'Quickstart', href: '/docs' },
      { label: 'Models', href: '/docs/models' },
      { label: 'Platforms', href: '/docs/platforms' },
      { label: 'Speed and memory', href: '/docs/performance' },
    ],
  },
  {
    title: 'Project',
    links: [
      { label: 'npm', href: NPM_ORG },
      { label: 'Releases', href: RELEASES },
      { label: 'Issues', href: ISSUES },
      { label: 'Contributing', href: CONTRIBUTING },
    ],
  },
];

/**
 * The project's own code is MIT. The notices file (written by the build) holds the license of every third-party package
 * and font the site ships, and names the Arc Pro files.
 */
const LEGAL = [
  { label: 'MIT license for our own code', href: LICENSE, external: true },
  { label: 'Third-party notices', href: '/third-party-notices.txt' },
  { label: 'Privacy policy', href: '/privacy' },
  { label: 'Terms of service', href: '/terms' },
];

/** GitHub is the social link beside these, so it is not repeated here or in the Project column. */
const MINIMAL_LINKS = [
  { label: 'Portato', href: '/portato' },
  { label: 'Changelog', href: '/changelog' },
  { label: 'Quickstart', href: '/docs' },
  { label: 'npm', href: NPM_ORG },
  { label: 'Releases', href: RELEASES },
  ...LEGAL,
];

const subscribe = (onChange: () => void) => {
  const observer = new MutationObserver(onChange);
  observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  return () => observer.disconnect();
};
const readTheme = (): Theme => (document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light');
const serverTheme = (): Theme => 'light';

function applyTheme(next: Theme) {
  const set = () => {
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem('theme', next);
    } catch {
      // Storage can be blocked; the choice then lasts until the page closes.
    }
  };
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (typeof document.startViewTransition === 'function' && !reduced) document.startViewTransition(set);
  else set();
}

/**
 * The footer of every page, and under it the theme switch: neither Arc block has a slot for a control. Both sit in the
 * page's column (style.css); `wide` gives them the docs column instead.
 */
export default function SiteBottom({ variant, wide = false }: { variant: 'columns' | 'minimal'; wide?: boolean }) {
  const theme = useSyncExternalStore(subscribe, readTheme, serverTheme);
  return (
    <div className="site-bottom" data-wide={wide || undefined}>
      <SiteFooter
        variant={variant}
        brand={{
          name: 'mlx-node',
          href: '/',
          // The same lockup as the header: the mark, then the name link, which carries the name (the mark is hidden).
          mark: <MlxMark height={22} />,
        }}
        tagline="Portato, and the engine and libraries behind it."
        columns={COLUMNS}
        links={MINIMAL_LINKS}
        legal={LEGAL}
        socials={[{ label: 'GitHub', href: REPO, external: true }]}
        newsletter={null}
        status={null}
        year={__YEAR__}
      />
      <div className="theme-row">
        <ThemeSwitch theme={theme} variant="rise" onThemeChange={applyTheme} />
      </div>
    </div>
  );
}
