import { SiteFooter, type SiteFooterColumn } from '@/components/arc/blocks/site-footer/site-footer';
import { ThemeSwitch, type Theme } from '@/components/arc/theme-switch/theme-switch';
import { CONTRIBUTING, ISSUES, LICENSE, NPM_ORG, RELEASES, REPO } from '@/data/links';
import { packagesIn } from '@/data/packages';
import { IslandIds } from '@/ui/IslandIds';
import { useSyncExternalStore } from 'react';

const pkg = (group: 'run' | 'more') => packagesIn(group).map((row) => ({ label: row.name, href: row.docs }));

const NAME = 'Portato';
const TAGLINE = 'Local models on your own device.';
const ICON = <img src="/portato-icon.png" width={22} height={22} alt="" />;

/** Every link of the header menus is here too, as static HTML, because a closed menu is not in the page (B3). */
const COLUMNS: SiteFooterColumn[] = [
  {
    title: 'Portato',
    group: 'Apps',
    links: [
      { label: 'Chat and Work', href: '/#chat-work' },
      { label: 'iPhone app', href: '/#iphone' },
      { label: 'Control Panel', href: '/#control-panel' },
      { label: 'Remote', href: '/#remote' },
      { label: 'Download', href: '/#download' },
      { label: 'Guide', href: '/docs/portato' },
      { label: 'Privacy', href: '/#privacy' },
      { label: 'Changelog', href: '/changelog' },
    ],
  },
  {
    title: 'Legato',
    group: 'Apps',
    links: [
      { label: 'What it does', href: '/legato' },
      { label: 'On the Mac', href: '/legato#mac' },
      { label: 'On the iPhone', href: '/legato#iphone' },
      { label: 'Computer or key', href: '/legato#model' },
    ],
  },
  { title: 'Run models', group: 'Libraries', links: pkg('run') },
  { title: 'More jobs', group: 'Libraries', links: pkg('more') },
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

const GITHUB = { label: 'GitHub', href: REPO, external: true };

/** GitHub is the social link beside these, so it is not repeated here or in the Project column. */
const MINIMAL_LINKS = [
  { label: 'Portato guide', href: '/docs/portato' },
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
 * The footer of every page: Arc's site-footer with the theme switch under it, as that block has no slot for a control.
 * It sits in the page's column (style.css), and `wide` gives it the docs column instead.
 */
export default function SiteBottom({ variant, wide = false }: { variant: 'columns' | 'minimal'; wide?: boolean }) {
  const theme = useSyncExternalStore(subscribe, readTheme, serverTheme);
  const switcher = <ThemeSwitch theme={theme} variant="rise" onThemeChange={applyTheme} />;
  return (
    <IslandIds name="site-bottom">
      <div className="site-bottom" data-wide={wide || undefined}>
        <SiteFooter
          variant={variant}
          // The same lockup as the header: the icon, then the name link, which carries the name.
          brand={{ name: NAME, href: '/', mark: ICON }}
          tagline={TAGLINE}
          columns={COLUMNS}
          links={MINIMAL_LINKS}
          legal={LEGAL}
          socials={[GITHUB]}
          newsletter={null}
          status={null}
          year={__YEAR__}
        />
        <div className="theme-row">{switcher}</div>
      </div>
    </IslandIds>
  );
}
