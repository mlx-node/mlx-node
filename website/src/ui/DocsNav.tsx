import { packages } from '@/data/packages';
import { useId } from 'react';

import styles from './DocsNav.module.css';

interface NavLink {
  label: string;
  href: string;
  /** Package names are set in the code font. */
  code?: boolean;
}

/** The docs groups: the app first, then its engine and the engine's libraries, then reference (B4). */
const GROUPS: { title: string; links: NavLink[] }[] = [
  { title: 'Portato', links: [{ label: 'Portato guide', href: '/docs/portato' }] },
  {
    title: 'mlx-node',
    links: [
      { label: 'Quickstart', href: '/docs' },
      { label: 'Platforms', href: '/docs/platforms' },
    ],
  },
  { title: 'Libraries', links: packages.map((row) => ({ label: row.name, href: row.docs, code: true })) },
  {
    title: 'Reference',
    links: [
      { label: 'Models', href: '/docs/models' },
      { label: 'Speed and memory', href: '/docs/performance' },
    ],
  },
];

/** Static links to the fifteen docs pages. No script: the docs layout renders it as plain HTML. */
export function DocsNav({ current }: { current: string }) {
  const id = useId();
  return (
    <nav aria-label="Docs" className={styles.nav}>
      {GROUPS.map((group, index) => (
        <div key={group.title} className={styles.group}>
          <p id={`${id}-${index}`} className={styles.title}>
            {group.title}
          </p>
          <ul aria-labelledby={`${id}-${index}`} className={styles.links}>
            {group.links.map((link) => (
              <li key={link.href}>
                <a
                  href={link.href}
                  className={styles.link}
                  data-code={link.code || undefined}
                  aria-current={link.href === current ? 'page' : undefined}
                >
                  {link.label}
                </a>
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  );
}
