import { CodeBlock } from '@/components/arc/code-block/code-block';
import { CopyButton } from '@/components/arc/copy-button/copy-button';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/arc/tabs/tabs';
import { ARCHITECTURE } from '@/data/links';
import { packages, type PackageRow } from '@/data/packages';
import { samples } from '@/data/samples';
import { RepoMap, type RepoRow } from '@/ui/RepoMap';
import type { FocusEvent } from 'react';

import l from './landing.module.css';
import styles from './Repository.module.css';

const REPO_ROWS: RepoRow[] = [
  {
    path: 'packages/desktop',
    text: 'Portato, the desktop app. It bundles everything below.',
    link: { label: 'Meet Portato', href: '/portato' },
  },
  {
    path: 'packages/*',
    text: 'Ten public packages on npm under @mlx-node. Each has a page in the docs.',
    link: { label: 'Open the quickstart', href: '/docs' },
  },
  {
    path: 'crates/*',
    text: 'The native engine in Rust and C++ on top of MLX, loaded by the packages as @mlx-node/core.',
    link: { label: 'Read the architecture notes', href: ARCHITECTURE },
  },
];

/**
 * Radix focuses a tab from its mousedown handler, and Chrome counts that scripted focus as keyboard focus, so a click
 * drew the focus ring. The wrapper marks pointer use; style.css then sets the ring's token to transparent for the tabs.
 * Any key, or focus leaving the tabs, clears the mark, so keyboard focus always shows the ring.
 */
const markPointer = (event: { currentTarget: HTMLElement }) => {
  event.currentTarget.dataset.pointer = '';
};
const clearPointer = (event: { currentTarget: HTMLElement }) => {
  delete event.currentTarget.dataset.pointer;
};
const clearPointerOnLeave = (event: FocusEvent<HTMLElement>) => {
  if (!event.currentTarget.contains(event.relatedTarget)) clearPointer(event);
};

/** Shown under the cli sample: the two agent commands of S0 need a word each. */
const CLI_NOTE = 'mlx agent runs a coding agent on a local model. mlx launch claude runs Claude Code on one.';

function PackagePanel({ row }: { row: PackageRow }) {
  const sample = samples[row.sample];
  return (
    <div className={styles.panel}>
      <div className={styles.grid}>
        <div className={styles.copy}>
          <h3 className={styles.name}>{row.name}</h3>
          <p className={styles.sentence}>{row.sentence}</p>
          <div className={styles.install}>
            <code className={styles.command}>
              {row.install.split(' ').map((word, index) => (
                <span key={index}>
                  {index > 0 ? ' ' : null}
                  <span className={styles.word}>{word}</span>
                </span>
              ))}
            </code>
            <CopyButton value={row.install} />
          </div>
          <a className={l.link} href={row.docs}>
            Read the docs for {row.name}
          </a>
        </div>
        <div className={styles.code}>
          <CodeBlock code={sample.code} filename={sample.filename} language={sample.language} />
          {row.short === 'cli' ? <p className={l.note}>{CLI_NOTE}</p> : null}
        </div>
      </div>
    </div>
  );
}

/**
 * C5. The monorepo as it is: a three-row map, then one Arc tab per public package with one sample each. Every panel is
 * mounted (forceMount) and carries the global class `panel`, so all ten samples are in the server HTML; style.css
 * shows the active one, and the <noscript> rule in layout.tsx shows them all.
 */
export default function Repository() {
  return (
    <section id="repository" className={l.section} aria-labelledby="repository-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="repository-title" className={l.heading}>
            One repository: the app, ten packages and the engine
          </h2>
          <p className={l.lead}>
            Everything here is built from the same source tree. Pick a package to see what it does and how to call it.
          </p>
        </header>
        <RepoMap rows={REPO_ROWS} />
        <div className={styles.tabs} onPointerDown={markPointer} onKeyDown={clearPointer} onBlur={clearPointerOnLeave}>
          <Tabs defaultValue="lm">
            <TabsList aria-label="Packages">
              {packages.map((row) => (
                <TabsTrigger key={row.short} value={row.short}>
                  <span className={l.code}>{row.short}</span>
                </TabsTrigger>
              ))}
            </TabsList>
            {packages.map((row) => (
              <TabsContent key={row.short} value={row.short} forceMount className="panel">
                <PackagePanel row={row} />
              </TabsContent>
            ))}
          </Tabs>
        </div>
        <p className={`${l.note} ${styles.footnote}`}>
          The samples read models from <span className={l.nowrap}>~/.mlx-node/models</span>, where mlx download puts
          them. Each package page says how to get its model. <span className={l.nowrap}>@mlx-node/core</span> is the
          native addon; the packages load it for you.
        </p>
      </div>
    </section>
  );
}
