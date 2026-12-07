import { MlxMark } from '@/brand/MlxMark';
import { CodeBlock } from '@/components/arc/code-block/code-block';
import { CopyButton } from '@/components/arc/copy-button/copy-button';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/arc/tabs/tabs';
import { ARCHITECTURE } from '@/data/links';
import { packages, type PackageRow } from '@/data/packages';
import { samples } from '@/data/samples';
import { FeatureList, type Feature } from '@/ui/FeatureList';
import { IslandIds } from '@/ui/IslandIds';
import { SectionHeader } from '@/ui/SectionHeader';
import type { FocusEvent } from 'react';

import l from './landing.module.css';
import styles from './Libraries.module.css';
import { Terminal } from './Terminal';

const ENGINE_FEATURES: Feature[] = [
  {
    term: 'Many chats share one model',
    href: '/docs/server#many-requests-at-once',
    detail:
      'Requests to the same model decode together in one batch, up to 4 chats on Qwen3.5-family models and 8 on Macs with 256 GB or more.',
  },
  {
    term: 'Models bigger than memory',
    href: '/docs/models#models-bigger-than-memory',
    detail: 'Large mixture-of-experts models keep their experts on the SSD and read only the ones each token needs.',
  },
  {
    term: 'A cache that survives restarts',
    href: '/docs/server#memory-context-and-cache',
    detail: 'Chat state is kept on disk, so a restarted server does not read the whole history again.',
  },
  {
    term: 'GGUF files load as they are',
    href: '/docs/models#gguf-files',
    detail:
      'K-quant weights are repacked into MLX layout in memory, and no second copy of the model is written to disk.',
  },
  {
    term: 'Speculative decoding',
    href: '/docs/models#speculative-decoding',
    detail:
      'Some models guess a few tokens ahead with extra heads or a small draft model, then check the guesses in one pass.',
  },
  {
    term: 'Context up to a million tokens',
    href: '/docs/server#memory-context-and-cache',
    detail:
      'Qwen3.5-family models and Qwen3.8-Flash-Next take --max-context up to 1,048,576 tokens when memory holds it.',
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
 * The one mlx-node part of /: the engine as it installs from npm, its recorded quickstart beside what it does, then one
 * Arc tab per public package with one sample each. Every panel is mounted (forceMount) and carries the global class
 * `panel`, so all ten samples are in the server HTML; style.css shows the active one, and the <noscript> rule in
 * layout.tsx shows them all.
 */
export default function Libraries() {
  return (
    <IslandIds name="libraries">
      <section id="libraries" className={l.section} aria-labelledby="libraries-title">
        <div className={l.inner}>
          <SectionHeader
            id="libraries-title"
            title="The engine inside is mlx-node"
            mark={<MlxMark height={32} />}
            lead="Portato is one way in. The same engine installs from npm as the mlx command, an HTTP server and TypeScript packages. The APIs are TypeScript on a Rust and C++ native layer, and nothing runs Python at runtime."
          >
            <p className={l.muted}>
              Node.js 22.19 or newer. Apple Silicon with macOS 26.2 or newer. CUDA is a preview.
            </p>
            <a className={l.link} href="/docs">
              Read the quickstart
            </a>
          </SectionHeader>
          <div className={styles.engine}>
            <Terminal />
            <FeatureList title="What the engine does" items={ENGINE_FEATURES} />
          </div>
          <div className={styles.packages}>
            <h3 className={l.subheading}>Ten packages on npm</h3>
            <div
              className={styles.tabs}
              onPointerDown={markPointer}
              onKeyDown={clearPointer}
              onBlur={clearPointerOnLeave}
            >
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
          </div>
          <p className={`${l.note} ${styles.footnote}`}>
            The samples read models from <span className={l.nowrap}>~/.mlx-node/models</span>, where mlx download puts
            them. Each package page says how to get its model. <span className={l.nowrap}>@mlx-node/core</span> is the
            native addon in Rust and C++ on top of MLX; the packages load it for you.{' '}
            <a className={l.link} href={ARCHITECTURE}>
              Read the architecture notes
            </a>
          </p>
        </div>
      </section>
    </IslandIds>
  );
}
