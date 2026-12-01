import { FeatureList, type Feature } from '@/ui/FeatureList';

import styles from './EngineIntro.module.css';
import l from './landing.module.css';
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

/** C4. The turn of the page: the app is a shell over an engine that installs from npm. */
export default function EngineIntro() {
  return (
    <section id="engine" className={l.section} aria-labelledby="engine-title">
      <div className={l.inner}>
        <div className={styles.grid}>
          <div className={styles.copy}>
            <h2 id="engine-title" className={l.heading}>
              The engine inside is mlx-node
            </h2>
            <p className={l.lead}>
              Portato is one way in. The same engine installs from npm as the mlx command, an HTTP server and TypeScript
              packages. The APIs are TypeScript on a Rust and C++ native layer, and nothing runs Python at runtime.
            </p>
            <p className={l.muted}>
              Node.js 22.19 or newer. Apple Silicon with macOS 26.2 or newer. CUDA is a preview.
            </p>
            <p className={styles.more}>
              <a className={l.link} href="/docs">
                Read the quickstart
              </a>
            </p>
          </div>
          <Terminal />
        </div>
        <div className={styles.features}>
          <FeatureList title="What the engine does" items={ENGINE_FEATURES} />
        </div>
      </div>
    </section>
  );
}
