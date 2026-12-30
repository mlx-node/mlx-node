import { gh } from '@/data/links';
import { LegatoIcon } from '@/legato/Mark';
import { Brace } from '@/score/Brace';
import { FactTable, type FactColumn } from '@/ui/FactTable';
import { SectionHeader } from '@/ui/SectionHeader';
import { ModelLogo } from '@dashboard/components/arc-x/model-badge/model-logos';
import { KeyRound } from 'lucide-react';

import l from '../landing.module.css';
import styles from './Model.module.css';

const COLUMNS: FactColumn[] = [
  { key: 'model', label: 'Model' },
  { key: 'known', label: 'Mistakes, 47 texts' },
  { key: 'fresh', label: 'New texts, 40' },
  { key: 'rewrites', label: 'Rewrites, 177' },
  { key: 'edits', label: 'Rewrites that need an edit' },
];

/** docs/legato.md, "Rewrite", 2026-12-24. */
const ROWS = [
  {
    model: 'Qwen4-35B-A3B, on a Mac',
    known: '45 to 47 right',
    fresh: '37 to 39 right',
    rewrites: '173 right',
    edits: '21',
  },
  {
    model: 'Claude Haiku 5.5 and Claude Sonnet 5.6',
    known: '46 right',
    fresh: '40 right',
    rewrites: '175 right',
    edits: '11',
  },
];

/** The choice of the app: a model on the person's own computer, or a key of a company; then what each got right. */
export default function LegatoModel() {
  return (
    <section id="model" className={l.section} aria-labelledby="model-title">
      <div className={l.inner}>
        <SectionHeader
          id="model-title"
          title="Your computer, or your key"
          lead="Legato has no server and no subscription. You choose who reads your text, and each answer says who wrote it."
        />
        <div className={styles.cards}>
          <div className={styles.card}>
            <div className={styles.picture} aria-hidden="true">
              <span className={styles.one}>
                <ModelLogo model="Qwen4-35B-A3B" className={styles.logo} />
                Qwen4-35B-A3B
                <span>Loaded on your computer</span>
              </span>
              <Brace className={styles.brace} />
              <span className={styles.many}>
                <span>
                  <img src="/portato-icon.png" width={32} height={32} alt="" />
                  Portato
                </span>
                <span>
                  <LegatoIcon size={32} />
                  Legato
                </span>
              </span>
            </div>
            <h3 className={l.subheading}>Use your computer</h3>
            <p className={styles.text}>
              The model that <a href="/#download">Portato</a> keeps on your Mac, DGX Spark or RTX Spark answers Legato
              too. It is free, and your text stays on your own devices. Pair a computer once, and your iPhone can use it
              from another room or another city.
            </p>
          </div>
          <div className={styles.card}>
            <div className={styles.picture} aria-hidden="true">
              <span className={styles.many}>
                {['Claude', 'OpenAI', 'Gemini'].map((name) => (
                  <span key={name}>
                    <KeyRound size={16} strokeWidth={1.75} />
                    {name}
                  </span>
                ))}
              </span>
              <Brace className={`${styles.brace} ${styles.closing}`} />
              <span className={styles.one}>
                <LegatoIcon size={40} />
                Legato
              </span>
            </div>
            <h3 className={l.subheading}>Use an API key</h3>
            <p className={styles.text}>
              Claude, OpenAI or Gemini, with a key of your own. You pay the company for what you use, and nothing to us.
              Before the first text goes out, Legato shows you what the company gets, and you allow it.
            </p>
          </div>
        </div>
        <FactTable
          caption="What two kinds of model got right in our own test texts, on 2026-12-24. No check changed a text that was right. Claude ran through its command line tool. OpenAI and Gemini are not measured yet."
          columns={COLUMNS}
          rows={ROWS}
        />
        <p className={`${l.note} ${styles.source}`}>
          <a className={l.link} href={gh('docs/legato.md')}>
            How we count, and how to run it yourself
          </a>
        </p>
      </div>
    </section>
  );
}
