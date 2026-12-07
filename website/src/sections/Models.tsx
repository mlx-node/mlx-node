import { MlxMark } from '@/brand/MlxMark';
import { Badge } from '@/components/arc/badge/badge';
import { Button } from '@/components/arc/button/button';
import { OrbitLogos, type OrbitLogo } from '@/components/arc/orbit-logos/orbit-logos';
import { countWord, families, firstModels, makers, platforms, statusLabel, type SupportStatus } from '@/data/models';
import { FactTable, type FactColumn } from '@/ui/FactTable';
import { IslandIds } from '@/ui/IslandIds';
import { MakerMark } from '@/ui/MakerMark';
import { SectionHeader } from '@/ui/SectionHeader';
import { Pause, Play } from 'lucide-react';
import { useState } from 'react';

import l from './landing.module.css';
import styles from './Models.module.css';

const capitalize = (word: string) => word.charAt(0).toUpperCase() + word.slice(1);

const FIRST_COLUMNS: FactColumn[] = [
  { key: 'model', label: 'Model' },
  { key: 'download', label: 'Download' },
  { key: 'offeredOn', label: 'Offered on' },
  { key: 'notes', label: 'Notes' },
];

const PLATFORM_COLUMNS: FactColumn[] = [
  { key: 'platform', label: 'Platform' },
  { key: 'backend', label: 'Backend' },
  { key: 'status', label: 'Status' },
  { key: 'what', label: 'What you get' },
];

const familiesOf = (maker: string) => families.filter((row) => row.maker === maker).map((row) => row.model);

/** One chip per maker. The card lists the maker's families; the chip's name tag and button name are the maker's name. */
const ORBIT_LOGOS: OrbitLogo[] = makers.map((maker) => ({
  id: maker.id,
  name: maker.name,
  icon: 'mark' in maker ? <MakerMark id={maker.mark} /> : <span className={styles.letters}>{maker.letters}</span>,
  items: familiesOf(maker.id),
}));

/**
 * Every maker with its families, from the same data as the orbit. With marks it is the orbit's idle side at every width,
 * and the chosen maker's group is marked; without marks it is the <noscript> twin. A maker with letters in the orbit
 * shows only its name here: its chip already reads as text.
 */
function MakerGroups({ marks = false, chosen = null }: { marks?: boolean; chosen?: string | null }) {
  return (
    <dl className={styles.byMaker}>
      {makers.map((maker) => (
        <div key={maker.id} className={styles.group} data-chosen={maker.id === chosen ? '' : undefined}>
          <dt>
            {marks && 'mark' in maker && <MakerMark id={maker.mark} className={styles.groupMark} />}
            {maker.name}
          </dt>
          {familiesOf(maker.id).map((model) => (
            <dd key={model}>{model}</dd>
          ))}
        </div>
      ))}
    </dl>
  );
}

/**
 * The line over the list. While a maker is chosen it names the pick, so a tap on a phone says what it marked even when
 * the marked group is below the fold. Not a live region: the orbit's own live region announces the choice.
 */
function Hint({ chosen }: { chosen: string | null }) {
  const maker = makers.find((row) => row.id === chosen);
  if (!maker) {
    return (
      <p className={styles.hint}>
        Pick a maker to see only its families.
        <span className={styles.keys}> Arrow keys move between makers.</span>
      </p>
    );
  }
  const names = familiesOf(maker.id);
  return (
    <p className={styles.hint}>
      <span className={styles.hintName}>{maker.name}</span>:{' '}
      {names.length > 2 ? `${countWord(names.length)} families, marked below` : names.join('; ')}
    </p>
  );
}

/** "Preview" is a neutral outlined badge: status colors are kept for real status. */
const badge = (status: SupportStatus) => (
  <Badge tone="neutral" outline={status === 'preview'}>
    {statusLabel[status]}
  </Badge>
);

/**
 * C7. Which model fits the machine, and whether the machine runs it. The families sit around the engine as an orbit of
 * their makers (Arc orbit-logos). The orbit needs a script, so it is in a script-only box with a <noscript> twin. The
 * pause control sits outside the orbit: focus inside the orbit holds it still on its own, so "Resume motion" would do
 * nothing there until focus moved away. On a phone (stacked layout) a chosen maker opens no card: the list under the
 * orbit already names its families, so the choice marks that group, and nothing below moves.
 */
export default function Models() {
  const [paused, setPaused] = useState(false);
  const [chosen, setChosen] = useState<string | null>(null);
  return (
    <IslandIds name="models">
      <section id="models" className={l.section} aria-labelledby="models-title">
        <div className={l.inner}>
          <SectionHeader
            id="models-title"
            title="Models and platforms"
            lead={`${capitalize(countWord(families.length))} chat model families run today. Apple Silicon is the main target. CUDA is a preview.`}
          />
          <div className={styles.blocks}>
            <div className={styles.block}>
              <h3 className={l.subheading}>A first model</h3>
              <p className={l.lead}>Portato and the mlx agent offer these four chat models on first run.</p>
              <FactTable
                caption="Models the first-run picker offers"
                columns={FIRST_COLUMNS}
                rows={firstModels.map((row) => ({ ...row }))}
              />
            </div>
            <div className={styles.block}>
              <h3 className={l.subheading}>Every chat model family</h3>
              <div className={styles.leadRow}>
                <p className={l.lead}>These families come from {countWord(makers.length)} makers.</p>
                <Button
                  type="button"
                  data-js-only=""
                  className={styles.pause}
                  variant="ghost"
                  size="sm"
                  onClick={() => setPaused((value) => !value)}
                >
                  {paused ? (
                    <Play size={14} strokeWidth={1.75} aria-hidden="true" />
                  ) : (
                    <Pause size={14} strokeWidth={1.75} aria-hidden="true" />
                  )}
                  {paused ? 'Resume motion' : 'Pause motion'}
                </Button>
              </div>
              <div data-js-only="">
                <OrbitLogos
                  logos={ORBIT_LOGOS}
                  center={<MlxMark className={styles.centerMark} />}
                  label="Model makers"
                  paused={paused}
                  selected={chosen}
                  onSelect={(logo) => setChosen(logo?.id ?? null)}
                  stackedCard={false}
                  stepLabels={{ previous: 'Previous maker', next: 'Next maker' }}
                  idle={
                    <div className={styles.idle}>
                      <Hint chosen={chosen} />
                      <MakerGroups marks chosen={chosen} />
                    </div>
                  }
                />
              </div>
              <noscript>
                <MakerGroups />
              </noscript>
              <p className={`${l.note} ${styles.guide}`}>
                The model guide lists what each family supports, with sizes and context limits.{' '}
                <a className={`${l.link} ${styles.nowrap}`} href="/docs/models#chat-models">
                  Open the model guide
                </a>
              </p>
              <p className={l.muted} data-js-only="">
                The marks are trademarks of their makers. Showing one does not mean its maker endorses{' '}
                <span className={styles.nowrap}>mlx-node.</span>
              </p>
            </div>
            <div className={styles.block}>
              <h3 className={l.subheading}>Platforms</h3>
              <FactTable
                caption="Platform support"
                columns={PLATFORM_COLUMNS}
                rows={platforms.map((row) => ({ ...row, status: badge(row.status) }))}
              />
              <p className={l.note}>
                x86_64 and Intel Macs are not supported.{' '}
                <a className={l.link} href="/docs/platforms">
                  Read the platform notes
                </a>
              </p>
            </div>
          </div>
        </div>
      </section>
    </IslandIds>
  );
}
