import { ModelLogo } from '@dashboard/components/arc-x/model-badge/model-logos';
import type { CSSProperties, ReactNode } from 'react';

import { Brace } from './Brace';
import { HOURS, MODELS, PARTS, type Note, type Places, type Slur } from './parts';
import { HEAD_ATTRIBUTE, MODELS_ATTRIBUTE, NOW_ATTRIBUTE, SCORE_ATTRIBUTE } from './play';
import styles from './Score.module.css';

/** The places as custom properties, and the layouts that have one: the stylesheet picks the pair of its layout. */
function place({ wide, middle, narrow }: Places): { style: CSSProperties; 'data-in': string } {
  const vars: Record<string, string> = {};
  const layouts: string[] = [];
  for (const [name, span] of Object.entries({ wide, middle, narrow })) {
    if (span === undefined) continue;
    vars[`--${name}-at`] = `${span[0]}`;
    vars[`--${name}-len`] = `${span[1]}`;
    layouts.push(name);
  }
  return { style: vars as CSSProperties, 'data-in': layouts.join(' ') };
}

function NoteView({ note }: { note: Note }) {
  return (
    <span
      className={styles.note}
      data-tone={note.tone}
      data-code={note.code === true ? '' : undefined}
      {...place(note.places)}
    >
      {note.icon}
      <span className={styles.text}>
        {note.verb !== undefined && <span className={styles.verb}>{note.verb} </span>}
        {note.text}
      </span>
    </span>
  );
}

/** The loadable models on one place; the first one is there at rest. Its letters come one after another. */
function ModelsView() {
  return (
    <div className={styles.models} {...{ [MODELS_ATTRIBUTE]: '' }}>
      {MODELS.map((model, index) => (
        <div
          key={model}
          className={styles.one}
          aria-hidden={index === 0 ? undefined : true}
          {...(index === 0 ? { [NOW_ATTRIBUTE]: '' } : {})}
        >
          <ModelLogo model={model} className={styles.logo} />
          <p className={styles.modelName}>
            <span className="sr-only">{model}</span>
            <span aria-hidden="true">
              {[...model].map((letter, place) => (
                <span key={place} className={styles.letter} style={{ '--place': place } as CSSProperties}>
                  {letter}
                </span>
              ))}
            </span>
          </p>
        </div>
      ))}
    </div>
  );
}

/** The slur of the Legato mark, as long as the way between the notes it joins. */
function SlurView({ slur }: { slur: Slur }) {
  return (
    <span className={styles.slur} data-down={slur.down === true ? '' : undefined} {...place(slur.places)}>
      <svg viewBox="0 0 100 20" preserveAspectRatio="none" aria-hidden="true">
        <path d={slur.down === true ? 'M0.5 0Q6 17 99 19.4Q16 14 0.5 0Z' : 'M0.6 1.5Q50 34 99.4 1.5Q50 24 0.6 1.5Z'} />
      </svg>
    </span>
  );
}

/**
 * The hero's picture: one day on one computer, written as a score. Each part is a way to use the model that is loaded,
 * under one brace, and its name opens its page. The notes are requests. The server HTML is the whole day at rest;
 * `control` is the island that plays it from left to right (ScorePlay).
 */
export function Score({ control }: { control: ReactNode }) {
  return (
    <figure className={styles.figure} {...{ [SCORE_ATTRIBUTE]: '' }}>
      <div className={styles.sheet}>
        <div className={styles.model}>
          <ModelsView />
          <p className={styles.modelState}>Loaded on your computer</p>
        </div>
        <span className={styles.brace}>
          <Brace className={styles.upright} />
          <Brace flat className={styles.flat} />
        </span>
        <div className={styles.system}>
          <div className={styles.bars} aria-hidden="true">
            {HOURS.map((hour) => (
              <span key={hour.at} className={styles.bar} style={{ left: `${hour.at}%` }}>
                <span className={styles.hour}>{hour.label}</span>
              </span>
            ))}
            <span className={styles.end} />
            <span className={styles.head} {...{ [HEAD_ATTRIBUTE]: '' }} />
          </div>
          <ul className={styles.parts}>
            {PARTS.map((part) => (
              <li key={part.href} className={styles.part}>
                <a className={styles.name} href={part.href}>
                  <span className={styles.icon}>{part.icon}</span>
                  <span className={styles.words}>
                    <span className={styles.app}>{part.name}</span> <span className={styles.where}>{part.where}</span>
                  </span>
                </a>
                <div className={styles.staff} aria-hidden="true">
                  {part.slurs?.map((slur, index) => (
                    <SlurView key={index} slur={slur} />
                  ))}
                  {part.notes.map((note) => (
                    <NoteView key={note.id} note={note} />
                  ))}
                </div>
              </li>
            ))}
          </ul>
        </div>
      </div>
      <div className={styles.foot}>
        <figcaption className={styles.caption}>
          A day on one computer, from 8:00 to 18:00. Every app uses the model that is loaded, and decisions use one from
          Cloudflare. The requests are examples.
        </figcaption>
        {control}
      </div>
    </figure>
  );
}
