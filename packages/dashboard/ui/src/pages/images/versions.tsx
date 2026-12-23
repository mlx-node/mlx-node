import { ArrowUpRight, Check, ChevronRight, Clock3, Copy, Square, X } from 'lucide-react';
import { useEffect, useRef, useState, type ReactElement, type ReactNode } from 'react';

import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { LiveDot } from '../../components/arc-x/live-dot/live-dot';
import { fill } from '../../lib/chat-strings';
import { imageModelLicense, madeAt, modelTitle, tookText } from '../../lib/images/families';
import { useImageFile } from '../../lib/images/files';
import { IMAGES } from '../../lib/images/strings';
import type { ImageJob, ImageRecord, ImagesState } from '../../lib/images/types';
import { boxOnScreen, dropHeld, stopRun, type HeldChange } from './draft';
import { runLabel } from './run-pill';
import styles from './versions.module.css';

const W = IMAGES.view;
const COPIED_MS = 1_600;

function versionTitle(kind: ImageRecord['kind'], prompt: string, first: boolean): string {
  if (kind === 'import') return W.given;
  if (first) return W.original;
  return kind === 'variation' || prompt === '' ? W.variation : prompt;
}

export interface VersionRowProps {
  mark: ReactNode;
  title: string;
  meta: string;
  current: boolean;
  onPick?: () => void;
  onRemove?: () => void;
  onStop?: () => void;
}

export function VersionRow({ mark, title, meta, current, onPick, onRemove, onStop }: VersionRowProps): ReactElement {
  const body = (
    <>
      <span className={styles.mark}>{mark}</span>
      <span className={styles.text}>
        <span className={styles.title}>{title}</span>
        <span className={styles.meta}>{meta}</span>
      </span>
    </>
  );
  return (
    <li className={styles.item}>
      {onPick === undefined ? (
        <div className={styles.row}>{body}</div>
      ) : (
        <button type="button" className={styles.row} aria-current={current ? 'true' : undefined} onClick={onPick}>
          {body}
        </button>
      )}
      {onRemove === undefined ? null : (
        <span className={styles.removeSlot}>
          <IconButton label={W.heldRemove} icon={<X size={14} strokeWidth={1.75} />} onClick={onRemove} />
        </span>
      )}
      {onStop === undefined ? null : (
        <span className={styles.removeSlot}>
          <IconButton
            label={IMAGES.composer.stop}
            icon={<Square size={10} strokeWidth={0} fill="currentColor" />}
            onClick={onStop}
          />
        </span>
      )}
    </li>
  );
}

function Thumb({ id }: { id: string }): ReactElement {
  const { url } = useImageFile(id, 'thumb');
  return url === null ? <span className={styles.blank} /> : <img src={url} alt="" draggable={false} />;
}

const waits = (
  <span className={styles.blank}>
    <Clock3 size={16} strokeWidth={1.75} aria-hidden="true" />
  </span>
);

export interface VersionsProps {
  versions: readonly ImageRecord[];
  /** The family's runs: the one that draws and the ones that wait. */
  jobs: readonly ImageJob[];
  held: readonly HeldChange[];
  /** `ended` is a run that came to nothing: only its words are told. */
  shown: { record: ImageRecord | null; job: ImageJob | null; ended: ImageJob | null };
  models: ImagesState['models'];
  onPick: (target: { recordId: string } | { jobId: string }) => void;
}

function Fact({ name, value, mono = false }: { name: string; value: string; mono?: boolean }): ReactElement {
  return (
    <div className={styles.fact}>
      <dt>{name}</dt>
      <dd data-mono={mono ? '' : undefined}>{value}</dd>
    </div>
  );
}

/** The panel beside the picture: its versions, its words and how it was made. */
export function Versions({ versions, jobs, held, shown, models, onPick }: VersionsProps): ReactElement {
  const now = Date.now();
  const { record, job, ended } = shown;
  const steps = job?.totalSteps ?? record?.steps ?? null;
  const speed = job?.speed ?? record?.speed ?? null;
  const seed = job === null ? (record?.seed ?? null) : job.seed;
  const model = job === null ? (record?.model ?? null) : models[job.task].name;
  const license = model === null ? null : imageModelLicense(model);
  const size = job ?? record;
  const sizeValue =
    size === null
      ? null
      : job !== null &&
          job.autoSize === true &&
          (job.status === 'waiting' || job.status === 'loading' || job.status === 'rewriting')
        ? IMAGES.composer.autoShape
        : `${size.width} × ${size.height}`;
  const active = job ?? ended ?? record;
  const prompt = active?.prompt ?? '';
  const rewrittenPrompt = active?.rewrittenPrompt ?? null;
  const rewrittenKey = record?.id ?? job?.id ?? ended?.id;
  const hasRewrittenPrompt = typeof rewrittenPrompt === 'string' && rewrittenPrompt.trim() !== '';
  const [copiedRewritten, setCopiedRewritten] = useState(false);
  const copyTimer = useRef<ReturnType<typeof setTimeout> | null>(null);

  useEffect(() => {
    setCopiedRewritten(false);
    if (copyTimer.current !== null) {
      clearTimeout(copyTimer.current);
      copyTimer.current = null;
    }
  }, [rewrittenKey]);

  useEffect(
    () => () => {
      if (copyTimer.current !== null) clearTimeout(copyTimer.current);
    },
    [],
  );

  const copyRewrittenPrompt = (): void => {
    if (!hasRewrittenPrompt || typeof navigator === 'undefined' || navigator.clipboard === undefined) return;
    void navigator.clipboard.writeText(rewrittenPrompt).then(
      () => {
        setCopiedRewritten(true);
        if (copyTimer.current !== null) clearTimeout(copyTimer.current);
        copyTimer.current = setTimeout(() => setCopiedRewritten(false), COPIED_MS);
      },
      () => {},
    );
  };
  return (
    <aside className={styles.root} aria-label={W.about}>
      {versions.length + jobs.length + held.length === 0 ? null : (
        <section className={styles.section}>
          <h2 className={styles.heading}>{W.versions}</h2>
          <ol className={styles.list}>
            {versions.map((item, index) => (
              <VersionRow
                key={item.id}
                mark={<Thumb id={item.id} />}
                title={versionTitle(item.kind, item.prompt, index === 0)}
                meta={[madeAt(item.createdAt, now), item.elapsedMs === null ? null : tookText(item.elapsedMs)]
                  .filter((part) => part !== null)
                  .join(' · ')}
                current={item.id === record?.id}
                onPick={() => onPick({ recordId: item.id })}
              />
            ))}
            {jobs.map((item) => {
              const waiting = item.status === 'waiting';
              return (
                <VersionRow
                  key={item.id}
                  mark={
                    waiting ? (
                      waits
                    ) : (
                      <span className={styles.blank}>
                        <LiveDot tone="success" pulse label={runLabel(item)} />
                      </span>
                    )
                  }
                  title={versionTitle(item.kind, item.prompt, versions.length === 0)}
                  meta={waiting ? IMAGES.run.waiting : item.status === 'drawing' ? IMAGES.run.drawing : runLabel(item)}
                  current={item.id === job?.id}
                  onPick={() => onPick({ jobId: item.id })}
                  onRemove={waiting ? () => void stopRun(item, null) : undefined}
                  // The box shows Send in place of Stop while it holds words.
                  onStop={waiting ? undefined : () => void stopRun(item, boxOnScreen(item, record))}
                />
              );
            })}
            {held.map((item) => (
              <VersionRow
                key={item.id}
                mark={waits}
                title={item.draft.text}
                meta={IMAGES.run.waiting}
                current={false}
                onRemove={() => dropHeld(item.id)}
              />
            ))}
          </ol>
        </section>
      )}
      <section className={styles.section}>
        <h2 className={styles.heading}>{W.prompt}</h2>
        <p className={styles.prompt}>{prompt === '' ? W.noPrompt : prompt}</p>
        {hasRewrittenPrompt ? (
          <details key={rewrittenKey} className={styles.rewritten}>
            <summary className={styles.rewrittenSummary}>
              <span className={styles.rewrittenLabel}>
                <ChevronRight className={styles.rewrittenChevron} size={13} strokeWidth={1.75} aria-hidden="true" />
                <span>{W.rewrittenPrompt}</span>
              </span>
              <button
                type="button"
                className={styles.rewrittenCopy}
                aria-label={copiedRewritten ? W.copied : `${W.copy} ${W.rewrittenPrompt.toLowerCase()}`}
                onClick={(event) => {
                  event.preventDefault();
                  event.stopPropagation();
                  copyRewrittenPrompt();
                }}
              >
                {copiedRewritten ? (
                  <Check size={12} strokeWidth={1.75} aria-hidden="true" />
                ) : (
                  <Copy size={12} strokeWidth={1.75} aria-hidden="true" />
                )}
                <span>{copiedRewritten ? W.copied : W.copy}</span>
              </button>
            </summary>
            <p className={styles.rewrittenText}>{rewrittenPrompt}</p>
          </details>
        ) : null}
      </section>
      {sizeValue === null ? null : (
        <section className={styles.section}>
          <h2 className={styles.heading}>{W.details}</h2>
          <dl className={styles.facts}>
            <Fact name={W.size} value={sizeValue} />
            {job !== null ? (
              <Fact name={W.time} value="…" />
            ) : record !== null && record.elapsedMs !== null ? (
              <Fact name={W.time} value={tookText(record.elapsedMs)} />
            ) : null}
            {steps === null || speed === null ? null : (
              <Fact name={W.steps} value={fill(W.stepsValue, { steps, speed: IMAGES.composer.speeds[speed].label })} />
            )}
            {seed === null ? null : <Fact name={W.seed} value={String(seed)} mono />}
            {model === null ? null : <Fact name={W.model} value={modelTitle(model)} />}
            {license === null ? null : (
              <div className={styles.fact}>
                <dt>{W.license}</dt>
                <dd>
                  <a
                    className={styles.licenseLink}
                    href={license.url}
                    target="_blank"
                    rel="noreferrer"
                    aria-label={fill(IMAGES.license.readLabel, { title: license.title })}
                  >
                    <span>{license.tag}</span>
                    <ArrowUpRight size={13} strokeWidth={1.75} aria-hidden="true" />
                  </a>
                </dd>
              </div>
            )}
          </dl>
        </section>
      )}
    </aside>
  );
}
