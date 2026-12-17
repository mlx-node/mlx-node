import { Boxes, Clock3, FolderOpen, SquareSplitHorizontal, TriangleAlert, X } from 'lucide-react';
import { useInView } from 'motion/react';
import {
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Button } from '../../components/arc/button/button';
import { Tooltip } from '../../components/arc/tooltip/tooltip';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { errMessage } from '../../lib/errors';
import { dayLabel, familiesOf, justifiedRows, tileRatio, type ImageFamily } from '../../lib/images/families';
import { useImageFile } from '../../lib/images/files';
import { tileKey } from '../../lib/images/store';
import { IMAGES } from '../../lib/images/strings';
import type { ImageFailure, ImageJob, ImageRecord, ImagesState } from '../../lib/images/types';
import { useRemoteSnapshot } from '../../lib/remote';
import { toast } from '../../lib/toast';
import { PageHeader } from '../../shell/page';
import { useScrollRoot } from '../../shell/scroll-root';
import { dismissFailure, failureText, RetryButton } from './composer-notice';
import { DoneFlash } from './done-flash';
import { stopRun } from './draft';
import { DrawingCanvas } from './drawing-canvas';
import { land, takeOff } from './flight';
import styles from './gallery.module.css';
import { RunPill } from './run-pill';
import { useRunLayer } from './use-run-layer';

const W = IMAGES.tile;
const GAP = 12;
const WAITING_RATIO = 0.9;
const FAILED_RATIO = 1.45;

type Item =
  | { kind: 'picture'; key: string; ratio: number; family: ImageFamily | null; job: ImageJob | null }
  | { kind: 'waiting'; key: string; ratio: number; job: ImageJob; ahead: number }
  | { kind: 'failed'; key: string; ratio: number; failure: ImageFailure };

interface Day {
  label: string;
  items: Item[];
}

/** The runs and failures of now first, then the families by the day of their newest picture. */
function daysOf(state: ImagesState, now: number): Day[] {
  const families = familiesOf(state.images);
  const days: Day[] = [];
  const add = (label: string, item: Item): void => {
    const last = days[days.length - 1];
    if (last !== undefined && last.label === label) last.items.push(item);
    else days.push({ label, items: [item] });
  };
  const today = IMAGES.days.today;
  state.jobs.forEach((job, index) => {
    if (job.status !== 'waiting') return;
    add(today, { kind: 'waiting', key: job.id, ratio: WAITING_RATIO, job, ahead: index });
  });
  days[0]?.items.reverse();
  for (const failure of state.failures) {
    add(today, { kind: 'failed', key: failure.id, ratio: FAILED_RATIO, failure });
  }
  const running = state.jobs.find((job) => job.status !== 'waiting') ?? null;
  const changed = running === null ? undefined : families.find((family) => family.id === running.familyId);
  if (running !== null && changed === undefined) {
    const ratio = tileRatio(running.width, running.height);
    add(today, { kind: 'picture', key: running.id, ratio, family: null, job: running });
  }
  for (const family of families) {
    const { newest } = family;
    add(dayLabel(newest.createdAt, now), {
      kind: 'picture',
      key: tileKey(family.id),
      ratio: tileRatio(newest.width, newest.height),
      family,
      job: family === changed ? running : null,
    });
  }
  return days;
}

function PictureTile({
  item,
  onOpen,
}: {
  item: Extract<Item, { kind: 'picture' }>;
  onOpen: (item: Extract<Item, { kind: 'picture' }>) => void;
}): ReactElement {
  const ref = useRef<HTMLButtonElement>(null);
  const near = useInView(ref, { margin: '600px 0px', once: true });
  const record: ImageRecord | null = item.family?.newest ?? null;
  const picture = useImageFile(near ? (record?.id ?? null) : null, 'thumb');
  const layer = useRunLayer(item.job);
  const base = useImageFile(layer.job?.sourceIds.at(-1) ?? null, 'thumb');
  const prompt = (item.job?.kind === 'variation' ? record?.prompt : item.job?.prompt) ?? record?.prompt ?? '';
  const count = item.family?.versions.length ?? 0;
  const versions = fill(W.versions, { n: count });
  return (
    <button
      ref={ref}
      type="button"
      className={styles.tile}
      data-tile={item.family?.id ?? item.key}
      aria-label={`${fill(W.open, { prompt: prompt === '' ? W.untitled : prompt })}${count > 1 ? `, ${versions}` : ''}`}
      onClick={(event: MouseEvent<HTMLButtonElement>) => {
        takeOff(item.family?.id ?? item.key, event.currentTarget);
        onOpen(item);
      }}
    >
      {picture.url === null ? null : <img className={styles.picture} src={picture.url} alt="" draggable={false} />}
      {layer.job === null ? null : (
        <>
          <DrawingCanvas
            job={layer.job}
            baseUrl={layer.job.task === 'edit' ? base.url : null}
            settling={layer.settling && picture.url !== null}
            onSettled={layer.onSettled}
          />
          {layer.settling ? null : <RunPill job={layer.job} short />}
        </>
      )}
      {item.job === null && record !== null ? <DoneFlash record={record} /> : null}
      {count > 1 && item.job === null ? (
        <span className={styles.badge} aria-hidden="true">
          <SquareSplitHorizontal size={12} strokeWidth={1.75} />
          {count}
        </span>
      ) : null}
      {item.job === null && prompt !== '' ? (
        <span className={styles.caption} aria-hidden="true">
          {prompt}
        </span>
      ) : null}
    </button>
  );
}

function WaitingTile({ job, ahead }: { job: ImageJob; ahead: number }): ReactElement {
  return (
    <div className={styles.waiting}>
      <span className={styles.waitingHead} title={ahead > 0 ? fill(W.waitingBehind, { n: ahead }) : undefined}>
        <Clock3 size={14} strokeWidth={1.75} aria-hidden="true" />
        {W.waiting}
      </span>
      <p className={styles.waitingText}>{job.kind === 'variation' ? IMAGES.view.variation : job.prompt}</p>
      <Tooltip content={W.remove}>
        <button
          type="button"
          className={styles.waitingRemove}
          aria-label={`${W.remove}: ${job.prompt}`}
          onClick={() => void stopRun(job, null)}
        >
          <X size={14} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </Tooltip>
    </div>
  );
}

/** A run that failed, on the stage or in the gallery: what happened and the two ways on. */
export function FailureCard({
  failure,
  onRetried,
}: {
  failure: ImageFailure;
  onRetried: (jobId: string) => void;
}): ReactElement {
  const memory = failure.code === 'out_of_memory';
  return (
    <div className={styles.failed} role="status">
      <TriangleAlert className={styles.failedIcon} size={16} strokeWidth={1.75} aria-hidden="true" />
      <div className={styles.failedText}>
        <p className={styles.failedTitle}>{memory ? IMAGES.notice.outOfMemoryTitle : IMAGES.notice.failed}</p>
        <p className={styles.failedNote} title={failure.job.prompt}>
          {memory ? IMAGES.notice.outOfMemoryNote : failureText(failure)}
        </p>
      </div>
      <div className={styles.failedActions}>
        <RetryButton failure={failure} onRetried={onRetried} />
        <Button type="button" variant="secondary" size="sm" onClick={() => void dismissFailure(failure.id)}>
          {IMAGES.notice.dismiss}
        </Button>
      </div>
    </div>
  );
}

let lastWidth = 0;
let lastScroll = 0;

export interface GalleryProps {
  state: ImagesState;
  /** 0 to 100 while a model downloads, else null. */
  downloading: number | null;
  /** The family whose picture was open: its tile takes the picture back and gets the focus. */
  cameFrom: string | null;
  onOpen: (target: { recordId: string } | { jobId: string }) => void;
  onRun: (jobId: string) => void;
  onModels: () => void;
  composer: ReactNode;
}

export function Gallery({
  state,
  downloading,
  cameFrom,
  onOpen,
  onRun,
  onModels,
  composer,
}: GalleryProps): ReactElement {
  const body = useRef<HTMLDivElement>(null);
  const root = useScrollRoot();
  const still = useStaticMotion();
  // Finder opens on the device that has the pictures.
  const finder = useRemoteSnapshot()?.isRemoteSession !== true;
  const [width, setWidth] = useState(lastWidth);
  const now = Date.now();
  const days = useMemo(() => daysOf(state, now), [state, dayLabel(now, now), new Date(now).getDate()]);

  useLayoutEffect(() => {
    const node = body.current;
    if (node === null) return;
    const measure = (): void => {
      lastWidth = node.clientWidth;
      setWidth(node.clientWidth);
    };
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const landing = useRef(cameFrom);
  const measured = width > 0;
  useLayoutEffect(() => {
    const family = landing.current;
    if (family === null || !measured) return;
    landing.current = null;
    if (root !== null) root.scrollTop = lastScroll;
    const tile = [...(body.current?.querySelectorAll<HTMLElement>('[data-tile]') ?? [])].find(
      (node) => node.dataset.tile === family,
    );
    if (tile === undefined) return;
    tile.focus({ preventScroll: true });
    if (!still) land(family, tile);
    // Once per visit, as soon as the tiles have a size.
  }, [measured]);

  const open = (item: Extract<Item, { kind: 'picture' }>): void => {
    lastScroll = root?.scrollTop ?? 0;
    if (item.job !== null) onOpen({ jobId: item.job.id });
    else if (item.family !== null) onOpen({ recordId: item.family.newest.id });
  };

  return (
    <div className={styles.root}>
      <div className={styles.page}>
        <PageHeader
          title={IMAGES.title}
          actions={
            <>
              {finder ? (
                <Button
                  type="button"
                  variant="ghost"
                  size="md"
                  onClick={() => {
                    mutate('POST', '/images/reveal-folder').catch((error: unknown) => {
                      toast.error(IMAGES.openFolderFailed, { description: errMessage(error) });
                    });
                  }}
                >
                  <FolderOpen size={16} strokeWidth={1.75} aria-hidden="true" />
                  {IMAGES.openFolder}
                </Button>
              ) : null}
              <Button type="button" variant="secondary" size="md" onClick={onModels}>
                <Boxes size={16} strokeWidth={1.75} aria-hidden="true" />
                {downloading === null ? IMAGES.models : fill(IMAGES.modelsDownloading, { percent: downloading })}
              </Button>
            </>
          }
        />
        <div ref={body} className={styles.days}>
          {days.map((day) => (
            <section key={day.label} className={styles.day}>
              <h2 className={styles.dayLabel}>{day.label}</h2>
              {justifiedRows(day.items, width, GAP).map((row, index) => (
                <div key={index} className={styles.line} style={{ '--row': `${row.height}px` } as CSSProperties}>
                  {row.tiles.map(({ item, width: tileWidth }) => (
                    <div key={item.key} className={styles.slot} style={{ '--tile': `${tileWidth}px` } as CSSProperties}>
                      {item.kind === 'picture' ? (
                        <PictureTile item={item} onOpen={open} />
                      ) : item.kind === 'waiting' ? (
                        <WaitingTile job={item.job} ahead={item.ahead} />
                      ) : (
                        <FailureCard failure={item.failure} onRetried={onRun} />
                      )}
                    </div>
                  ))}
                </div>
              ))}
            </section>
          ))}
        </div>
      </div>
      <div className={styles.dock}>{composer}</div>
    </div>
  );
}
