import {
  ArrowLeft,
  Check,
  Copy,
  Download,
  Ellipsis,
  FolderSearch,
  RotateCcw,
  Shuffle,
  SquareSplitHorizontal,
  Trash2,
} from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type CSSProperties,
  type ReactElement,
  type ReactNode,
} from 'react';

import { ConfirmDialog } from '../../components/arc-x/confirm-dialog/confirm-dialog';
import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { Menu, MenuItem, MenuSeparator } from '../../components/arc-x/menu/menu';
import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Button } from '../../components/arc/button/button';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { canCopyImages, copyImage, isCopyKey, menuCopyWanted, noteKeyCopy } from '../../lib/copy-image';
import { errMessage } from '../../lib/errors';
import { storeText } from '../../lib/gmail-view';
import { loadImageBlob, useImageFile } from '../../lib/images/files';
import { IMAGES } from '../../lib/images/strings';
import type { ImageFailure, ImageJob, ImageRecord, ImagesState } from '../../lib/images/types';
import { useRemoteSnapshot } from '../../lib/remote';
import { toast } from '../../lib/toast';
import { Compare } from './compare';
import { DoneFlash } from './done-flash';
import type { HeldChange, StoppedRun } from './draft';
import { DrawingCanvas } from './drawing-canvas';
import { land, takeOff } from './flight';
import { FailureCard } from './gallery';
import styles from './picture-view.module.css';
import { RunPill } from './run-pill';
import { savePicture } from './save-picture';
import { useRunLayer } from './use-run-layer';
import { Versions } from './versions';

const W = IMAGES.view;
const COPIED_MS = 1_600;

/** What the view shows: a saved picture, a run, or a run that came to nothing. */
export type Shown =
  | { kind: 'picture'; record: ImageRecord }
  | { kind: 'run'; job: ImageJob }
  /** A run was accepted and is not in the list yet. */
  | { kind: 'opening' }
  | { kind: 'stopped'; run: StoppedRun }
  | { kind: 'failed'; failure: ImageFailure };

export type Target = { recordId: string } | { jobId: string };

/** The picture: its thumb at once, the full one over it when it is read. */
function StagePicture({ record }: { record: ImageRecord }): ReactElement {
  const thumb = useImageFile(record.id, 'thumb').url;
  const full = useImageFile(record.id, 'full').url;
  const alt = record.prompt === '' ? IMAGES.tile.untitled : record.prompt;
  return (
    <>
      {thumb === null ? null : (
        <img className={styles.image} src={thumb} alt={full === null ? alt : ''} draggable={false} />
      )}
      {full === null ? null : <img className={styles.image} src={full} alt={alt} draggable={false} />}
    </>
  );
}

function StoppedCard({ run: { job, back }, onAgain }: { run: StoppedRun; onAgain: () => void }): ReactElement {
  const started = job.status === 'drawing' || job.status === 'finishing';
  const step = Math.min(job.totalSteps, job.step + 1);
  return (
    <div className={styles.card} role="status">
      <div className={styles.cardText}>
        <p className={styles.cardTitle}>
          {started ? fill(IMAGES.notice.stoppedTitle, { step }) : IMAGES.notice.stoppedTitleEarly}
        </p>
        {back === null ? null : <p className={styles.cardNote}>{IMAGES.notice.stoppedNote}</p>}
      </div>
      <Button type="button" variant="secondary" size="md" onClick={onAgain}>
        <RotateCcw size={16} strokeWidth={1.75} aria-hidden="true" />
        {IMAGES.notice.drawAgain}
      </Button>
    </div>
  );
}

function typesInto(target: EventTarget | null): boolean {
  return (
    target instanceof HTMLElement &&
    (target.isContentEditable || target instanceof HTMLTextAreaElement || target instanceof HTMLInputElement)
  );
}

export interface PictureViewProps {
  state: ImagesState;
  shown: Shown;
  /** Every saved picture of the family, oldest first. */
  versions: readonly ImageRecord[];
  jobs: readonly ImageJob[];
  held: readonly HeldChange[];
  onPick: (target: Target) => void;
  onBack: () => void;
  onVary: (record: ImageRecord) => void;
  onAgain: () => void;
  onRun: (jobId: string) => void;
  composer: ReactNode;
}

export function PictureView({
  state,
  shown,
  versions,
  jobs,
  held,
  onPick,
  onBack,
  onVary,
  onAgain,
  onRun,
  composer,
}: PictureViewProps): ReactElement {
  const stage = useRef<HTMLDivElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const moreButton = useRef<HTMLButtonElement>(null);
  const still = useStaticMotion();
  const [comparing, setComparing] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);
  const [deleting, setDeleting] = useState<'one' | 'all' | null>(null);
  const [copied, setCopied] = useState(false);

  const record = shown.kind === 'picture' ? shown.record : null;
  const run = shown.kind === 'run' ? shown.job : null;
  const ended = shown.kind === 'stopped' ? shown.run.job : shown.kind === 'failed' ? shown.failure.job : null;
  const layer = useRunLayer(run);
  const base = useImageFile(layer.job?.task === 'edit' ? (layer.job.sourceIds.at(-1) ?? null) : null, 'thumb').url;
  const parent = record === null ? undefined : state.images.find((item) => item.id === record.parentId);
  const full = useImageFile(record?.id ?? null, 'full').url;
  const busy = jobs.some((job) => job.status !== 'waiting');
  const off = busy || record === null;
  const comparable = record === null ? run?.parentId != null : parent !== undefined;
  const canCompare = record !== null && parent !== undefined && !busy;
  const compare = comparing && canCompare;
  const familyId = record?.familyId ?? versions[0]?.familyId ?? null;
  const box = layer.job !== null && record === null ? layer.job : record;
  const ratio = box === null || box.height === 0 ? 1 : box.width / box.height;

  useLayoutEffect(() => {
    if (!still) land(familyId ?? run?.id ?? '', frame.current);
    // Once, when the view opens.
  }, []);

  useEffect(() => {
    // A view opened by the box keeps the focus there.
    if (typesInto(document.activeElement)) return;
    stage.current?.focus({ preventScroll: true });
  }, []);

  const back = (): void => {
    if (familyId !== null) takeOff(familyId, frame.current);
    onBack();
  };

  const copy = (): void => {
    if (record === null) return;
    void loadImageBlob(record.id, 'full')
      .then(copyImage)
      .then(
        () => {
          setCopied(true);
          setTimeout(() => setCopied(false), COPIED_MS);
        },
        (error: unknown) => toast.error(W.copyFailed, { description: errMessage(error) }),
      );
  };

  const save = (): void => {
    if (record === null) return;
    loadImageBlob(record.id, 'full').then(
      (blob) => savePicture(record, blob),
      (error: unknown) => toast.error(W.saveFailed, { description: errMessage(error) }),
    );
  };

  /** One version on: the runs come after the saved ones. */
  const move = (by: 1 | -1): void => {
    const line: Target[] = [
      ...versions.map((item) => ({ recordId: item.id })),
      ...jobs.map((item) => ({ jobId: item.id })),
    ];
    const at = line.findIndex((item) => ('recordId' in item ? item.recordId === record?.id : item.jobId === run?.id));
    const next = line[at + by];
    if (at !== -1 && next !== undefined) onPick(next);
  };

  const keys = useRef({ back, move, copy, canCopy: !off && full !== null });
  keys.current = { back, move, copy, canCopy: !off && full !== null };
  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent): void => {
      if (event.defaultPrevented || event.isComposing) return;
      if (document.querySelector('[role="dialog"], [role="menu"]') !== null) return;
      const typing = typesInto(event.target);
      const now = keys.current;
      if (event.key === 'Escape') {
        if (typing && event.target instanceof HTMLTextAreaElement) stage.current?.focus({ preventScroll: true });
        else now.back();
        return;
      }
      if (typing) return;
      if (isCopyKey(event)) {
        if (!now.canCopy || document.getSelection()?.isCollapsed === false) return;
        noteKeyCopy();
        now.copy();
        return;
      }
      if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey) return;
      if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') now.move(-1);
      else if (event.key === 'ArrowRight' || event.key === 'ArrowDown') now.move(1);
      else return;
      event.preventDefault();
    };
    const onCopy = (event: ClipboardEvent): void => {
      if (keys.current.canCopy && !typesInto(event.target) && menuCopyWanted()) keys.current.copy();
    };
    window.addEventListener('keydown', onKey);
    document.addEventListener('copy', onCopy);
    return () => {
      window.removeEventListener('keydown', onKey);
      document.removeEventListener('copy', onCopy);
    };
  }, []);

  const remove = async (): Promise<void> => {
    if (record === null) return;
    if (deleting === 'all' || versions.length <= 1) {
      await mutate('DELETE', `/images/families/${encodeURIComponent(record.familyId)}`);
      onBack();
      return;
    }
    const at = versions.findIndex((item) => item.id === record.id);
    const next = versions[at + 1] ?? versions[at - 1];
    await mutate('DELETE', `/images/${encodeURIComponent(record.id)}`);
    if (next === undefined) onBack();
    else onPick({ recordId: next.id });
  };

  const many = versions.length > 1;
  const finder = useRemoteSnapshot()?.isRemoteSession !== true;
  return (
    <div className={styles.root}>
      <div className={styles.view}>
        <div className={styles.main}>
          <div className={styles.bar}>
            <Button type="button" variant="ghost" size="md" onClick={back}>
              <ArrowLeft size={16} strokeWidth={1.75} aria-hidden="true" />
              {W.back}
            </Button>
            <div className={styles.actions} data-off={off ? '' : undefined} role="group" aria-label={W.stage}>
              <Button
                type="button"
                variant="ghost"
                size="md"
                disabled={off || record.kind === 'import'}
                onClick={() => record !== null && onVary(record)}
              >
                <Shuffle size={16} strokeWidth={1.75} aria-hidden="true" />
                <span className={styles.word}>{W.vary}</span>
              </Button>
              {comparable ? (
                <Button
                  type="button"
                  disabled={!canCompare}
                  variant="ghost"
                  size="md"
                  aria-pressed={compare}
                  className={styles.toggle}
                  onClick={() => setComparing(!compare)}
                >
                  <SquareSplitHorizontal size={16} strokeWidth={1.75} aria-hidden="true" />
                  <span className={styles.word}>{W.compare}</span>
                </Button>
              ) : null}
              {canCopyImages() ? (
                <Button type="button" variant="ghost" size="md" disabled={off || full === null} onClick={copy}>
                  {copied ? (
                    <Check size={16} strokeWidth={1.75} aria-hidden="true" />
                  ) : (
                    <Copy size={16} strokeWidth={1.75} aria-hidden="true" />
                  )}
                  <span className={styles.word}>{copied ? W.copied : W.copy}</span>
                </Button>
              ) : null}
              <Button type="button" variant="ghost" size="md" disabled={off} onClick={save}>
                <Download size={16} strokeWidth={1.75} aria-hidden="true" />
                <span className={styles.word}>{W.save}</span>
              </Button>
              <Menu
                label={W.more}
                open={moreOpen}
                onOpenChange={setMoreOpen}
                side="bottom"
                align="end"
                trigger={
                  <IconButton
                    ref={moreButton}
                    label={W.more}
                    size="md"
                    disabled={off}
                    icon={<Ellipsis size={16} strokeWidth={1.75} />}
                  />
                }
              >
                {finder ? (
                  <>
                    <MenuItem
                      icon={<FolderSearch size={16} strokeWidth={1.75} />}
                      label={storeText(W.reveal)}
                      onSelect={() => {
                        if (record === null) return;
                        mutate('POST', `/images/${encodeURIComponent(record.id)}/reveal`).catch((error: unknown) => {
                          toast.error(W.revealFailed, { description: errMessage(error) });
                        });
                      }}
                    />
                    <MenuSeparator />
                  </>
                ) : null}
                <MenuItem
                  icon={<Trash2 size={16} strokeWidth={1.75} />}
                  label={many ? W.deleteVersion : W.delete}
                  onSelect={() => setDeleting('one')}
                />
                {many ? (
                  <MenuItem
                    icon={<Trash2 size={16} strokeWidth={1.75} />}
                    label={fill(W.deleteAll, { n: versions.length })}
                    onSelect={() => setDeleting('all')}
                  />
                ) : null}
              </Menu>
            </div>
          </div>
          <div ref={stage} className={styles.stage} tabIndex={-1} role="group" aria-label={W.stage}>
            {shown.kind === 'stopped' ? (
              <StoppedCard run={shown.run} onAgain={onAgain} />
            ) : shown.kind === 'failed' ? (
              <FailureCard failure={shown.failure} onRetried={onRun} />
            ) : (
              <div ref={frame} className={styles.frame} style={{ '--ratio': ratio } as CSSProperties}>
                <AnimatePresence initial={false}>
                  {record === null ? null : (
                    <motion.div
                      key={record.id}
                      className={styles.layer}
                      initial={still || layer.job !== null ? false : { opacity: 0 }}
                      animate={{ opacity: 1 }}
                      exit={still ? undefined : { opacity: 0, transition: { ...motionX.swap.out, delay: 0.08 } }}
                      transition={motionX.swap.in}
                    >
                      <StagePicture record={record} />
                    </motion.div>
                  )}
                </AnimatePresence>
                {compare && parent !== undefined ? <Compare key={parent.id} beforeId={parent.id} /> : null}
                {layer.job === null ? null : (
                  <>
                    <DrawingCanvas
                      key={layer.job.id}
                      job={layer.job}
                      baseUrl={base}
                      settling={layer.settling && record !== null}
                      onSettled={layer.onSettled}
                    />
                    {layer.settling ? null : <RunPill job={layer.job} live />}
                  </>
                )}
                {record === null || compare ? null : <DoneFlash record={record} />}
              </div>
            )}
          </div>
          <div className={styles.composer}>{composer}</div>
        </div>
        <Versions
          versions={versions}
          jobs={jobs}
          held={held}
          shown={{ record, job: run, ended }}
          models={state.models}
          onPick={onPick}
        />
      </div>
      <ConfirmDialog
        open={deleting !== null}
        onOpenChange={(open) => {
          if (!open) setDeleting(null);
        }}
        title={
          deleting === 'all'
            ? fill(W.deleteAllTitle, { n: versions.length })
            : many
              ? W.deleteVersionTitle
              : W.deleteOneTitle
        }
        description={deleting === 'all' ? W.deleteAllDescription : W.deleteDescription}
        confirmLabel={W.delete}
        workingLabel={W.deleting}
        successLabel={W.deleted}
        returnFocus={() => moreButton.current}
        onConfirm={remove}
      />
    </div>
  );
}
