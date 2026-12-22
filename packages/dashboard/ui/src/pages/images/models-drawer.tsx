import { Check, Download, Trash2 } from 'lucide-react';
import { useEffect, useRef, useState, type ReactElement } from 'react';

import { ConfirmDialog } from '../../components/arc-x/confirm-dialog/confirm-dialog';
import { PathText } from '../../components/arc-x/path-text/path-text';
import { Badge, type BadgeTone } from '../../components/arc/badge/badge';
import { Button } from '../../components/arc/button/button';
import { Drawer, DrawerContent } from '../../components/arc/drawer/drawer';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { errMessage } from '../../lib/errors';
import {
  isPartPaused,
  optionalParts,
  partsOf,
  partsProgress,
  pausePartDownloads,
  requiredParts,
  sizeOf,
  startPartDownloads,
  type PartDownloads,
} from '../../lib/images/downloads';
import { imageModelLicense, modelTitle } from '../../lib/images/families';
import { reloadImages } from '../../lib/images/store';
import { IMAGES } from '../../lib/images/strings';
import type { ImagePart, ImagesState, ImageTask } from '../../lib/images/types';
import { toast } from '../../lib/toast';
import { bytesText } from './bytes';
import { LicenseNotice } from './license-notice';
import styles from './models-drawer.module.css';
import { PartsBar } from './parts-bar';

const W = IMAGES.drawer;
const TASKS: readonly ImageTask[] = ['create', 'edit'];

const other = (task: ImageTask): ImageTask => (task === 'create' ? 'edit' : 'create');

interface DeletePlan {
  task: ImageTask;
  /** Each one once: a folder filled by hand can hold several parts. */
  folders: string[];
  /** Everything those folders hold. */
  parts: ImagePart[];
  /** Of `parts`, the ones the other model needs, which would have stayed in a folder of their own. */
  extra: ImagePart[];
}

/** A model goes with all of its own parts, and with the shared ones when the other model has nothing here. */
function deletePlan(state: ImagesState, task: ImageTask, unified: boolean): DeletePlan {
  const required = requiredParts(state);
  const otherHasOwn =
    !unified && required.some((part) => part.present && part.tasks.length === 1 && part.tasks[0] === other(task));
  const goes = (part: ImagePart): boolean =>
    !part.optional && (unified || (part.tasks.includes(task) && (part.tasks.length === 1 || !otherHasOwn)));
  const folders = new Set<string>();
  for (const part of required) if (part.present && part.folder !== null && goes(part)) folders.add(part.folder);
  const parts = state.parts.filter((part) => part.present && part.folder !== null && folders.has(part.folder));
  return { task, folders: [...folders], parts, extra: parts.filter((part) => !goes(part)) };
}

type ConfirmDelete =
  | { kind: 'model'; plan: DeletePlan }
  | { kind: 'part'; label: string; folders: string[]; parts: ImagePart[]; extra: ImagePart[] };

/** Whether an optional part's folder can be deleted safely without removing another part's files. */
export function canDeleteOptionalPart(state: ImagesState, part: ImagePart): boolean {
  if (!part.present || part.folder === null || part.deletable === false) return false;
  return !state.parts.some((item) => item.present && item.slug !== part.slug && item.folder === part.folder);
}

function partDeletePlan(state: ImagesState, part: ImagePart): Extract<ConfirmDelete, { kind: 'part' }> {
  if (!canDeleteOptionalPart(state, part) || part.folder === null) {
    return { kind: 'part', label: part.label, folders: [], parts: [], extra: [] };
  }
  const folders = [part.folder];
  const parts = state.parts.filter((item) => item.present && item.folder === part.folder);
  const extra = parts.filter((item) => item.slug !== part.slug);
  return { kind: 'part', label: part.label, folders, parts, extra };
}

function ModelCard({
  state,
  task,
  unified,
  downloads,
  onDelete,
}: {
  state: ImagesState;
  task: ImageTask;
  unified: boolean;
  downloads: PartDownloads;
  onDelete: (plan: DeletePlan, button: HTMLButtonElement) => void;
}): ReactElement {
  const [freeing, setFreeing] = useState(false);
  const model = state.models[task];
  const license = imageModelLicense(model.name);
  const ready = unified ? state.models.create.ready && state.models.edit.ready : model.ready;
  const loaded = unified ? state.models.create.loaded || state.models.edit.loaded : model.loaded;
  const missingSlugs = unified
    ? [...new Set([...state.models.create.missing, ...state.models.edit.missing])]
    : model.missing;
  const plan = deletePlan(state, task, unified);
  const parts = unified ? requiredParts(state) : partsOf(state, task);
  const progress = partsProgress(parts, downloads);
  const cardPaused = downloads.paused || parts.some((part) => isPartPaused(downloads, part.slug));
  const missing = sizeOf(parts.filter((part) => !part.present));
  const own = unified
    ? parts.some((part) => part.present)
    : parts.some((part) => part.present && part.tasks.length === 1);
  const status: { tone: BadgeTone; text: string } = loaded
    ? { tone: 'success', text: W.loaded }
    : ready
      ? { tone: 'neutral', text: W.ready }
      : { tone: 'neutral', text: own ? W.partly : W.missing };
  const note = fill(IMAGES.setup.progress, {
    done: bytesText(progress.received, progress.total),
    total: bytesText(progress.total),
  });

  const free = (): void => {
    setFreeing(true);
    mutate('POST', '/images/unload')
      .then(
        () => toast.success(W.freed),
        (error: unknown) => toast.error(W.freeFailed, { description: errMessage(error) }),
      )
      .finally(() => {
        setFreeing(false);
        reloadImages();
      });
  };

  return (
    <section className={styles.card} aria-label={modelTitle(model.name)}>
      <div className={styles.head}>
        <div className={styles.names}>
          <h3 className={styles.name}>{modelTitle(model.name)}</h3>
          <p className={styles.task}>{unified ? W.taskUnified : W.tasks[task]}</p>
        </div>
        <Badge tone={status.tone} dot={loaded} size="sm">
          {status.text}
        </Badge>
      </div>
      {progress.active ? (
        <PartsBar
          title={unified ? IMAGES.setup.bothBar : IMAGES.setup[task === 'create' ? 'createBar' : 'editBar']}
          note={note}
          value={progress.received}
          total={progress.total}
        />
      ) : null}
      <ul className={styles.parts} aria-label={W.parts}>
        {parts.map((part) => (
          <li key={part.slug} className={styles.part} data-here={part.present ? '' : undefined}>
            <span className={styles.partMark}>
              {part.present ? <Check size={14} strokeWidth={1.75} aria-label={W.partHere} /> : null}
            </span>
            <span className={styles.partName}>
              {part.label}
              {!unified && part.tasks.length > 1 ? <span className={styles.shared}>{W.partShared}</span> : null}
            </span>
            <span className={styles.partSize}>{bytesText(part.sizeBytes)}</span>
          </li>
        ))}
      </ul>
      {license === null ? null : <LicenseNotice license={license} variant="compact" />}
      <div className={styles.actions}>
        {progress.active ? (
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={() => void pausePartDownloads(parts.map((part) => part.slug))}
          >
            {IMAGES.notice.pause}
          </Button>
        ) : ready ? null : (
          <Button type="button" size="sm" onClick={() => void startPartDownloads(missingSlugs)}>
            <Download size={14} strokeWidth={1.75} aria-hidden="true" />
            {cardPaused ? IMAGES.notice.resume : fill(IMAGES.setup.download, { size: bytesText(missing) })}
          </Button>
        )}
        {loaded ? (
          <Button type="button" variant="secondary" size="sm" disabled={freeing} onClick={free}>
            {W.free}
          </Button>
        ) : null}
        {plan.folders.length > 0 && !progress.active ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className={styles.delete}
            onClick={(event) => onDelete(plan, event.currentTarget)}
          >
            <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" />
            {W.delete}
          </Button>
        ) : null}
      </div>
    </section>
  );
}

/** Optional prompt rewriters (PE-T2I / PE-I2I) that expand short prompts before drawing. */
export function RewritersCard({
  state,
  parts,
  downloads,
  onDeletePart,
}: {
  state: ImagesState;
  parts: readonly ImagePart[];
  downloads: PartDownloads;
  onDeletePart: (part: ImagePart, button: HTMLButtonElement) => void;
}): ReactElement {
  const busy = state.jobs.length > 0;
  return (
    <section className={styles.card} aria-label={W.rewritersTitle}>
      <div className={styles.head}>
        <div className={styles.names}>
          <h3 className={styles.name}>{W.rewritersTitle}</h3>
          <p className={styles.task}>{W.rewritersDescription}</p>
        </div>
      </div>
      <ul className={styles.rewriters} aria-label={W.rewritersTitle}>
        {parts.map((part) => {
          const progress = partsProgress([part], downloads);
          const partPaused = isPartPaused(downloads, part.slug);
          const note = fill(IMAGES.setup.progress, {
            done: bytesText(progress.received, progress.total),
            total: bytesText(progress.total),
          });
          const taskText = part.tasks.includes('edit') ? W.rewriterTaskEdit : W.rewriterTaskCreate;
          const deletable = canDeleteOptionalPart(state, part);
          return (
            <li key={part.slug} className={styles.rewriter}>
              <div className={styles.head}>
                <div className={styles.names}>
                  <span className={styles.rewriterName}>{part.label}</span>
                  <span className={styles.rewriterTask}>{taskText}</span>
                </div>
                <div className={styles.rewriterMeta}>
                  <span className={styles.partSize}>{bytesText(part.sizeBytes)}</span>
                  <Badge tone="neutral" size="sm">
                    {part.present ? W.ready : W.missing}
                  </Badge>
                </div>
              </div>
              {progress.active || (partPaused && progress.received > 0) ? (
                <PartsBar title={part.label} note={note} value={progress.received} total={progress.total} />
              ) : null}
              <div className={styles.actions}>
                {progress.active ? (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={() => void pausePartDownloads([part.slug])}
                  >
                    {IMAGES.notice.pause}
                  </Button>
                ) : part.present ? null : (
                  <Button type="button" size="sm" onClick={() => void startPartDownloads([part.slug])}>
                    <Download size={14} strokeWidth={1.75} aria-hidden="true" />
                    {partPaused
                      ? IMAGES.notice.resume
                      : fill(IMAGES.setup.download, { size: bytesText(part.sizeBytes) })}
                  </Button>
                )}
                {part.present && !progress.active ? (
                  deletable ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className={styles.delete}
                      disabled={busy}
                      onClick={(event) => onDeletePart(part, event.currentTarget)}
                    >
                      <Trash2 size={14} strokeWidth={1.75} aria-hidden="true" />
                      {W.delete}
                    </Button>
                  ) : (
                    <span className={styles.rewriterNote}>{W.partSharedFolder}</span>
                  )
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

/** The picture model(s): what is here, what is loaded, and how to get, free or delete them. */
export function ModelsDrawer({
  open,
  onOpenChange,
  state,
  downloads,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  state: ImagesState;
  downloads: PartDownloads;
}): ReactElement {
  const [deleting, setDeleting] = useState<ConfirmDelete | null>(null);
  const unified = state.models.create.name === state.models.edit.name;
  const rewriters = optionalParts(state);
  // The engine frees an idle model by itself, and no event says so.
  useEffect(() => {
    if (open) reloadImages();
  }, [open]);
  const button = useRef<HTMLButtonElement | null>(null);
  // Kept while the dialog closes.
  const last = useRef<ConfirmDelete>({
    kind: 'model',
    plan: { task: 'create', folders: [], parts: [], extra: [] },
  });
  if (deleting !== null) last.current = deleting;
  const current = last.current;
  const deleteLabel = current.kind === 'part' ? current.label : modelTitle(state.models[current.plan.task].name);
  const folders = current.kind === 'part' ? current.folders : current.plan.folders;
  const parts = current.kind === 'part' ? current.parts : current.plan.parts;
  const extra = current.kind === 'part' ? current.extra : current.plan.extra;
  const otherModel =
    current.kind === 'part'
      ? modelTitle(state.models.create.name)
      : modelTitle(state.models[other(current.plan.task)].name);
  const size = bytesText(sizeOf(parts));
  const keepsShared = current.kind === 'model' && !unified && parts.every((part) => part.tasks.length === 1);

  const remove = async (): Promise<void> => {
    if (folders.length === 0) return;
    try {
      await mutate('POST', '/images/delete-folders', { folders });
    } finally {
      reloadImages();
    }
    toast.success(fill(W.deleted, { model: deleteLabel }));
  };

  return (
    <Drawer open={open} onOpenChange={onOpenChange}>
      <DrawerContent side="right" title={W.title} description={unified ? W.descriptionUnified : W.description}>
        <div className={styles.root}>
          {(unified ? (['create'] as const) : TASKS).map((item) => (
            <ModelCard
              key={item}
              state={state}
              task={item}
              unified={unified}
              downloads={downloads}
              onDelete={(which, node) => {
                button.current = node;
                setDeleting({ kind: 'model', plan: which });
              }}
            />
          ))}
          {rewriters.length > 0 ? (
            <RewritersCard
              state={state}
              parts={rewriters}
              downloads={downloads}
              onDeletePart={(part, node) => {
                if (!canDeleteOptionalPart(state, part)) return;
                button.current = node;
                setDeleting(partDeletePlan(state, part));
              }}
            />
          ) : null}
          {downloads.error === null ? null : (
            <p className={styles.error} role="status">
              {fill(IMAGES.notice.downloadFailed, { message: downloads.error })}
            </p>
          )}
          <p className={styles.folder}>
            {W.folder} <PathText path={state.folder} wrap />
          </p>
        </div>
        <ConfirmDialog
          open={deleting !== null}
          onOpenChange={(next) => {
            if (!next) setDeleting(null);
          }}
          title={fill(W.deleteTitle, { model: deleteLabel })}
          description={
            keepsShared && extra.length === 0
              ? fill(W.deleteShared, { size, other: otherModel })
              : fill(W.deleteLast, { size })
          }
          notice={
            extra.length === 0
              ? undefined
              : fill(W.deleteAlso, { parts: extra.map((part) => part.label).join(', '), other: otherModel })
          }
          confirmLabel={W.delete}
          workingLabel={IMAGES.view.deleting}
          successLabel={IMAGES.view.deleted}
          returnFocus={() => button.current}
          onConfirm={remove}
        />
      </DrawerContent>
    </Drawer>
  );
}
