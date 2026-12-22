import { useEffect, useMemo, useRef, useState, type ReactElement } from 'react';
import { useSearchParams } from 'react-router-dom';

import { Placeholder } from '../components/arc-x/placeholder/placeholder';
import { Button } from '../components/arc/button/button';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import { fill } from '../lib/chat-strings';
import { usePartDownloads, type PartDownloads } from '../lib/images/downloads';
import { familiesOf, familyVersions } from '../lib/images/families';
import { outcomeOf, reloadImages, runOf, useImagesData } from '../lib/images/store';
import { IMAGES } from '../lib/images/strings';
import type { ImageRecord, ImagesState } from '../lib/images/types';
import { useRuntimeLive } from '../lib/live';
import { isMacPlatform } from '../lib/platform';
import { useRemoteSnapshot } from '../lib/remote';
import { useCrumbs } from '../shell/crumbs';
import styles from './images.module.css';
import { ImageComposer } from './images/composer';
import {
  boxOfRun,
  boxOnScreen,
  composerRequestCell,
  drawAgain,
  heldCell,
  NEW_DRAFT,
  onHeldStart,
  runDraft,
  stoppedCell,
  varyPicture,
  choicesCell,
  type StoppedRun,
} from './images/draft';
import { Empty } from './images/empty';
import { Gallery } from './images/gallery';
import { ModelsDrawer } from './images/models-drawer';
import { PictureView, type Shown, type Target } from './images/picture-view';
import { Setup } from './images/setup';
import { useKept } from './system-one/kept-state';

/** A run that was just accepted can reach the list a moment after the answer. */
const OPENING_MS = 4_000;

const PICTURE = 'picture';
const RUN = 'drawing';

/** 0 to 100 over the parts now asked for; null when none downloads. */
function downloadPercent(state: ImagesState, downloads: PartDownloads): number | null {
  if (![...downloads.parts.values()].some((part) => part.active)) return null;
  let received = 0;
  let total = 0;
  for (const part of state.parts) {
    const download = downloads.parts.get(part.slug);
    if (download === undefined) continue;
    total += part.sizeBytes;
    received += part.present ? part.sizeBytes : Math.min(part.sizeBytes, download.received);
  }
  return total === 0 ? 0 : Math.floor((received / total) * 100);
}

type Resolved =
  | { view: 'gallery' }
  /** The run is over and this saved picture stands in its place. */
  | { view: 'picture'; shown: Shown; moved?: ImageRecord };

const GALLERY: Resolved = { view: 'gallery' };

function resolve(
  state: ImagesState,
  pictureId: string | null,
  runId: string | null,
  stopped: StoppedRun | null,
  openedAt: number,
): Resolved {
  if (pictureId !== null) {
    const record = state.images.find((item) => item.id === pictureId);
    return record === undefined ? GALLERY : { view: 'picture', shown: { kind: 'picture', record } };
  }
  if (runId === null) return GALLERY;
  const job = state.jobs.find((item) => item.id === runId);
  if (job !== undefined) return { view: 'picture', shown: { kind: 'run', job } };
  const outcome = outcomeOf(runId);
  if (outcome === undefined) {
    return Date.now() - openedAt < OPENING_MS ? { view: 'picture', shown: { kind: 'opening' } } : GALLERY;
  }
  if (outcome.kind === 'done') {
    const { record } = outcome;
    return { view: 'picture', shown: { kind: 'picture', record }, moved: record };
  }
  const { openId } = boxOfRun(outcome.job);
  const parent = openId === null ? undefined : state.images.find((item) => item.id === openId);
  if (parent !== undefined) return { view: 'picture', shown: { kind: 'picture', record: parent }, moved: parent };
  if (outcome.kind === 'failed') {
    const failure = state.failures.find((item) => item.id === outcome.failure.id);
    return failure === undefined ? GALLERY : { view: 'picture', shown: { kind: 'failed', failure } };
  }
  return stopped?.job.id === runId ? { view: 'picture', shown: { kind: 'stopped', run: stopped } } : GALLERY;
}

function Loading(): ReactElement {
  useCrumbs([{ label: IMAGES.title }]);
  return (
    <div className={styles.loading} aria-busy="true">
      {Array.from({ length: 4 }, (_, index) => (
        <Placeholder key={index} height={220} radius="panel" />
      ))}
    </div>
  );
}

function Message({ title, text, onRetry }: { title: string; text: string; onRetry?: () => void }): ReactElement {
  useCrumbs([{ label: IMAGES.title }]);
  return (
    <div className={styles.message}>
      <EmptyState
        title={title}
        description={text}
        action={
          onRetry === undefined ? undefined : (
            <Button type="button" variant="secondary" size="md" onClick={onRetry}>
              {IMAGES.loadAgain}
            </Button>
          )
        }
      />
    </div>
  );
}

function Pictures({ state, downloads }: { state: ImagesState; downloads: PartDownloads }): ReactElement {
  useCrumbs([{ label: IMAGES.title }]);
  const [params, setParams] = useSearchParams();
  const [drawer, setDrawer] = useState(false);
  const [stopped] = useKept(stoppedCell);
  const [held] = useKept(heldCell);
  const pictureId = params.get(PICTURE);
  const runId = params.get(RUN);

  const opened = useRef({ id: runId, at: Date.now() });
  if (opened.current.id !== runId) opened.current = { id: runId, at: Date.now() };
  const resolved = resolve(state, pictureId, runId, stopped, opened.current.at);
  const shown = resolved.view === 'picture' ? resolved.shown : null;
  const moved = resolved.view === 'picture' ? resolved.moved : undefined;
  const opening = shown?.kind === 'opening';

  const go = (target: Target | null, replace = false): void => {
    const next: Record<string, string> =
      target === null ? {} : 'recordId' in target ? { [PICTURE]: target.recordId } : { [RUN]: target.jobId };
    setParams(next, { replace });
  };
  const latest = useRef({ go, pictureId, runId });
  latest.current = { go, pictureId, runId };

  // The address follows what is shown, so Back and a reload come to the same place.
  const movedId = moved?.id ?? null;
  const lost = resolved.view === 'gallery' && (pictureId !== null || runId !== null);
  useEffect(() => {
    if (movedId !== null) latest.current.go({ recordId: movedId }, true);
    else if (lost) latest.current.go(null, true);
  }, [movedId, lost]);

  const [, wake] = useState(0);
  useEffect(() => {
    if (!opening) return;
    const timer = setTimeout(() => wake((count) => count + 1), OPENING_MS + 50);
    return () => clearTimeout(timer);
  }, [opening, runId]);

  useEffect(
    () =>
      onHeldStart((from, to) => {
        const now = latest.current;
        const cameFrom = now.pictureId === null ? now.runId : (runOf(now.pictureId)?.job.id ?? null);
        if (cameFrom === from) now.go({ jobId: to }, true);
      }),
    [],
  );

  const families = useMemo(() => familiesOf(state.images), [state.images]);
  const familyId =
    shown?.kind === 'picture' ? shown.record.familyId : shown?.kind === 'run' ? shown.job.familyId : null;
  const tile = familyId ?? runId;
  const cameFrom = useRef<string | null>(null);
  useEffect(() => {
    if (shown !== null) cameFrom.current = tile;
  });

  const openRun = (jobId: string): void => {
    composerRequestCell.set('focus');
    go({ jobId }, shown !== null);
  };
  // A run that has to wait is a tile of the gallery; one that draws at once takes the stage.
  const onRun = (jobId: string): void => {
    if (shown !== null || !state.jobs.some((job) => job.id !== jobId)) openRun(jobId);
  };
  const vary = (record: ImageRecord): void => {
    void varyPicture(record.id, record.speed ?? choicesCell.get().speed).then((jobId) => {
      if (jobId !== null) openRun(jobId);
    });
  };

  const downloading = downloadPercent(state, downloads);
  const running = state.jobs.find((job) => job.status !== 'waiting') ?? null;
  const openModels = (): void => setDrawer(true);
  const shared = { state, downloads, onRun, onModels: openModels };
  const drawerView = <ModelsDrawer open={drawer} onOpenChange={setDrawer} state={state} downloads={downloads} />;

  if (shown !== null) {
    const run = shown.kind === 'run' ? shown.job : null;
    const record = shown.kind === 'picture' ? shown.record : null;
    const jobs = state.jobs.filter((job) => job.id === run?.id || (familyId !== null && job.familyId === familyId));
    const inFamily = jobs.find((job) => job.status !== 'waiting') ?? null;
    const ids = new Set(jobs.map((job) => job.id));
    const stoppable = run ?? (record === null ? null : inFamily);
    const stops = stoppable === null ? null : { job: stoppable, back: boxOnScreen(stoppable, record) };
    return (
      <>
        <PictureView
          state={state}
          shown={shown}
          versions={familyId === null ? [] : familyVersions(state.images, familyId)}
          jobs={jobs}
          held={held.filter((item) => ids.has(item.afterJobId))}
          onPick={(target) => go(target, true)}
          onBack={() => go(null)}
          onVary={vary}
          onAgain={() => {
            void drawAgain().then((jobId) => {
              if (jobId !== null) openRun(jobId);
            });
          }}
          onRun={openRun}
          composer={
            <ImageComposer
              {...shared}
              draftKey={record !== null ? record.familyId : run !== null ? runDraft(run.id) : NEW_DRAFT}
              openId={record?.id ?? null}
              openSeed={record?.seed ?? null}
              follows={run}
              stops={stops}
              failure={
                record === null
                  ? null
                  : (state.failures.find((failure) => failure.job.familyId === record.familyId) ?? null)
              }
            />
          }
        />
        {drawerView}
      </>
    );
  }

  const composer = (
    <ImageComposer
      {...shared}
      draftKey={NEW_DRAFT}
      openId={null}
      openSeed={families[0]?.newest.seed ?? null}
      follows={null}
      stops={running === null ? null : { job: running, back: { key: NEW_DRAFT, openId: null } }}
      failure={null}
    />
  );
  if (families.length === 0 && state.jobs.length === 0 && state.failures.length === 0) {
    return (
      <>
        <Empty downloading={downloading} onModels={() => setDrawer(true)} composer={composer} />
        {drawerView}
      </>
    );
  }
  return (
    <>
      <Gallery
        state={state}
        downloading={downloading}
        cameFrom={cameFrom.current}
        onOpen={(target) => go(target)}
        onRun={onRun}
        onModels={() => setDrawer(true)}
        composer={composer}
      />
      {drawerView}
    </>
  );
}

export default function Images(): ReactElement {
  const { state, error, reload } = useImagesData();
  const downloads = usePartDownloads(state);

  // The stream carries runs and pictures. Whether the engine runs and which model is loaded come with the state alone.
  const live = useRuntimeLive();
  const source = useRemoteSnapshot()?.active.mode ?? '';
  const engine = live === undefined ? source : `${source}:${live.status}:${live.supervisor?.state ?? ''}`;
  const first = state?.jobs[0];
  const line =
    first === undefined
      ? ''
      : `${first.task}:${first.status === 'waiting' || first.status === 'loading' || first.status === 'rewriting'}`;
  const seen = useRef({ engine, line });
  useEffect(() => {
    if (seen.current.engine === engine && seen.current.line === line) return;
    seen.current = { engine, line };
    reloadImages();
  }, [engine, line]);

  const needsSetup =
    state !== null &&
    !state.models.create.ready &&
    !state.models.edit.ready &&
    state.jobs.length === 0 &&
    state.failures.length === 0 &&
    state.images.every((record) => record.kind === 'import');
  const noBox = state !== null && (needsSetup || !state.supported);
  useEffect(() => {
    document.title = `${IMAGES.title} — Portato`;
  }, []);
  useEffect(() => {
    if (noBox) composerRequestCell.set(null);
  }, [noBox]);

  if (state === null) {
    return error === null ? <Loading /> : <Message title={IMAGES.loadFailed} text={error} onRetry={reload} />;
  }
  if (!state.supported) {
    return (
      <Message
        title={IMAGES.unsupportedTitle}
        text={fill(isMacPlatform() ? IMAGES.unsupported.mac : IMAGES.unsupported.other, { gb: state.minMemoryGb })}
      />
    );
  }
  if (needsSetup) return <Setup state={state} downloads={downloads} />;
  return <Pictures state={state} downloads={downloads} />;
}
