import { Download, Info, Power, RotateCcw, TriangleAlert, X, type LucideIcon } from 'lucide-react';
import { useState, type ReactElement, type ReactNode } from 'react';

import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { Button } from '../../components/arc/button/button';
import { mutate } from '../../lib/api';
import { fill } from '../../lib/chat-strings';
import { errMessage } from '../../lib/errors';
import {
  partsOf,
  partsProgress,
  pausePartDownloads,
  startPartDownloads,
  type PartDownloads,
} from '../../lib/images/downloads';
import { modelTitle } from '../../lib/images/families';
import { IMAGES } from '../../lib/images/strings';
import type { ImageFailure, ImagesState, ImageTask } from '../../lib/images/types';
import { useRuntimeLive } from '../../lib/live';
import {
  activeHostName,
  connectRemoteHost,
  deviceKindNoun,
  type RemoteState,
  useRemoteSnapshot,
} from '../../lib/remote';
import { toast } from '../../lib/toast';
import { bytesText } from './bytes';
import styles from './composer.module.css';
import { drawWhenReadyCell, retriedRun, type StoppedRun } from './draft';

const W = IMAGES.notice;

export interface NoticeProps {
  icon: LucideIcon;
  tone?: 'neutral' | 'warning' | 'danger';
  text: string;
  children?: ReactNode;
  onClose?: () => void;
}

/** One line at the top of the box: what stops the words from being drawn, and the one thing to do about it. */
export function Notice({ icon: Icon, tone = 'neutral', text, children, onClose }: NoticeProps): ReactElement {
  return (
    <div className={styles.notice} data-tone={tone} role="status">
      <Icon className={styles.noticeIcon} size={16} strokeWidth={1.75} aria-hidden="true" />
      <span className={styles.noticeText}>{text}</span>
      {children}
      {onClose === undefined ? null : (
        <IconButton label={W.dismiss} icon={<X size={14} strokeWidth={1.75} />} onClick={onClose} />
      )}
    </div>
  );
}

/** What a failed run says. The host's own words, except where a person can do something about it. */
export function failureText(failure: ImageFailure): string {
  return failure.code === 'out_of_memory' ? W.outOfMemory : failure.message;
}

export function FailureNotice({ failure, onRetried }: { failure: ImageFailure; onRetried: (jobId: string) => void }) {
  return (
    <Notice
      icon={TriangleAlert}
      tone="danger"
      text={failureText(failure)}
      onClose={() => void dismissFailure(failure.id)}
    >
      <RetryButton failure={failure} onRetried={onRetried} />
    </Notice>
  );
}

export async function dismissFailure(id: string): Promise<void> {
  try {
    await mutate('DELETE', `/images/failures/${encodeURIComponent(id)}`);
  } catch (error) {
    toast.error(W.failed, { description: errMessage(error) });
  }
}

export function RetryButton({
  failure,
  onRetried,
}: {
  failure: ImageFailure;
  onRetried: (jobId: string) => void;
}): ReactElement {
  const [working, setWorking] = useState(false);
  return (
    <Button
      type="button"
      size="sm"
      loading={working}
      onClick={() => {
        setWorking(true);
        mutate<{ jobId: string }>('POST', `/images/failures/${encodeURIComponent(failure.id)}/retry`)
          .then(
            ({ jobId }) => {
              retriedRun(failure.job.id, jobId);
              onRetried(jobId);
            },
            (error: unknown) => toast.error(W.failed, { description: errMessage(error) }),
          )
          .finally(() => setWorking(false));
      }}
    >
      <RotateCcw size={14} strokeWidth={1.75} aria-hidden="true" />
      {W.again}
    </Button>
  );
}

export function StoppedNotice({
  run: { job, back, held },
  onAgain,
  onClose,
}: {
  run: StoppedRun;
  onAgain: () => void;
  onClose: () => void;
}): ReactElement {
  const started = job.status === 'drawing' || job.status === 'finishing';
  const step = Math.min(job.totalSteps, job.step + 1);
  const text =
    held.length > 1
      ? fill(W.stoppedNextMany, { count: held.length })
      : held.length === 1
        ? W.stoppedNext
        : job.kind === 'variation'
          ? W.stoppedVariation
          : started
            ? fill(back === null ? W.stoppedTitle : W.stopped, { step })
            : back === null
              ? W.stoppedTitleEarly
              : W.stoppedEarly;
  return (
    <Notice icon={Info} text={text} onClose={onClose}>
      <Button type="button" variant="secondary" size="sm" onClick={onAgain}>
        <RotateCcw size={14} strokeWidth={1.75} aria-hidden="true" />
        {W.drawAgain}
      </Button>
    </Notice>
  );
}

/** Another device's engine is in use. It draws no pictures for this one, so the way back is here, not Start. */
function RemoteEngineNotice({ remote }: { remote: RemoteState }): ReactElement {
  const [working, setWorking] = useState(false);
  const device = deviceKindNoun(remote.deviceKind);
  return (
    <Notice icon={Info} tone="warning" text={fill(W.remoteEngine, { device, host: activeHostName(remote) })}>
      <Button
        type="button"
        size="sm"
        loading={working}
        onClick={() => {
          setWorking(true);
          connectRemoteHost({ mode: 'local' })
            .catch((error: unknown) => {
              toast.error(fill(W.useOwnFailed, { device }), { description: errMessage(error) });
            })
            .finally(() => setWorking(false));
        }}
      >
        {fill(W.useOwn, { device })}
      </Button>
    </Notice>
  );
}

/** The engine is off: Start is here, and words in the box are drawn once it is ready. */
export function EngineNotice({ draftKey, hasWords }: { draftKey: string; hasWords: boolean }): ReactElement {
  const live = useRuntimeLive();
  const remote = useRemoteSnapshot();
  const [asked, setAsked] = useState(false);
  const supervisor = live?.supervisor ?? null;
  const starting =
    supervisor?.state === 'starting' || supervisor?.state === 'running' || (asked && supervisor?.state === 'stopped');
  if (remote?.active.mode === 'remote-engine') return <RemoteEngineNotice remote={remote} />;
  if (starting) return <Notice icon={Power} text={hasWords ? W.engineStartingDraw : W.engineStarting} />;
  return (
    <Notice icon={Power} tone="warning" text={W.engineOff}>
      {supervisor === null ? null : (
        <Button
          type="button"
          size="sm"
          onClick={() => {
            setAsked(true);
            drawWhenReadyCell.set(hasWords ? draftKey : null);
            mutate('POST', '/engine/start').catch((error: unknown) => {
              setAsked(false);
              drawWhenReadyCell.set(null);
              toast.error(W.startFailed, { description: errMessage(error) });
            });
          }}
        >
          {W.start}
        </Button>
      )}
    </Notice>
  );
}

/** The model this box needs is not here: its size and Download, then its progress. */
export function ModelNotice({
  state,
  task,
  downloads,
}: {
  state: ImagesState;
  task: ImageTask;
  downloads: PartDownloads;
}): ReactElement {
  const progress = partsProgress(partsOf(state, task), downloads);
  const model = modelTitle(state.models[task].name);
  const size = partsOf(state, task)
    .filter((part) => !part.present)
    .reduce((sum, part) => sum + part.sizeBytes, 0);
  const done = fill(IMAGES.setup.progress, {
    done: bytesText(progress.received, progress.total),
    total: bytesText(progress.total),
  });
  if (progress.active) {
    return (
      <Notice icon={Download} text={fill(W.downloading, { model, done })}>
        <Button type="button" variant="secondary" size="sm" onClick={() => void pausePartDownloads()}>
          {W.pause}
        </Button>
      </Notice>
    );
  }
  const start = (): void => void startPartDownloads(state.models[task].missing);
  if (downloads.error !== null) {
    return (
      <Notice icon={TriangleAlert} tone="danger" text={fill(W.downloadFailed, { message: downloads.error })}>
        <Button type="button" size="sm" onClick={start}>
          {W.again}
        </Button>
      </Notice>
    );
  }
  if (downloads.paused) {
    return (
      <Notice icon={Download} text={fill(W.paused, { done })}>
        <Button type="button" size="sm" onClick={start}>
          {W.resume}
        </Button>
      </Notice>
    );
  }
  return (
    <Notice
      icon={Download}
      text={fill(task === 'edit' ? W.needsEdit : W.needsCreate, { model, size: bytesText(size) })}
    >
      <Button type="button" size="sm" onClick={start}>
        {W.download}
      </Button>
    </Notice>
  );
}
