import { useEffect, useRef, useSyncExternalStore } from 'react';
import { useLocation } from 'react-router-dom';

import { getTransportUp, subscribeConnection } from '../lib/connection';
import { useImageJobs } from '../lib/images/store';
import type { ImageJob } from '../lib/images/types';
import { useRuntimeLive } from '../lib/live';
import { usePersonal } from '../lib/personal/state';
import { type RemoteState, useRemoteState } from '../lib/remote';
import type { DownloadsResponse, EngineStatus } from '../lib/types';
import { useJson } from '../lib/use-api';
import { chatActivity, useChatHost } from '../pages/chat/use-chat-host';

export interface ShellStatus {
  /** undefined = no live snapshot yet. */
  engine: EngineStatus | undefined;
  /** First running process. */
  primary: { port: number; modelCount: number; inFlight: number } | null;
  /** Downloads in state running or committing; null before the first answer. */
  runningDownloads: number | null;
  /** RPC port up. */
  connected: boolean;
  /** Chat and Work turns that run, and conversations that wait for the user; null before the first host state. */
  chat: { running: number; waiting: number } | null;
  /** The picture run that draws now; null when none does. Optional as `remote` is. */
  image?: ImageJob | null;
  /** `isMissing`: the runtime has no Personal. Null before its first state. Optional as `remote` is. */
  personal?: { isMissing: boolean; needs: number; unread: number } | null;
  /** Remote access state when available from the desktop app; optional so local fixtures stay minimal. */
  remote?: RemoteState | null;
}

/** Live status from the pushed live channel; downloads reload on navigation and window focus. No timer. */
export function useShellStatus(): ShellStatus {
  const live = useRuntimeLive();
  const downloads = useJson<DownloadsResponse>('/downloads');
  const { pathname } = useLocation();
  const { reload } = downloads;

  const lastPath = useRef(pathname);
  useEffect(() => {
    if (lastPath.current === pathname) return;
    lastPath.current = pathname;
    reload();
  }, [pathname, reload]);

  useEffect(() => {
    window.addEventListener('focus', reload);
    return () => window.removeEventListener('focus', reload);
  }, [reload]);

  const running = live?.processes.find((process) => process.status === 'running');
  const primary =
    running === undefined
      ? null
      : {
          port: running.port,
          modelCount: running.models.length,
          inFlight: running.models.reduce((sum, model) => sum + model.inFlight, 0),
        };
  const jobs = downloads.data?.jobs;
  const runningDownloads =
    jobs === undefined ? null : jobs.filter((job) => job.state === 'running' || job.state === 'committing').length;
  const connected = useSyncExternalStore(subscribeConnection, getTransportUp, getTransportUp);
  const chat = chatActivity(useChatHost());
  const image = useImageJobs().find((job) => job.status !== 'waiting') ?? null;
  const { state, isMissing } = usePersonal();
  const personal =
    state === null && !isMissing ? null : { isMissing, needs: state?.needs ?? 0, unread: state?.unread.length ?? 0 };
  const remote = useRemoteState().data;
  return { engine: live?.status, primary, runningDownloads, connected, chat, image, personal, remote };
}
