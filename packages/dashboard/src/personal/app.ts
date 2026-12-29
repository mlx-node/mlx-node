/**
 * Personal in the running app: what it takes from the chat service, the engine, the web settings and MAIN, and what it
 * gives back to them. An error of Personal stays here: the rest of the app starts, works and quits without it.
 */

import type { EndpointReader } from '../chat/agent/endpoint.js';
import { sampleDarwinHostPressure } from '../chat/agent/memory-guard.js';
import type { ProvidersService } from '../chat/providers/service.js';
import type { ChatService } from '../chat/service.js';
import type { ImagesService } from '../images/service.js';
import type { LiveWatcher, RuntimeGovernorPressure } from '../live.js';
import { LocalMonitorChecker, type MonitorCheckerOptions } from './monitor/checker.js';
import type { PersonalMainPort, PersonalNotices } from './ports.js';
import { type PersonalDeps, PersonalService } from './service.js';

/** A quit gives the runs, the agent and the store this long; what is left after it ends with the process. */
const CLOSE_MAX_MS = 3_000;

export interface PersonalAppParts {
  chat: ChatService;
  providers: ProvidersService;
  images: Pick<ImagesService, 'isBusy'>;
  notices: PersonalNotices;
  main: PersonalMainPort | null;
  dir: string;
  homeDir: string;
  readEndpoint: EndpointReader;
  live: Pick<LiveWatcher, 'readNow'>;
  /** The engine of another computer answers. */
  isEngineElsewhere: () => boolean;
  /** Tests: the clock of Personal, the memory of the computer, and the web of its monitors. */
  tests?: PersonalTests;
}

export interface PersonalTests extends Pick<PersonalDeps, 'now' | 'every' | 'computerZone'> {
  hostPressure?: () => Promise<RuntimeGovernorPressure | null>;
  web?: Pick<MonitorCheckerOptions, 'online' | 'request' | 'web'>;
}

/** Null when Personal cannot be made: its routes then answer 404. */
export function createPersonal(parts: PersonalAppParts): PersonalService | null {
  const { chat, tests = {} } = parts;
  try {
    const { web, hostPressure, ...clock } = tests;
    const service = new PersonalService({
      ...clock,
      dir: parts.dir,
      homeDir: parts.homeDir,
      thread: chat.threadHost,
      runs: chat.runHost,
      notices: parts.notices,
      main: parts.main,
      checker: (budget) =>
        new LocalMonitorChecker({
          providers: parts.providers,
          budget,
          folderRules: chat.folderRules,
          ...(tests.now === undefined ? {} : { now: tests.now }),
          ...web,
        }),
      engine: {
        endpoint: parts.readEndpoint,
        remote: parts.isEngineElsewhere,
        state: () => chat.state(),
        pressure: () => pressureOf(parts.live, hostPressure),
        pictures: () => parts.images.isBusy(),
        views: () => chat.buildsView(),
      },
      ready: () => Promise.all([parts.providers.settled(), chat.accountsReady()]),
      webRules: () => chat.webRules(),
      startModel: () => chat.newChatModel(),
      engineElsewhere: parts.isEngineElsewhere,
      sources: () => chat.personalAccounts(),
      sourceGap: (source) => chat.personalGap(source),
      secrets: () => chat.knownSecrets(),
      changed: (state) => chat.personalChanged(state),
      onFault: fault,
    });
    chat.attachPersonal({
      agent: service.agent,
      events: service.events,
      state: () => service.state(),
      prompt: (text) => service.prompt({ text, pasted: [], about: null }, false),
    });
    return service;
  } catch {
    fault('start');
    return null;
  }
}

/** Opens the store and begins the work, after the start of the app. */
export function openPersonal(service: PersonalService): void {
  setImmediate(() => void service.open().catch(() => fault('open')));
}

/** Before the agent of Personal stops, so a run that the quit ends waits for the next start. */
export async function closePersonal(service: PersonalService | null): Promise<void> {
  if (service === null) return;
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<void>((resolve) => (timer = setTimeout(resolve, CLOSE_MAX_MS)));
  await Promise.race([service.close().catch(() => fault('close')), late]);
  clearTimeout(timer);
}

async function macPressure(): Promise<RuntimeGovernorPressure | null> {
  return (await sampleDarwinHostPressure())?.pressure ?? null;
}

/** The worst that a running engine of this computer tells. With no model in memory it tells nothing: then macOS does. */
export async function pressureOf(
  live: Pick<LiveWatcher, 'readNow'>,
  hostPressure = macPressure,
): Promise<RuntimeGovernorPressure | null> {
  const { processes } = await live.readNow();
  const told = processes.flatMap((row) =>
    row.status === 'running' && row.governor !== null ? [row.governor.pressure] : [],
  );
  if (told.length === 0) return hostPressure();
  return (['critical', 'warning', 'normal'] as const).find((level) => told.includes(level)) ?? null;
}

/** `where` is a fixed name of a step: an error can quote a note or a page, so nothing of it is told. */
function fault(where: string): void {
  console.error(`[mlx] Personal: a step failed (${where}).`);
}
