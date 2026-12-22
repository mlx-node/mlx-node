/**
 * The looks of the monitors: code that looks at one page, topic, feed or folder and says what differs from the last
 * look. No model, no write. What was seen is one JSON text of this folder's own; a text it does not know, or one of
 * another target, reads as a first look.
 */

import { type HttpTextReply, httpDirectText } from '../../chat/web/http.js';
import type { WebDeps } from '../../chat/web/tools.js';
import { fetchAllowed, forwardedAddress } from '../../chat/web/url-policy.js';
import type { WorkFolderRules } from '../../chat/work-folder.js';
import type { MonitorChecker, MonitorLook } from '../ports.js';
import type { MonitorTarget } from '../types.js';
import { failed, SITE_REASONS, stopped } from './failure.js';
import { lookAtFeed } from './feed.js';
import { folderProblem, lookAtFolder } from './folder.js';
import { networkProbe } from './network.js';
import { type LookContext, lookAtPage } from './page.js';
import { NO_PROVIDER, queryProblem, type SearchBudget, type SearchProviders, TopicReader } from './search.js';
import { type DirectRequest, SiteReader } from './site-reader.js';

export { countsAsFailure } from './failure.js';
export { type SearchBudget, searchBudget, SEARCHES_A_DAY, type SearchProviders } from './search.js';

/** One look at a site with all its redirects. */
const LOOK_MS = 30_000;
/** The same while a person waits for the form to answer. */
const TRY_MS = 15_000;
/** A disk that is away can keep a folder waiting for ever. */
const FOLDER_MS = 60_000;
/** The form asks again with each edit, and once more when it is saved. A problem may be gone sooner. */
const REMEMBER_MS = 60_000;
const REMEMBER_PROBLEM_MS = 10_000;
/** Longer than a try: other looks at the same host may come first. Past it the target gets the benefit of the doubt. */
const PROBLEM_MS = 25_000;
const MAX_REMEMBERED = 20;

export interface MonitorCheckerOptions {
  providers: SearchProviders;
  /** {@link searchBudget} over a value of the store. */
  budget: SearchBudget;
  /** The folder rule of Work. */
  folderRules: WorkFolderRules;
  now?: () => number;
  /** Whether this computer is on the internet. */
  online?: () => Promise<boolean>;
  /** Test server in place of the web. */
  request?: DirectRequest;
  /** Fake search providers of a test or the dev harness. */
  web?: WebDeps;
}

/** Codes of a site that can pass by themselves: they do not make a target wrong. */
function isPassing(code: string): boolean {
  return ['offline', 'stopped', 'http-429', 'error'].includes(code) || code.startsWith('http-5');
}

export class LocalMonitorChecker implements MonitorChecker {
  private readonly reader: SiteReader;
  private readonly topics: TopicReader;
  private readonly folderRules: WorkFolderRules;
  private readonly now: () => number;
  private readonly tried = new Map<string, { until: number; problem: Promise<string | null> }>();

  constructor(options: MonitorCheckerOptions) {
    const now = options.now ?? Date.now;
    const online = options.online ?? networkProbe();
    const request: DirectRequest = options.request ?? ((input): Promise<HttpTextReply> => httpDirectText(input));
    this.now = now;
    this.folderRules = options.folderRules;
    this.reader = new SiteReader({ request, now, online });
    this.topics = new TopicReader({
      providers: options.providers,
      budget: options.budget,
      now,
      online,
      web: options.web,
    });
  }

  async look(target: MonitorTarget, seen: string | null, signal: AbortSignal): Promise<MonitorLook> {
    try {
      return await unlessAborted(() => this.lookAt(target, seen, signal, LOOK_MS), signal);
    } catch {
      return signal.aborted ? stopped() : failed('error', 'The check did not work.');
    }
  }

  private lookAt(
    target: MonitorTarget,
    seen: string | null,
    signal: AbortSignal,
    timeoutMs: number,
  ): Promise<MonitorLook> {
    const { reader, now } = this;
    const context: LookContext = { reader, timeoutMs, signal };
    switch (target.type) {
      case 'page':
        return lookAtPage(target, seen, context);
      case 'feed':
        return lookAtFeed(target, seen, context);
      case 'search':
        return this.topics.look(target, seen, signal);
      case 'folder':
        return withTime(
          lookAtFolder(target, seen, { rules: this.folderRules, now, signal }),
          FOLDER_MS,
          failed('timeout', 'The folder takes too long to read.'),
        );
    }
  }

  async problem(target: MonitorTarget, by: 'person' | 'agent'): Promise<string | null> {
    try {
      switch (target.type) {
        case 'page':
        case 'feed':
          return (
            addressProblem(target.url) ??
            (by === 'person' ? await withTime(this.tryOnce(target), PROBLEM_MS, null) : null)
          );
        case 'search':
          return queryProblem(target.query) ?? (await withTime(this.providerProblem(), TRY_MS, null));
        case 'folder':
          // The first read of a folder can open a window of the system: only while the person is there.
          return await withTime(folderProblem(target.path, this.folderRules, by === 'person'), TRY_MS, null);
      }
    } catch {
      return null;
    }
  }

  private async providerProblem(): Promise<string | null> {
    return (await this.topics.provider()) === 'none' ? NO_PROVIDER : null;
  }

  /** The answer of a site to one read, kept for a minute. */
  private tryOnce(target: Extract<MonitorTarget, { url: string }>): Promise<string | null> {
    const key = `${target.type} ${target.url}`;
    const known = this.tried.get(key);
    const left = (known?.until ?? 0) - this.now();
    if (known !== undefined && left > 0 && left <= REMEMBER_MS) return known.problem;
    const problem = this.lookAt({ ...target }, null, new AbortController().signal, TRY_MS).then(
      (look) => (look.type === 'failed' && !isPassing(look.code) ? look.reason : null),
      () => null,
    );
    const entry = { until: this.now() + REMEMBER_MS, problem };
    void problem.then((text) => {
      if (text !== null) entry.until = this.now() + REMEMBER_PROBLEM_MS;
    });
    this.tried.delete(key);
    this.tried.set(key, entry);
    if (this.tried.size > MAX_REMEMBERED) this.tried.delete(this.tried.keys().next().value!);
    return problem;
  }
}

/** What an address says about itself. Nothing is sent. */
function addressProblem(text: string): string | null {
  const address = forwardedAddress(text);
  if (address === '') return 'Write the address of the page.';
  if (!address.includes('://')) return 'Write the whole address, with https:// in front.';
  return fetchAllowed(address) ? null : SITE_REASONS.blocked;
}

/** The look, or a stopped one at once: a read that does not end keeps nobody waiting. */
async function unlessAborted(work: () => Promise<MonitorLook>, signal: AbortSignal): Promise<MonitorLook> {
  if (signal.aborted) return stopped();
  let abort = (): void => {};
  const aborted = new Promise<MonitorLook>((resolve) => {
    abort = () => resolve(stopped());
    signal.addEventListener('abort', abort, { once: true });
  });
  try {
    return await Promise.race([work(), aborted]);
  } finally {
    signal.removeEventListener('abort', abort);
  }
}

async function withTime<T>(work: Promise<T>, ms: number, late: T): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  const timeout = new Promise<T>((resolve) => {
    timer = setTimeout(() => resolve(late), ms);
  });
  try {
    return await Promise.race([work, timeout]);
  } finally {
    clearTimeout(timer);
  }
}
