/**
 * What `job_data` gives a background run: everything that comes from outside the app and the user. It is a tool result
 * and never a part of the prompt, so a page can never speak as the app.
 */

import { capBytes } from '../chat/web/normalize.js';
import type { DayClock } from './day-words.js';
import { sentence } from './gate.js';
import type { MessageRow, MonitorNews } from './ports.js';
import type { MonitorTarget } from './types.js';
import { momentLabel } from './zone-time.js';

/** The tool's first line needs a little room under its limit of 16,000 bytes. */
const PART_BYTES = 15_000;
const REPORT_CHARS = 3_000;

export const NO_DATA = 'The app has nothing for this job. Go on with what the message says.';

/** What a monitor saw. `first`: its first look, or one the user asked for, with nothing to compare. */
export function monitorData(target: MonitorTarget, news: MonitorNews, first: boolean): string {
  const pages = news.sources.filter((source) => source.url !== null);
  const lines = [
    `Watched: ${watched(target)}`,
    first ? 'First look: nothing to compare with. What is there now:' : `Changed: ${sentence(news.summary)}`,
    news.data.trim(),
  ];
  if (pages.length > 0) lines.push('', 'Pages:', ...pages.map((page) => `- ${page.title}: ${page.url}`));
  return lines.join('\n');
}

function watched(target: MonitorTarget): string {
  switch (target.type) {
    case 'page':
    case 'feed':
      return `the ${target.type} ${target.url}`;
    case 'search':
      return `the web search "${target.query}"`;
    case 'folder':
      return `the folder ${target.path}`;
  }
}

export function toldLastTime(message: MessageRow | null, clock: DayClock): string {
  if (message === null) return 'Told last time: nothing yet.';
  const lines = [`Told last time (${momentLabel(message.at, clock.zone)}): ${message.text}`];
  if (message.question !== null) lines.push(`You asked: ${message.question}`);
  if (message.reply !== null) lines.push(`The user answered: ${message.reply}`);
  if (message.report !== null) {
    const { report } = message;
    lines.push(`Your report: ${report.length > REPORT_CHARS ? `${report.slice(0, REPORT_CHARS)}…` : report}`);
  }
  return lines.join('\n');
}

/** The text in parts that fit one tool result, cut at line ends where a line fits. */
export function inParts(text: string): string[] {
  const parts: string[] = [];
  let rows: string[] = [];
  let bytes = 0;
  const close = (): void => {
    if (rows.length > 0) parts.push(rows.join('\n'));
    rows = [];
    bytes = 0;
  };
  for (const line of text.split('\n')) {
    let rest = line;
    let size = Buffer.byteLength(rest) + 1;
    if (bytes + size > PART_BYTES) close();
    while (size > PART_BYTES) {
      const head = capBytes(rest, PART_BYTES - 1);
      parts.push(head);
      rest = rest.slice(head.length);
      size = Buffer.byteLength(rest) + 1;
    }
    rows.push(rest);
    bytes += size;
  }
  close();
  return parts;
}
