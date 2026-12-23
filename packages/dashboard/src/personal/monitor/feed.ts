/** A look at a feed, or at the feed a web page names: an entry nobody has seen is a change. */

import type { MonitorLook, MonitorNews } from '../ports.js';
import type { PersonalSource } from '../types.js';
import { type Failed, failed, siteFailure } from './failure.js';
import { entryText, type Feed, type FeedEntry, feedOfPage, readFeed } from './feed-reader.js';
import type { LookContext } from './page.js';
import { readValidators, type SiteText, writeValidators } from './site-reader.js';
import { addressKey, changeData, firstData, namesOf, quoted, readSeen, shortHash, strings } from './text.js';

const SEEN_VERSION = 1;
/** More than a feed may have entries, so an entry on the page is never forgotten. */
const MAX_KNOWN = 1_200;
const MAX_SOURCES = 12;
const ACCEPT =
  'application/rss+xml, application/atom+xml, application/feed+json, application/xml;q=0.9, text/xml;q=0.9, text/html;q=0.5';
const TYPES: ReadonlySet<string> = new Set([
  'application/rss+xml',
  'application/atom+xml',
  'application/feed+json',
  'application/rdf+xml',
  'application/x-rss+xml',
  'application/xml',
  'text/xml',
  'application/json',
  'text/json',
  'application/octet-stream',
  // A server that names no type.
  '',
]);

export const NO_FEED = 'There is no feed at this address.';

export async function lookAtFeed(
  target: { url: string },
  seen: string | null,
  context: LookContext,
): Promise<MonitorLook> {
  const of = shortHash(target.url);
  const known = readSeen(seen, SEEN_VERSION, of);
  const read = (address: string): ReturnType<LookContext['reader']['read']> =>
    context.reader.read({
      address,
      timeoutMs: context.timeoutMs,
      signal: context.signal,
      accept: ACCEPT,
      types: TYPES,
      known: readValidators(known),
    });
  let reply = await read(target.url);
  let feed = feedIn(reply);
  if (reply.type === 'text' && feed === null) {
    const named = feedOfPage(reply.text, reply.url);
    if (named === null) return noFeed(reply);
    reply = await read(named);
    feed = feedIn(reply);
  }
  if (reply.type === 'failed') return reply;
  // Only a feed was ever remembered, so it is the feed that has not changed.
  if (reply.type === 'unchanged') return { type: 'same', seen: seen! };
  if (feed === null) return noFeed(reply);
  // The cut can go through the last one, and then its id is not there.
  if (reply.isCut) feed.entries.pop();

  const keys = entryKeys(feed.entries);
  const before = new Set(strings(known?.known));
  const write = (): string => seenText(of, reply, keys, before);
  const title = feed.title ?? new URL(target.url).hostname;
  const page: PersonalSource = { title, url: target.url.trim() };
  if (known === null) {
    return { type: 'first', seen: write(), title: feed.title, now: firstNews(feed, page) };
  }
  const isNew = newEntries(keys, before);
  // Of a feed that was cut, an old entry comes into the first part when a newer one gets shorter or goes away.
  if (known.cut === true && isNew.includes(false)) isNew.fill(false, isNew.lastIndexOf(false));
  const fresh = feed.entries.filter((_, i) => isNew[i]);
  if (fresh.length === 0) return { type: 'same', seen: write() };
  const old = feed.entries.filter((_, i) => !isNew[i]);
  return { type: 'news', seen: write(), news: entryNews(fresh, old, page) };
}

/** Half a JSON feed cannot be read at all. */
function noFeed({ isCut, text }: SiteText): Failed {
  return isCut && text.trimStart().startsWith('{') ? siteFailure('too-big') : failed('no-feed', NO_FEED);
}

function feedIn(reply: Awaited<ReturnType<LookContext['reader']['read']>>): Feed | null {
  return reply.type === 'text' ? readFeed(reply.text, reply.url) : null;
}

interface EntryKey {
  id: string;
  /** Null for an entry with no link, or with one that another entry has too. */
  link: string | null;
}

function entryKeys(entries: readonly FeedEntry[]): EntryKey[] {
  const links = entries.map((entry) => (entry.url === null ? null : addressKey(entry.url)));
  const counts = new Map<string | null, number>();
  for (const link of links) counts.set(link, (counts.get(link) ?? 0) + 1);
  return entries.map((entry, i) => {
    const link = links[i];
    const alone = link !== null && counts.get(link) === 1;
    const id = entry.id ?? (alone ? link : `${link ?? ''}\n${entry.title}\n${entry.at ?? ''}`);
    return { id: shortHash(`i:${id}`), link: alone ? shortHash(`l:${link}`) : null };
  });
}

/** Which entries nobody has seen. */
function newEntries(keys: readonly EntryKey[], before: ReadonlySet<string>): boolean[] {
  // Not one id is known: the site gives its old entries new ids, and then their links tell what is new.
  const byLink = keys.length >= 3 && keys.every(({ id }) => !before.has(id));
  const listed = new Set<string>();
  return keys.map(({ id, link }) => {
    // A broken feed can list one entry twice.
    if (before.has(id) || listed.has(id)) return false;
    listed.add(id);
    return !(byLink && link !== null && before.has(link));
  });
}

/** The entries of now first, then the ones that left the feed, as far as they fit. */
function seenText(of: string, reply: SiteText, keys: readonly EntryKey[], before: ReadonlySet<string>): string {
  const known = new Set<string>();
  for (const key of keys) {
    known.add(key.id);
    if (key.link !== null) known.add(key.link);
  }
  for (const key of before) {
    if (known.size >= MAX_KNOWN) break;
    known.add(key);
  }
  const { validators, isCut } = reply;
  return JSON.stringify({ v: SEEN_VERSION, of, ...writeValidators(validators), known: [...known], cut: isCut });
}

// ---- Words -------------------------------------------------------------------------------------------------------

function titleOf(entry: FeedEntry): string {
  return entry.title === '' ? entryText(entry.body, 80) || 'An entry without a title' : entry.title;
}

function entryRow(entry: FeedEntry, textChars: number): string {
  const lines = [`- ${quoted(titleOf(entry), 200)}`];
  if (entry.at !== null) lines[0] += `, ${new Date(entry.at).toISOString().slice(0, 16).replace('T', ' ')} UTC`;
  if (entry.url !== null) lines.push(`  ${entry.url}`);
  const text = textChars === 0 ? '' : entryText(entry.body, textChars);
  if (text !== '') lines.push(`  ${text}`);
  return lines.join('\n');
}

function sourcesOf(entries: readonly FeedEntry[], page: PersonalSource): PersonalSource[] {
  const sources = entries.flatMap((entry) => (entry.url === null ? [] : [{ title: titleOf(entry), url: entry.url }]));
  return sources.length === 0 ? [page] : sources.slice(0, MAX_SOURCES);
}

function firstNews(feed: Feed, page: PersonalSource): MonitorNews {
  const rows = feed.entries.length === 0 ? ['- The feed has no entries.'] : feed.entries.map((e) => entryRow(e, 200));
  return {
    slot: shortHash(rows.join('\n')),
    summary: `First look at ${quoted(page.title, 100)}.`,
    data: firstData({ head: `Feed: ${quoted(page.title, 160)}`, rows }),
    sources: sourcesOf(feed.entries, page),
  };
}

function entryNews(fresh: readonly FeedEntry[], old: readonly FeedEntry[], page: PersonalSource): MonitorNews {
  const changed = fresh.map((entry) => entryRow(entry, 500));
  const before = old.slice(0, 10).map((entry) => entryRow(entry, 0));
  const count = fresh.length === 1 ? 'One new entry' : `${fresh.length} new entries`;
  return {
    slot: shortHash(changed.join('\n')),
    summary: `${count}: ${namesOf(fresh.map(titleOf), 2)}.`,
    data: changeData({
      head: `Feed: ${quoted(page.title, 160)}`,
      changed,
      before: before.length === 0 ? ['- No entry of now was there at the last look.'] : before,
    }),
    sources: sourcesOf(fresh, page),
  };
}
