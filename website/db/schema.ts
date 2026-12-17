import { sql } from 'void/db';
import { index, integer, sqliteTable, text } from 'void/schema-d1';

/** One row per GET of /download. Nothing about the visitor is kept: no IP, no user agent, no cookie. */
export const downloads = sqliteTable('downloads', {
  id: integer('id').primaryKey({ autoIncrement: true }),
  at: text('at')
    .notNull()
    .default(sql`(datetime('now'))`),
  /** mac, windows or linux; null when the route found no build for the visitor (phone, x86, bot). */
  os: text('os'),
  /** The release tag of the file; null when the visitor was sent to the releases page. */
  tag: text('tag'),
  /** `file`: a 302 to a build. `releases`: a 302 to the releases page. */
  target: text('target').notNull(),
});

/**
 * One row for each push address that ended before its 90 days, written in src/push/counter.ts. `id` is the random
 * number inside the sealed address: no token, no address, nothing about the phone or the computer.
 */
export const pushEnded = sqliteTable(
  'push_ended',
  {
    id: text('id').primaryKey(),
    /** Hours since 1970: when it ended. */
    hour: integer('hour').notNull(),
  },
  (table) => [index('push_ended_hour').on(table.hour)],
);

/**
 * The calls of this hour, one row for each phone and for each network that made an address, written in
 * src/push/counter.ts. `id` is a keyed hash that changes every hour: no token and no IP address.
 */
export const pushCounts = sqliteTable('push_counts', {
  id: text('id').primaryKey(),
  /** Hours since 1970. */
  hour: integer('hour').notNull(),
  count: integer('count').notNull(),
});
