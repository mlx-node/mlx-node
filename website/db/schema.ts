import { sql } from 'void/db';
import { integer, sqliteTable, text } from 'void/schema-d1';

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
