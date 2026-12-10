/**
 * The addresses Chat's `web_fetch` may read: those a user message, a parsed search result or the text of a page read
 * put into this conversation. The provider fetches a page from its own servers, so an address chosen by injected text
 * would carry conversation text to a stranger's server; an address taken whole from a page the provider returned
 * carries only what that page already held. Addresses in snippets, titles or the model's own text never count. The
 * host writes the members to the session's ledger file at every change, and the `mlx_web` server checks each read
 * against that file. `browser_open` reads the same members, plus the bare site names of user messages
 * (`amazon.com`), which may open only as a site's front page: that address carries no conversation text. The tab
 * gets the whole address, fragment included, so `browser_open` takes a fragment only when it was added with it.
 */

import { randomUUID } from 'node:crypto';
import { renameSync, unlinkSync, writeFileSync } from 'node:fs';

import { webGateFileText, type WebGateState } from '../web/gate-file.js';
import { ledgerFileText, normalizeAddress } from '../web/ledger-file.js';

const TRAILING_PUNCTUATION = '.,;:!?)]';

export function isAddressEnd(ch: string): boolean {
  const c = ch.charCodeAt(0);
  if (ch === '<' || ch === '>' || ch === '"' || ch === '`') return true;
  return (
    c <= 32 || c === 0x85 || c === 0xa0 || c === 0x2028 || c === 0x2029 || c === 0x3000 || (c >= 0x2000 && c <= 0x200a)
  );
}

/**
 * Prose punctuation that may end an address in text: dashes, curly quotes and the ellipsis, CJK punctuation and
 * brackets, and full-width punctuation. Not ideographs, kana, Hangul or full-width letters and digits:
 * `https://zh.wikipedia.org/wiki/中文` is one address.
 */
function isProsePunctuation(c: number): boolean {
  return (
    (c >= 0x2010 && c <= 0x2027) ||
    (c >= 0x3000 && c <= 0x3003) ||
    (c >= 0x3008 && c <= 0x3011) ||
    (c >= 0x3014 && c <= 0x301f) ||
    (c >= 0xff00 && c <= 0xff0f) ||
    (c >= 0xff1a && c <= 0xff20) ||
    (c >= 0xff3b && c <= 0xff40) ||
    (c >= 0xff5b && c <= 0xff65) ||
    (c >= 0xffe0 && c <= 0xffef)
  );
}

/** An address end in a user message: {@link isAddressEnd}, or prose punctuation (`打开“https://example.com/docs”`). */
function isUserAddressEnd(ch: string): boolean {
  return isAddressEnd(ch) || isProsePunctuation(ch.charCodeAt(0));
}

/**
 * Without trailing `.,;:!?)]`, except a `)` or `]` that closes a `(` or `[` inside the address. The brackets are
 * counted once: an address can end in thousands of `)`.
 */
function trimUnbalanced(raw: string): string {
  let open = 0;
  let close = 0;
  let openSquare = 0;
  let closeSquare = 0;
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i];
    if (c === '(') open++;
    else if (c === ')') close++;
    else if (c === '[') openSquare++;
    else if (c === ']') closeSquare++;
  }
  let end = raw.length;
  while (end > 0) {
    const last = raw[end - 1]!;
    if (!TRAILING_PUNCTUATION.includes(last)) break;
    if (last === ')') {
      if (close <= open) break;
      close--;
    } else if (last === ']') {
      if (closeSquare <= openSquare) break;
      closeSquare--;
    }
    end--;
  }
  return raw.slice(0, end);
}

/**
 * `raw`, and `raw` without trailing `.,;:!?)]`, and without those but a `)` or `]` that closes a bracket inside it (a
 * Markdown link to `.../Mercury_(planet)`).
 */
function pushAddressForms(raw: string, found: string[]): void {
  found.push(raw);
  let trimmed = raw;
  while (trimmed.length > 0 && TRAILING_PUNCTUATION.includes(trimmed[trimmed.length - 1]!))
    trimmed = trimmed.slice(0, -1);
  if (trimmed !== raw && trimmed !== '') found.push(trimmed);
  const balanced = trimUnbalanced(raw);
  if (balanced !== raw && balanced !== trimmed) found.push(balanced);
}

/**
 * The forms of a prose address of a browser read ({@link pushAddressForms}) and of it cut at its first prose
 * punctuation (`https://github.com/foo/bar，欢迎star。`), each also without one trailing `'`
 * (`fetch('https://api.example.com/v1/users')`): prefixes of what the page wrote.
 */
function pushProseForms(raw: string, found: string[]): void {
  const forms: string[] = [];
  pushAddressForms(raw, forms);
  let cut = 0;
  while (cut < raw.length && !isProsePunctuation(raw.charCodeAt(cut))) cut++;
  if (cut < raw.length) pushAddressForms(raw.slice(0, cut), forms);
  for (const form of forms) {
    found.push(form);
    if (form.endsWith("'")) pushAddressForms(form.slice(0, -1), found);
  }
}

/**
 * Every `http://` or `https://` address in a text, read to the next `isEnd` (white space, `<`, `>`, `"` or back-tick
 * by default), in the forms `pushForms` gives ({@link pushAddressForms} by default).
 */
export function scanAddresses(
  text: string,
  isEnd: (ch: string) => boolean = isAddressEnd,
  pushForms: (raw: string, found: string[]) => void = pushAddressForms,
): string[] {
  const found: string[] = [];
  let i = 0;
  while (i < text.length) {
    const http = text.indexOf('http://', i);
    const https = text.indexOf('https://', i);
    const start = http === -1 ? https : https === -1 ? http : Math.min(http, https);
    if (start === -1) break;
    let end = start;
    while (end < text.length && !isEnd(text[end]!)) end++;
    pushForms(text.slice(start, end), found);
    i = end > start ? end : start + 1;
  }
  return found;
}

/** The prose addresses of a browser read ({@link pushProseForms}). */
function scanProseAddresses(text: string): string[] {
  return scanAddresses(text, isAddressEnd, pushProseForms);
}

/**
 * The index of the `)` that ends a Markdown link destination starting at `at` (just after its `](`), parentheses inside
 * it balanced as CommonMark reads them; null when white space, `<`, `>`, `"`, back-tick or the end comes first.
 */
function linkEnd(text: string, at: number): number | null {
  let depth = 0;
  for (let i = at; i < text.length; i++) {
    const ch = text[i]!;
    if (isAddressEnd(ch)) return null;
    if (ch === '(') depth++;
    else if (ch === ')') {
      if (depth === 0) return i;
      depth--;
    }
  }
  return null;
}

function isWebAddress(text: string, at = 0): boolean {
  return text.startsWith('http://', at) || text.startsWith('https://', at);
}

/**
 * The link destination starting at `at` (just after its `](`), when it is `<…>` or starts with `http(s)://`: `url`
 * is the address it names, exactly, read up to `end`; null when it names none or cannot be read exactly, `end` then
 * being where reading stopped. `<address>)` holds no address end ({@link isAddressEnd}) inside; a plain one is read
 * to its `)` ({@link linkEnd}). Null for any other text after `](`.
 */
function linkDestination(text: string, at: number): { url: string | null; end: number } | null {
  if (text[at] === '<') {
    let i = at + 1;
    while (i < text.length && !isAddressEnd(text[i]!)) i++;
    if (text[i] !== '>' || text[i + 1] !== ')') return { url: null, end: i };
    const dest = text.slice(at + 1, i);
    return { url: isWebAddress(dest) ? dest : null, end: i + 2 };
  }
  if (!isWebAddress(text, at)) return null;
  const end = linkEnd(text, at);
  if (end === null) {
    let stop = at;
    while (stop < text.length && !isAddressEnd(text[stop]!)) stop++;
    return { url: null, end: stop };
  }
  return { url: text.slice(at, end), end: end + 1 };
}

/**
 * An address in angle brackets at `at` (`<http…>`: a page's own, or a link destination whose `](` a cut took), read
 * exactly to its `>`; `url` null when an address end or the end comes first, `end` then being where reading stopped.
 * Null when `at` starts none.
 */
function angledAddress(text: string, at: number): { url: string | null; end: number } | null {
  if (text[at] !== '<' || !isWebAddress(text, at + 1)) return null;
  let i = at + 1;
  while (i < text.length && !isAddressEnd(text[i]!)) i++;
  return text[i] === '>' ? { url: text.slice(at + 1, i), end: i + 1 } : { url: null, end: i };
}

/** Where the prose address starting at `at` ends: at the next address end ({@link isAddressEnd}) or the text's end. */
function proseEnd(text: string, at: number): number {
  let end = at;
  while (end < text.length && !isAddressEnd(text[end]!)) end++;
  return end;
}

/**
 * The characters a `\` before them makes plain text in a browser read: a bracket that pairs with none, a `<` that
 * starts no address.
 */
const READ_ESCAPED = '\\[]<';

/** `text` with the `\` of each escape taken out, and the indexes of the result's characters an escape made plain. */
export function unescapeRead(text: string): { plain: string; escaped: Set<number> } {
  const escaped = new Set<number>();
  if (!text.includes('\\')) return { plain: text, escaped };
  let plain = '';
  for (let i = 0; i < text.length; i++) {
    const next = text[i + 1];
    if (text[i] === '\\' && next !== undefined && READ_ESCAPED.includes(next)) {
      escaped.add(plain.length);
      plain += next;
      i++;
    } else plain += text[i];
  }
  return { plain, escaped };
}

/**
 * The addresses of a browser read's Markdown, in text order: each `http(s)` link destination (`[text](dest)` or
 * `[text](<dest>)`) and each `<http…>` exactly as written, since the tab goes to that one, and every other address by
 * the rule of {@link scanProseAddresses}. A `\` before `\`, `[`, `]` or `<` escapes it: the text is read without that
 * `\`, an escaped bracket pairs with none and an escaped `<` starts no address, as the read's writer escapes them in
 * a link label. A `](` closes a link only when a `[` of its line is left to match it, as CommonMark pairs brackets: a
 * `]` takes the nearest open `[`, and once a link closed no `[` before it opens one. A prose address that has started
 * runs whole to its address end: a `[` inside it opens no link, so a `](` inside it ends it only when a `[` before it
 * opened a label. Link syntax it cannot read exactly adds nothing, nor does a prose address that runs into it; a `]`
 * inside it may close a label opened before it. `headCut`: the text starts where a read part was cut out of the page,
 * so a `](` of its first line that no `[` matches may close a label whose `[` the cut took: it is read as link syntax
 * it cannot read.
 */
export function scanLinkedAddresses(written: string, headCut = false): string[] {
  const { plain: text, escaped } = unescapeRead(written);
  const found: string[] = [];
  // Each `[` not matched yet: false for one inside a prose address or unread link syntax, which opens no link.
  const openers: boolean[] = [];
  let from = 0;
  // The prose address or unread link syntax running at `i`, from `runStart` to `runEnd`.
  let runStart = 0;
  let runEnd = 0;
  let firstLine = headCut;
  let i = 0;
  while (i < text.length) {
    if (i >= runEnd && isWebAddress(text, i)) {
      runStart = i;
      runEnd = proseEnd(text, i);
    }
    const ch = text[i]!;
    if (ch === '\n') {
      openers.length = 0;
      firstLine = false;
    } else if (ch === '[' && !escaped.has(i)) openers.push(i >= runEnd);
    else if (ch === '<' && !escaped.has(i)) {
      const angle = angledAddress(text, i);
      if (angle !== null) {
        found.push(...scanProseAddresses(text.slice(from, i)));
        if (angle.url !== null) found.push(angle.url);
        runStart = i;
        runEnd = Math.max(runEnd, angle.end);
        from = Math.max(from, angle.end);
        i = angle.url !== null ? angle.end : i + 1;
        continue;
      }
    } else if (ch === ']' && !escaped.has(i)) {
      const opener = openers.pop();
      const label = opener === true || (opener === undefined && firstLine);
      const dest = label && text[i + 1] === '(' ? linkDestination(text, i + 2) : null;
      if (opener === true && dest !== null && dest.url !== null) {
        found.push(...scanProseAddresses(text.slice(from, i)));
        found.push(dest.url);
        openers.length = 0;
        from = dest.end;
        runEnd = dest.end;
        i = dest.end;
        continue;
      }
      if (dest !== null) {
        found.push(...scanProseAddresses(text.slice(from, i < runEnd ? runStart : i)));
        if (i >= runEnd) runStart = i;
        runEnd = Math.max(runEnd, dest.end);
        from = Math.max(from, runEnd);
      }
    }
    i++;
  }
  found.push(...scanProseAddresses(text.slice(from)));
  return found;
}

/**
 * `text` without the word it starts with (`head`) or ends with (`tail`), a word being a run up to an address end: a
 * cut there may have split an address, and the part would read as one the text never held.
 */
export function withoutEdgeWords(text: string, head: boolean, tail: boolean): string {
  let from = 0;
  let to = text.length;
  if (head) while (from < to && !isAddressEnd(text[from]!)) from++;
  if (tail) while (to > from && !isAddressEnd(text[to - 1]!)) to--;
  return text.slice(from, to);
}

/**
 * Dashes, curly quotes, the ellipsis, the middle dot, CJK punctuation, kana, Hangul, ideographs and full-width forms:
 * Chinese, Japanese and Korean text puts a site name between them with no space (`打开amazon.com。`,
 * `看看amazon.com……`). Not every non-ASCII character: `münchen.de` must not read as `nchen.de`.
 */
function isWideWordEnd(c: number): boolean {
  return (
    c === 0xb7 ||
    (c >= 0x2010 && c <= 0x2027) ||
    (c >= 0x3000 && c <= 0x30ff) ||
    (c >= 0x3130 && c <= 0x318f) ||
    (c >= 0x3400 && c <= 0x9fff) ||
    (c >= 0xac00 && c <= 0xd7af) ||
    (c >= 0xff00 && c <= 0xffef)
  );
}

function isHostTokenEnd(ch: string): boolean {
  return ch === "'" || isAddressEnd(ch) || isWideWordEnd(ch.charCodeAt(0));
}

function isLabelChar(c: number): boolean {
  return (c >= 0x61 && c <= 0x7a) || (c >= 0x30 && c <= 0x39) || c === 0x2d;
}

function isLetters(text: string): boolean {
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x61 || c > 0x7a) return false;
  }
  return true;
}

function allDigits(text: string): boolean {
  if (text === '') return false;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c < 0x30 || c > 0x39) return false;
  }
  return true;
}

/** Two or more labels of `a-z 0-9 -` (1-63 characters, no `-` at either end), the last one of 2 letters or more. */
function isSiteName(host: string): boolean {
  const labels = host.split('.');
  if (labels.length < 2) return false;
  for (const label of labels) {
    if (label.length === 0 || label.length > 63 || label.startsWith('-') || label.endsWith('-')) return false;
    for (let i = 0; i < label.length; i++) if (!isLabelChar(label.charCodeAt(i))) return false;
  }
  const last = labels[labels.length - 1]!;
  return last.length >= 2 && isLetters(last);
}

/**
 * One word of a text as a site name (`amazon.com`, `(docs.github.com/x).`), lower case; null when it is none. A word
 * starting with `http://` or `https://` is read without it: the scan cut `https://www.coupang.com에서` at its Hangul.
 */
function bareHost(token: string): string | null {
  let from = 0;
  let to = token.length;
  while (from < to && '([{'.includes(token[from]!)) from++;
  while (to > from && '.,;:!?)]}'.includes(token[to - 1]!)) to--;
  if (token.startsWith('http://', from)) from += 'http://'.length;
  else if (token.startsWith('https://', from)) from += 'https://'.length;
  const word = token.slice(from, to);
  if (word === '' || word.includes('://') || word.includes('@')) return null;
  const slash = word.indexOf('/');
  let head = slash === -1 ? word : word.slice(0, slash);
  const colon = head.indexOf(':');
  if (colon !== -1) {
    if (!allDigits(head.slice(colon + 1))) return null;
    head = head.slice(0, colon);
  }
  const host = head.toLowerCase();
  return isSiteName(host) ? host : null;
}

/**
 * The site names written in a text: each word (split at white space, `<`, `>`, `"`, `'`, back-tick and
 * {@link isWideWordEnd}) without leading `([{`, trailing `.,;:!?)]}` and a leading `http://` or `https://`, up to its
 * first `/` and without a `:` port. A word with `://` left or `@` is none (another scheme, an email, user info).
 */
export function scanBareHosts(text: string): string[] {
  const found: string[] = [];
  let start = 0;
  for (let i = 0; i <= text.length; i++) {
    if (i < text.length && !isHostTokenEnd(text[i]!)) continue;
    if (i > start) {
      const host = bareHost(text.slice(start, i));
      if (host !== null) found.push(host);
    }
    start = i + 1;
  }
  return found;
}

export class AddressLedger {
  private readonly set = new Set<string>();
  /** The normal form plus fragment of each added address that had one. */
  private readonly fragments = new Set<string>();
  /** Hosts the user wrote, bare or in an address, each also with `www.`: `browser_open` may open their front page. */
  private readonly userHosts = new Set<string>();

  /**
   * The addresses of one user message, each read both to prose punctuation and to {@link isAddressEnd}
   * (`https://en.wikipedia.org/wiki/Navier–Stokes_equations`), and the sites it names.
   */
  addUserText(text: string): void {
    for (const address of new Set([...scanAddresses(text, isUserAddressEnd), ...scanAddresses(text)])) {
      this.add(address);
      const normal = normalizeAddress(address);
      if (normal !== null) this.addUserHost(new URL(normal).hostname);
    }
    for (const host of scanBareHosts(text)) this.addUserHost(host);
  }

  /** The address a browser tab showed. */
  addPageUrl(url: string): void {
    this.add(url);
  }

  /** The `url` of every result of one parsed search result. */
  addSearchResults(urls: Iterable<string>): void {
    for (const url of urls) this.add(url);
  }

  /** The addresses in the text of one parsed page result. */
  addPageText(text: string): void {
    for (const address of scanAddresses(text)) this.add(address);
  }

  /** The addresses in the body of one browser read ({@link scanLinkedAddresses}). */
  addBrowserText(text: string, headCut = false): void {
    for (const address of scanLinkedAddresses(text, headCut)) this.add(address);
  }

  /** The normal forms, in the order they were added. */
  members(): string[] {
    return [...this.set];
  }

  has(address: string): boolean {
    const normal = normalizeAddress(address);
    return normal !== null && this.set.has(normal);
  }

  /**
   * `browser_open` of an address not on this computer: a member; an `https:` address whose `http:` form is a member
   * (the browser opens `https:`); or a front page (no path, query, user info or port) of a host the user wrote. An
   * address with a fragment only as it was added, fragment and all.
   */
  allowsBrowserOpen(url: string): boolean {
    let parsed: URL;
    try {
      parsed = new URL(url);
    } catch {
      return false;
    }
    const held =
      parsed.hash === '' ? (address: string) => this.has(address) : (address: string) => this.hasFragment(address);
    if (held(url)) return true;
    if (url.startsWith('https:') && held(`http:${url.slice('https:'.length)}`)) return true;
    const front =
      (parsed.pathname === '/' || parsed.pathname === '') &&
      parsed.search === '' &&
      parsed.hash === '' &&
      parsed.username === '' &&
      parsed.password === '' &&
      parsed.port === '';
    return front && this.userHosts.has(parsed.hostname.toLowerCase());
  }

  private hasFragment(address: string): boolean {
    const normal = normalizeAddress(address);
    return normal !== null && this.fragments.has(`${normal}${new URL(address).hash}`);
  }

  /** Hosts of every member, for link rendering. */
  hosts(): Set<string> {
    const out = new Set<string>();
    for (const m of this.set) {
      try {
        out.add(new URL(m).hostname);
      } catch {
        // Members are normal forms of parsed URLs.
      }
    }
    return out;
  }

  get size(): number {
    return this.set.size;
  }

  private add(address: string): void {
    const normal = normalizeAddress(address);
    if (normal === null) return;
    this.set.add(normal);
    const hash = new URL(address).hash;
    if (hash !== '') this.fragments.add(`${normal}${hash}`);
  }

  private addUserHost(host: string): void {
    const name = host.endsWith('.') ? host.slice(0, -1) : host;
    if (name === '') return;
    this.userHosts.add(name);
    if (!name.startsWith('www.')) this.userHosts.add(`www.${name}`);
  }
}

const WIN_RENAME_RETRY_DELAYS_MS = [2, 4, 8, 12, 20] as const;
let winSleepBuf: Int32Array | undefined;

function isTransientWinRenameError(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException | null)?.code;
  return code === 'EPERM' || code === 'EACCES' || code === 'EBUSY';
}

function sleepSync(ms: number): void {
  try {
    winSleepBuf ??= new Int32Array(new SharedArrayBuffer(4));
    Atomics.wait(winSleepBuf, 0, 0, ms);
  } catch {
    const end = Date.now() + ms;
    while (Date.now() < end) {
      // Fallback when Atomics.wait is disallowed.
    }
  }
}

/**
 * Synchronous rename with bounded Windows backoff on transient `EPERM`/`EACCES`/`EBUSY`.
 * Zero overhead off win32.
 */
export function renameSyncWithWinRetry(
  from: string,
  to: string,
  renameFn: (src: string, dst: string) => void = renameSync,
  platform: NodeJS.Platform = process.platform,
  wait: (ms: number) => void = sleepSync,
): void {
  if (platform !== 'win32') {
    renameFn(from, to);
    return;
  }
  for (let attempt = 0; ; attempt += 1) {
    try {
      renameFn(from, to);
      return;
    } catch (error) {
      const delayMs = WIN_RENAME_RETRY_DELAYS_MS[attempt];
      if (delayMs === undefined || !isTransientWinRenameError(error)) throw error;
      wait(delayMs);
    }
  }
}

/** Temp file and rename in the same folder, mode 0600, synchronous: the next `web_fetch` may read it right after. */
export function writeLedgerFile(path: string, members: Iterable<string>): void {
  const temp = `${path}.${randomUUID()}.tmp`;
  try {
    writeFileSync(temp, ledgerFileText(members), { mode: 0o600, flag: 'wx' });
    renameSyncWithWinRetry(temp, path);
  } finally {
    try {
      unlinkSync(temp);
    } catch {
      // Renamed: nothing left.
    }
  }
}

/** Temp file and rename in the same folder, mode 0600, synchronous: the next `mlx_web` call may read it right after. */
export function writeGateFile(path: string, state: WebGateState): void {
  const temp = `${path}.${randomUUID()}.tmp`;
  try {
    writeFileSync(temp, webGateFileText(state), { mode: 0o600, flag: 'wx' });
    renameSyncWithWinRetry(temp, path);
  } finally {
    try {
      unlinkSync(temp);
    } catch {
      // Renamed: nothing left.
    }
  }
}

/** False when the gate write failed; callers must fail closed. */
export function saveGateFile(path: string | null, state: WebGateState): boolean {
  if (path === null) return true;
  try {
    writeGateFile(path, state);
    return true;
  } catch {
    return false;
  }
}
