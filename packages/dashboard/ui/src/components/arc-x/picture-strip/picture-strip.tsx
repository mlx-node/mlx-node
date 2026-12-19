import { ImageOff } from 'lucide-react';
import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
  type CSSProperties,
  type ReactElement,
  type ReactNode,
} from 'react';

import { PROMPT_PICTURES_MAX } from '../../../../../src/chat/attachment-rule.js';
import { readImageHeader } from '../../../../../src/chat/image-header.js';
import { DashboardApiError, getJson } from '../../../lib/api';
import { CHAT, fill } from '../../../lib/chat-strings';
import { formatBytes } from '../../../lib/format';
import { makeThumb } from '../../../lib/image-thumb';
import { OpenInImages } from '../../../lib/images/open-in-images';
import type {
  PromptPictureAnswer,
  SessionPictureResponse,
  SessionPromptPicturesResponse,
  TranscriptEntry,
} from '../../../lib/types';
import { Button } from '../../arc/button/button';
import { FadeImage } from '../image-tile/image-card';
import { PictureViewer, type ViewerPicture } from '../picture-viewer/picture-viewer';
import styles from './picture-strip.module.css';

export type ToolPicture = NonNullable<Extract<TranscriptEntry, { kind: 'tool' }>['pictures']>[number];

/** Where one picture stands: read, being read, or why it cannot be shown. */
export type PictureLoad =
  | { state: 'loading' }
  | { state: 'ready'; url: string }
  | { state: 'gone' }
  | { state: 'too-big' }
  | { state: 'not-shown' };

/** A sent picture once read: the full and the tile's URLs, the bytes a copy writes, and what its header says. */
export interface PromptPicture {
  url: string;
  blob: Blob;
  /** Pixels: from the header, else from the one full decode; null until known. */
  width: number | null;
  height: number | null;
  /** A PNG that can hold transparency. */
  alpha: boolean;
  /** The tile's picture: undefined while it is made, null when the page cannot decode the picture. */
  thumb: string | null | undefined;
}

/** Where one sent picture stands. `no-key`: nothing this host can read it back by. */
export type PromptPictureLoad =
  | { state: 'loading' }
  | ({ state: 'ready' } & PromptPicture)
  | { state: 'gone' }
  | { state: 'too-big' }
  | { state: 'not-shown' }
  | { state: 'no-key' };

/** A sent picture to read: its key (`<picturesRef>.<block>`), its view's size in bytes and its message's time. */
export interface PromptPictureWant {
  key: string;
  bytes: number;
  stamp: number;
}

/**
 * One sent picture as the store holds it. Valid only for the size and message time it was asked with: after a rewind
 * the agent reuses the prompt index, so one key can name another picture in the same session.
 */
interface PromptEntry {
  bytes: number;
  stamp: number;
  load: PromptPictureLoad;
}

/** The wait before the one retry of a picture the reader did not find: the agent writes its line within a buffer delay. */
export const PICTURE_RETRY_MS = 1_000;

/** A read row's count and size: "1 picture · 412 KB", "3 pictures · 1.2 MB", a PDF "3 of 12 pages · 1.4 MB". */
export function picturesDetail(pictures: readonly ToolPicture[], pdfPages: number | undefined): string {
  const p = CHAT.pictures;
  const n = pictures.length;
  const count = pdfPages !== undefined ? fill(p.pages, { n, total: pdfPages }) : n === 1 ? p.one : fill(p.many, { n });
  return `${count} · ${formatBytes(pictures.reduce((sum, picture) => sum + picture.bytes, 0))}`;
}

function pictureKey(call: string, n: number): string {
  return `${n}:${call}`;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** The bytes of base64 `data`; null when it is no base64. */
function decodeBase64(data: string): Uint8Array<ArrayBuffer> | null {
  let binary: string;
  try {
    binary = atob(data);
  } catch {
    return null;
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function lastPart(path: string): string {
  return path.slice(Math.max(path.lastIndexOf('/'), path.lastIndexOf('\\')) + 1);
}

function failedLoad(error: Extract<PromptPictureAnswer, { error: string }>['error']): PromptPictureLoad {
  if (error === 'too-large') return { state: 'too-big' };
  if (error === 'unsupported') return { state: 'not-shown' };
  if (error === 'no-key') return { state: 'no-key' };
  return { state: 'gone' };
}

function revokePrompt(load: PromptPictureLoad): void {
  if (load.state !== 'ready') return;
  URL.revokeObjectURL(load.url);
  if (typeof load.thumb === 'string') URL.revokeObjectURL(load.thumb);
}

/**
 * The pictures of one session the page has read, as blob URLs, until the session closes. Each picture is asked for
 * once; a 404 is asked again once after {@link PICTURE_RETRY_MS}.
 */
export class PictureStore {
  private readonly items = new Map<string, PictureLoad>();
  private readonly running = new Map<string, Promise<void>>();
  /** The bytes behind each URL of `items`: the window's policy does not let the page fetch a blob URL. */
  private readonly blobs = new Map<string, Blob>();
  private readonly prompts = new Map<string, PromptEntry>();
  /** Sent pictures asked for since the last frame: read together, {@link PROMPT_PICTURES_MAX} per call. */
  private readonly asked = new Set<string>();
  private frame: number | null = null;
  private readonly listeners = new Set<() => void>();
  /** Bumped by {@link dispose}: a read that started before it makes no URL. */
  private generation = 0;
  version = 0;

  constructor(readonly session: string) {}

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  get(call: string, n: number): PictureLoad | undefined {
    return this.items.get(pictureKey(call, n));
  }

  /** The bytes of a picture once read. */
  blobOf(call: string, n: number): Blob | undefined {
    const load = this.get(call, n);
    return load?.state === 'ready' ? this.blobs.get(load.url) : undefined;
  }

  /** Reads the picture unless it is read, being read, or failed. */
  ensure(call: string, n: number): Promise<void> {
    const key = pictureKey(call, n);
    const known = this.items.get(key);
    if (known !== undefined && known.state !== 'loading') return Promise.resolve();
    const running = this.running.get(key);
    if (running !== undefined) return running;
    const generation = this.generation;
    this.set(key, { state: 'loading' });
    const read = this.read(call, n).then((load) => {
      if (this.running.get(key) === read) this.running.delete(key);
      if (generation !== this.generation) {
        if (load.state === 'ready') {
          URL.revokeObjectURL(load.url);
          this.blobs.delete(load.url);
        }
        return;
      }
      this.set(key, load);
    });
    this.running.set(key, read);
    return read;
  }

  /** Forgets a picture that failed and reads it again. */
  retry(call: string, n: number): Promise<void> {
    const key = pictureKey(call, n);
    const known = this.items.get(key);
    if (known !== undefined && known.state !== 'loading' && known.state !== 'ready') this.items.delete(key);
    return this.ensure(call, n);
  }

  /** A sent picture, once asked for with this size and message time. */
  promptPicture(key: string, bytes: number, stamp: number): PromptPictureLoad | undefined {
    const entry = this.prompts.get(key);
    return entry !== undefined && entry.bytes === bytes && entry.stamp === stamp ? entry.load : undefined;
  }

  /** Reads the sent pictures not read yet (or read for another message), all asked for in one frame together. */
  ensurePromptPictures(wanted: readonly PromptPictureWant[]): void {
    let added = false;
    let replaced = false;
    for (const { key, bytes, stamp } of wanted) {
      const known = this.prompts.get(key);
      if (known !== undefined && known.bytes === bytes && known.stamp === stamp) continue;
      if (known !== undefined) {
        revokePrompt(known.load);
        replaced = true;
      }
      this.prompts.set(key, { bytes, stamp, load: { state: 'loading' } });
      this.asked.add(key);
      added = true;
    }
    if (replaced) this.bump();
    if (!added || this.frame !== null) return;
    this.frame = requestAnimationFrame(() => {
      this.frame = null;
      const keys = [...this.asked];
      this.asked.clear();
      for (let i = 0; i < keys.length; i += PROMPT_PICTURES_MAX) {
        void this.readPrompts(keys.slice(i, i + PROMPT_PICTURES_MAX));
      }
    });
  }

  /** Revokes every URL and forgets every picture; reads in flight end with no URL. */
  dispose(): void {
    this.generation += 1;
    for (const load of this.items.values()) if (load.state === 'ready') URL.revokeObjectURL(load.url);
    for (const entry of this.prompts.values()) revokePrompt(entry.load);
    this.items.clear();
    this.blobs.clear();
    this.running.clear();
    this.prompts.clear();
    this.asked.clear();
    if (this.frame !== null) cancelAnimationFrame(this.frame);
    this.frame = null;
    this.bump();
  }

  /** One call for up to 8 keys; a key not found (or a session not found) is asked again once after a second. */
  private async readPrompts(keys: readonly string[]): Promise<void> {
    const generation = this.generation;
    const entries = new Map(keys.map((key) => [key, this.prompts.get(key)]));
    const current = (key: string): PromptEntry | null => {
      const entry = entries.get(key);
      return generation === this.generation && entry !== undefined && this.prompts.get(key) === entry ? entry : null;
    };
    let ask = keys;
    for (let tries = 0; ; tries++) {
      const last = tries > 0;
      let answers: Map<string, PromptPictureAnswer>;
      try {
        const query = new URLSearchParams({ keys: ask.join(',') });
        const path = `/sessions/${encodeURIComponent(this.session)}/prompt-pictures?${query.toString()}`;
        const body = await getJson<SessionPromptPicturesResponse>(path);
        answers = new Map(body.pictures.map((answer) => [answer.key, answer]));
      } catch (err) {
        const status = err instanceof DashboardApiError ? err.status : 0;
        if (status === 404 && !last) {
          await sleep(PICTURE_RETRY_MS);
          ask = ask.filter((key) => current(key) !== null);
          if (ask.length === 0) return;
          continue;
        }
        for (const key of ask) {
          const entry = current(key);
          if (entry !== null) entry.load = status === 400 ? { state: 'no-key' } : { state: 'gone' };
        }
        this.bump();
        return;
      }
      const again: string[] = [];
      for (const key of ask) {
        const entry = current(key);
        if (entry === null) continue;
        const answer = answers.get(key);
        if (answer === undefined) entry.load = { state: 'gone' };
        else if (!('error' in answer)) this.receive(key, entry, answer);
        else if (answer.error === 'not-found' && !last) again.push(key);
        else entry.load = failedLoad(answer.error);
      }
      this.bump();
      if (again.length === 0) return;
      await sleep(PICTURE_RETRY_MS);
      ask = again.filter((key) => current(key) !== null);
      if (ask.length === 0) return;
    }
  }

  /** Keeps the bytes, makes the full URL at once and the tile's picture in the background. */
  private receive(key: string, entry: PromptEntry, answer: { mediaType: string; data: string }): void {
    const bytes = decodeBase64(answer.data);
    if (bytes === null) {
      entry.load = { state: 'gone' };
      return;
    }
    const header = readImageHeader(bytes);
    const blob = new Blob([bytes], { type: answer.mediaType });
    const load: Extract<PromptPictureLoad, { state: 'ready' }> = {
      state: 'ready',
      url: URL.createObjectURL(blob),
      blob,
      width: header?.width ?? null,
      height: header?.height ?? null,
      alpha: header?.alpha ?? false,
      thumb: undefined,
    };
    entry.load = load;
    const generation = this.generation;
    const wanted = (): boolean =>
      generation === this.generation && this.prompts.get(key) === entry && entry.load === load;
    void makeThumb(blob, header, wanted).then((thumb) => {
      if (!wanted()) {
        if (thumb !== null) URL.revokeObjectURL(thumb.url);
        return;
      }
      entry.load =
        thumb === null
          ? { ...load, thumb: null }
          : { ...load, thumb: thumb.url, width: thumb.width, height: thumb.height };
      this.bump();
    });
  }

  private async read(call: string, n: number): Promise<PictureLoad> {
    const path = `/sessions/${encodeURIComponent(this.session)}/pictures/${encodeURIComponent(call)}/${n}`;
    for (let tries = 0; ; tries++) {
      try {
        const body = await getJson<SessionPictureResponse>(path);
        const bytes = decodeBase64(body.data);
        if (bytes === null) return { state: 'gone' };
        const blob = new Blob([bytes], { type: body.mediaType });
        const url = URL.createObjectURL(blob);
        this.blobs.set(url, blob);
        return { state: 'ready', url };
      } catch (err) {
        const status = err instanceof DashboardApiError ? err.status : 0;
        if (status === 413) return { state: 'too-big' };
        if (status === 415) return { state: 'not-shown' };
        if (status !== 404 || tries > 0) return { state: 'gone' };
        await sleep(PICTURE_RETRY_MS);
      }
    }
  }

  private set(key: string, load: PictureLoad): void {
    this.items.set(key, load);
    this.bump();
  }

  private bump(): void {
    this.version += 1;
    for (const listener of this.listeners) listener();
  }
}

const PictureContext = createContext<PictureStore | null>(null);

const NO_STORE = (): (() => void) => () => {};

/** The scope's store, rendering again on every change; null outside a {@link PictureScope}. */
export function usePictureStore(): PictureStore | null {
  const store = useContext(PictureContext);
  useSyncExternalStore(store?.subscribe ?? NO_STORE, () => store?.version ?? 0);
  return store;
}

/** The pictures of one session: rows under it share what they read; every URL is revoked when it closes. */
export function PictureScope({ session, children }: { session: string | null; children: ReactNode }): ReactElement {
  const store = useMemo(() => (session === null ? null : new PictureStore(session)), [session]);
  useEffect(() => () => store?.dispose(), [store]);
  return <PictureContext.Provider value={store}>{children}</PictureContext.Provider>;
}

/** The pictures of one tool call and the file it read, as its row names it. */
export interface PictureRead {
  call: string;
  pictures: readonly ToolPicture[];
  path: string;
}

/** Thread pictures drawn before "+n". One more than this is drawn too: "+1" would take the same room. */
const FIRST_PICTURES = 4;
/** How far outside its scroll view the thread starts to read pictures: one view's height each way. */
const NEAR = '100% 0px';

function openName(picture: ToolPicture, n: number, total: number): string {
  const p = CHAT.pictures;
  return picture.page !== undefined ? fill(p.openPage, { page: picture.page }) : fill(p.open, { n, total });
}

/** The nearest scrolling ancestor: pictures are near the view when they are near this box, not the window. */
export function scrollRoot(node: Element): Element | null {
  for (let at = node.parentElement; at !== null; at = at.parentElement) {
    const overflow = getComputedStyle(at).overflowY;
    if (overflow === 'auto' || overflow === 'scroll') return at;
  }
  return null;
}

/**
 * The pictures a tool call read, as 96 px tiles read from the session on disk when the strip mounts (its row opened);
 * a tile opens the viewer. Needs a {@link PictureScope}; without one it shows nothing.
 */
export function PictureStrip({ call, pictures, path }: PictureRead): ReactElement | null {
  return <Pictures reads={[{ call, pictures, path }]} inThread={false} />;
}

/**
 * The pictures of one or more tool calls, drawn in the thread under their rows with no press. One picture shows at
 * its own size, up to 320 px; more are tiles, the first four and "+n". Each is read when it comes near the view.
 */
export function ThreadPictures({ reads }: { reads: readonly PictureRead[] }): ReactElement | null {
  return <Pictures reads={reads} inThread />;
}

function Pictures({ reads, inThread }: { reads: readonly PictureRead[]; inThread: boolean }): ReactElement | null {
  const store = usePictureStore();
  const [viewer, setViewer] = useState({ open: false, index: 0 });
  const [all, setAll] = useState(false);
  const [near, setNear] = useState(!inThread || typeof IntersectionObserver === 'undefined');
  const root = useRef<HTMLDivElement>(null);
  const tiles = useRef(new Map<number, HTMLButtonElement>());
  const openInImages = useContext(OpenInImages);
  const items = reads.flatMap(({ call, pictures, path }) => pictures.map((picture) => ({ call, path, picture })));
  const total = items.length;
  const drawn = !inThread || all || total <= FIRST_PICTURES + 1 ? total : FIRST_PICTURES;
  const wanted = items.slice(0, viewer.open ? total : drawn);
  const asked = wanted.map(({ call, picture }) => pictureKey(call, picture.n)).join(' ');
  const latest = useRef(wanted);
  useLayoutEffect(() => {
    latest.current = wanted;
  });

  useEffect(() => {
    const node = root.current;
    if (near || node === null) return;
    const observer = new IntersectionObserver(
      (records) => {
        if (records.some((record) => record.isIntersecting)) setNear(true);
      },
      { root: scrollRoot(node), rootMargin: NEAR },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [near, store]);

  useEffect(() => {
    if (store === null || !near || asked === '') return;
    let live = true;
    void (async () => {
      for (const { call, picture } of latest.current) {
        if (!live) return;
        await store.ensure(call, picture.n);
      }
    })();
    return () => {
      live = false;
    };
  }, [store, near, asked]);

  if (store === null || total === 0) return null;
  const p = CHAT.pictures;
  const loads = items.map(({ call, picture }) => store.get(call, picture.n) ?? { state: 'loading' as const });
  const viewed: ViewerPicture[] = items.map(({ picture, path }, i) => {
    const load = loads[i]!;
    return {
      key: i,
      url: load.state === 'ready' ? load.url : null,
      state: load.state,
      alt: picture.page !== undefined ? fill(p.altPage, { page: picture.page, path }) : fill(p.alt, { path }),
      title: picture.page !== undefined ? `${path} · ${fill(p.page, { page: picture.page })}` : path,
      open: openName(picture, i + 1, total),
    };
  });
  const gone = items.filter((_, i) => loads[i]!.state === 'gone');
  const failures: Array<'too-big' | 'not-shown'> = (['too-big', 'not-shown'] as const).filter((state) =>
    loads.some((load) => load.state === state),
  );
  const one = inThread && total === 1 ? items[0]!.picture : null;
  // The box has the picture's shape before its bytes are here, so the thread does not move when they arrive.
  const shape =
    one?.width === undefined || one.height === undefined
      ? undefined
      : ({ '--w': one.width, '--h': one.height } as CSSProperties);

  return (
    <div ref={root} className={styles.root}>
      <ul
        className={styles.list}
        data-one={one === null ? undefined : shape === undefined ? 'unsized' : 'sized'}
        aria-label={p.label}
      >
        {items.slice(0, drawn).map(({ call, picture }, i) => {
          const load = loads[i]!;
          return (
            <li key={pictureKey(call, picture.n)} className={styles.item}>
              {load.state === 'ready' ? (
                <button
                  type="button"
                  className={styles.tile}
                  style={shape}
                  aria-label={viewed[i]!.open}
                  ref={(node) => {
                    if (node === null) tiles.current.delete(i);
                    else tiles.current.set(i, node);
                  }}
                  onClick={() => setViewer({ open: true, index: i })}
                >
                  <FadeImage url={load.url} />
                </button>
              ) : load.state === 'loading' ? (
                <span className={styles.tile} style={shape} data-state="loading">
                  <span className={styles.srOnly}>{p.loading}</span>
                </span>
              ) : (
                <span className={styles.tile} data-state="failed" aria-hidden="true">
                  <ImageOff size={16} strokeWidth={1.75} />
                </span>
              )}
              {picture.page !== undefined ? (
                <span className={styles.caption} aria-hidden="true">
                  {fill(p.page, { page: picture.page })}
                </span>
              ) : null}
            </li>
          );
        })}
        {drawn < total ? (
          <li className={styles.item}>
            <button
              type="button"
              className={styles.tile}
              data-more=""
              aria-label={fill(p.moreName, { n: total - drawn })}
              onClick={() => {
                // This button goes away; Tab then goes on to the first new picture.
                tiles.current.get(drawn - 1)?.focus();
                setAll(true);
              }}
            >
              {fill(p.more, { n: total - drawn })}
            </button>
          </li>
        ) : null}
      </ul>
      {gone.length > 0 ? (
        <p className={styles.note}>
          <span>{p.gone}</span>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => {
              for (const { call, picture } of gone) void store.retry(call, picture.n);
            }}
          >
            {p.again}
          </Button>
        </p>
      ) : null}
      {failures.map((state) => (
        <p key={state} className={styles.note}>
          {state === 'too-big' ? p.tooBig : p.notShown}
        </p>
      ))}
      <PictureViewer
        open={viewer.open}
        pictures={viewed}
        index={viewer.index}
        onIndex={(index) => setViewer({ open: true, index })}
        onClose={() => setViewer((shown) => ({ ...shown, open: false }))}
        returnFocus={(index) => tiles.current.get(index) ?? null}
        onOpenInImages={
          openInImages === null
            ? undefined
            : (index) => {
                const item = items[index];
                const blob = item === undefined ? undefined : store.blobOf(item.call, item.picture.n);
                if (item !== undefined && blob !== undefined) openInImages(blob, lastPart(item.path));
              }
        }
      />
    </div>
  );
}
