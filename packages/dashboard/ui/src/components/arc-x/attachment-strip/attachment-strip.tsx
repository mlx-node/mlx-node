import { File as FileIcon, FileText, Folder, Image as ImageIcon, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type MouseEvent, type ReactElement } from 'react';

import { type PdfWay, pictureKey, type UserAttachment } from '../../../../../src/chat/attachment-rule.js';
import { CHAT, fill } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import { formatBytes } from '../../../lib/format';
import { useHomeDir } from '../../../lib/home-dir';
import { tildePath } from '../../../lib/paths';
import { IconButton } from '../icon-button/icon-button';
import { typeLabel } from '../image-tile/image-card';
import { ImageTiles } from '../image-tile/image-tile';
import { MiddleText } from '../middle-text/middle-text';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import { PathText } from '../path-text/path-text';
import { Meter } from '../split-bar/split-bar';
import styles from './attachment-strip.module.css';

/** A file, a picture or a PDF. */
export interface FileChipItem {
  id: string;
  kind: 'file' | 'image' | 'pdf';
  /** A thread picture has no name and reads `CHAT.attach.image`. */
  name?: string;
  /** A picture's type, e.g. `image/jpeg`. */
  mediaType?: string;
  bytes: number;
  /** A file the message names by its path only; the chip's tooltip. */
  path?: string;
  /** A composer picture's data URL, or a composer PDF's first page, drawn as the chip's thumbnail. */
  thumbnail?: string;
  /** A PDF's pages. */
  pages?: number;
  /** A sent PDF read by the PDF tool rather than carried in its message. */
  way?: PdfWay;
  /** A PDF whose pages are still being drawn. */
  drawing?: boolean;
  /** Why this chip keeps Send off; shown in place of the size. */
  problem?: string;
  /** A sent picture's key on the prompt-pictures route (`<picturesRef>.<block>`); none: it cannot be read back. */
  pictureKey?: string;
  /** The time of the message that sent the picture: after a rewind one key can name another picture. */
  stamp?: number;
}

/** A Work folder: its name and its path, the only thing of it the message carries. */
export interface FolderChipItem {
  id: string;
  kind: 'folder';
  name: string;
  path: string;
  /** The host still checks it. */
  checking?: boolean;
  /** Why this chip keeps Send off; shown in place of the path. */
  problem?: string;
}

export type AttachmentChipItem = FileChipItem | FolderChipItem;

export interface AttachmentStripProps {
  items: readonly AttachmentChipItem[];
  onRemove?: (id: string) => void;
  /** A sent message: no remove button; pictures are tiles, before the chips. */
  readOnly?: boolean;
  /** One line under the chips: why the last files were not added. */
  note?: string;
  caption?: { text: string; tone: 'muted' | 'warning' };
  /** A bar under the chips: the pages of a PDF drawn so far; `text` is its value in words. */
  progress?: { label: string; text: string; done: number; total: number };
  /** Name of the list. Default `CHAT.attach.list`. */
  label?: string;
}

/**
 * The items of a sent message: a file or a PDF by name and size, a picture by type and size (the agent keeps no name)
 * and, with the entry's `picturesRef`, the key its tile reads it by; `stamp` is the message's time.
 */
export function sentChips(
  attachments: readonly UserAttachment[],
  picturesRef?: string,
  stamp = 0,
): AttachmentChipItem[] {
  return attachments.map((item, index) => {
    if (item.kind === 'image') {
      const key = picturesRef !== undefined && item.block !== undefined ? pictureKey(picturesRef, item.block) : null;
      return {
        id: `${index}`,
        kind: 'image',
        mediaType: item.mediaType,
        bytes: item.bytes,
        ...(key === null ? {} : { pictureKey: key, stamp }),
      };
    }
    if (item.kind === 'pdf') {
      return { id: `${index}`, kind: 'pdf', name: item.name, bytes: item.bytes, pages: item.pages, way: item.way };
    }
    if (item.kind === 'folder') return { id: `${index}`, kind: 'folder', name: item.name, path: item.path };
    return { id: `${index}`, kind: 'file', name: item.name, bytes: item.bytes, path: item.path };
  });
}

function metaOf(item: FileChipItem): string {
  const a = CHAT.attach;
  const size = formatBytes(item.bytes);
  if (item.kind === 'file') return item.path === undefined ? size : fill(a.filePath, { size });
  if (item.kind === 'pdf') {
    if (item.drawing === true) return a.pdfDrawing;
    const n = item.pages ?? 0;
    if (item.way === 'tool') return n === 1 ? a.pdfToolOne : fill(a.pdfTool, { n });
    return n === 1 ? fill(a.pdfPage, { size }) : fill(a.pdfPages, { n, size });
  }
  const type = typeLabel(item.mediaType);
  return type === '' ? size : `${type} · ${size}`;
}

/** A sent PDF's spoken name: its name, its pages and its size in one phrase. */
function spokenPdf(item: FileChipItem, name: string): string {
  const a = CHAT.attach;
  const n = item.pages ?? 0;
  const size = formatBytes(item.bytes);
  if (item.way === 'tool') return fill(a.pdfSpokenTool, { name, n });
  return n === 1 ? fill(a.pdfSpokenOne, { name, size }) : fill(a.pdfSpoken, { name, n, size });
}

/** The files of a message as chips: thumbnail or icon, name, size and remove; one status line; a token caption. */
export function AttachmentStrip({
  items,
  onRemove,
  readOnly = false,
  note,
  caption,
  progress,
  label = CHAT.attach.list,
}: AttachmentStripProps): ReactElement | null {
  const staticMotion = useStaticMotion();
  const home = useHomeDir();
  if (items.length === 0 && note === undefined) return null;
  const ids = items.map((item) => item.id).join(' ');
  const tiles = readOnly ? items.filter((item): item is FileChipItem => item.kind === 'image') : [];
  const chips = readOnly ? items.filter((item) => item.kind !== 'image') : items;

  // Focus goes to the next chip's remove button, else to the message field of the form around the strip.
  const remove = (event: MouseEvent<HTMLButtonElement>, index: number): void => {
    const button = event.currentTarget;
    const nextId = items[index + 1]?.id;
    let target: HTMLElement | null = null;
    for (const chip of button.closest('[role="list"]')?.querySelectorAll<HTMLElement>('[role="listitem"]') ?? []) {
      if (nextId !== undefined && chip.dataset.id === nextId) target = chip.querySelector<HTMLElement>('[data-remove]');
    }
    target ??= button.closest('form')?.querySelector('textarea') ?? null;
    onRemove?.(items[index]!.id);
    target?.focus();
  };

  return (
    <div className={styles.root}>
      {items.length > 0 ? (
        <div className={styles.row}>
          <div
            className={cn(styles.list, readOnly && styles.sent)}
            role="list"
            aria-label={label}
            data-split={tiles.length > 0 && chips.length > 0 ? '' : undefined}
          >
            {tiles.length > 0 ? <ImageTiles images={tiles} itemClassName={styles.tileItem} /> : null}
            <AnimatePresence initial={false}>
              {chips.map((item, index) => {
                const name = item.name ?? CHAT.attach.image;
                const thumbnail =
                  readOnly || item.kind === 'file' || item.kind === 'folder' ? undefined : item.thumbnail;
                const path = item.kind === 'folder' || item.kind === 'file' ? item.path : undefined;
                const Icon =
                  item.kind === 'image'
                    ? ImageIcon
                    : item.kind === 'folder'
                      ? Folder
                      : path !== undefined
                        ? FileIcon
                        : FileText;
                const folderNote =
                  item.kind !== 'folder'
                    ? undefined
                    : (item.problem ?? (item.checking === true ? CHAT.attach.folderChecking : undefined));
                const spoken =
                  item.kind === 'folder'
                    ? fill(CHAT.attach.folderSpoken, { name, path: folderNote ?? tildePath(item.path, home) })
                    : readOnly && item.kind === 'pdf'
                      ? spokenPdf(item, name)
                      : undefined;
                return (
                  <motion.div
                    key={item.id}
                    role="listitem"
                    aria-label={spoken}
                    data-id={item.id}
                    className={styles.chip}
                    data-problem={item.problem !== undefined ? '' : undefined}
                    layout={!staticMotion}
                    layoutDependency={ids}
                    initial={staticMotion ? false : { opacity: 0, scale: 0.97 }}
                    animate={{ opacity: 1, scale: 1 }}
                    exit={staticMotion ? { opacity: 0, transition: { duration: 0 } } : { opacity: 0, scale: 0.95 }}
                    transition={staticMotion ? { duration: 0 } : motionX.spring.expand}
                  >
                    {thumbnail !== undefined && item.kind === 'pdf' ? (
                      <motion.img
                        src={thumbnail}
                        alt=""
                        className={styles.thumb}
                        data-page=""
                        initial={staticMotion ? false : { opacity: 0 }}
                        animate={{ opacity: 1 }}
                        transition={staticMotion ? { duration: 0 } : motionX.spring.expand}
                      />
                    ) : thumbnail !== undefined ? (
                      <img src={thumbnail} alt="" className={styles.thumb} />
                    ) : (
                      <Icon className={styles.icon} size={14} strokeWidth={1.75} aria-hidden="true" />
                    )}
                    <span className={styles.text}>
                      <MiddleText text={name} className={styles.name} title={path} />
                      {item.kind !== 'folder' ? (
                        <span className={styles.meta}>{item.problem ?? metaOf(item)}</span>
                      ) : folderNote !== undefined ? (
                        <span className={styles.meta}>{folderNote}</span>
                      ) : (
                        <span className={cn(styles.meta, styles.path)}>
                          <PathText path={item.path} keepEnd mono={false} />
                        </span>
                      )}
                    </span>
                    {readOnly ? null : (
                      <IconButton
                        data-remove=""
                        label={fill(CHAT.attach.remove, { name })}
                        icon={<X size={12} strokeWidth={1.75} aria-hidden="true" />}
                        onClick={(event) => remove(event, index)}
                      />
                    )}
                  </motion.div>
                );
              })}
            </AnimatePresence>
          </div>
          {caption !== undefined ? (
            <span className={styles.caption} data-tone={caption.tone}>
              {caption.text}
            </span>
          ) : null}
        </div>
      ) : null}
      {progress !== undefined ? (
        <Meter
          kind="progress"
          label={progress.label}
          value={progress.done}
          max={progress.total}
          formatValue={() => progress.text}
          size="dense"
          warnAt={2}
          dangerAt={2}
          className={styles.progress}
        />
      ) : null}
      {note !== undefined ? (
        <p className={styles.note} role="status">
          {note}
        </p>
      ) : null}
    </div>
  );
}
