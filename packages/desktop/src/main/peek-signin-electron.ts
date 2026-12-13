/**
 * Electron's side of Peek sign-in: each web or local guest's frame reports, each frame's answer to a fill or a username
 * ask, its submit reports, its passkey reports and its focused field reports go into the coordinator (`peek-signin.ts`),
 * and its snapshots and focused field go to the window that holds the guest. All are read on the guest's own `ipc`,
 * never on `ipcMain`, so no other `webContents` (the app window included) can speak for a guest's frame.
 */

import type { WebContents, WebFrameMain } from 'electron';

import {
  FRAME_FIELD_CHANNEL,
  FRAME_FILLED_CHANNEL,
  FRAME_FORMS_CHANNEL,
  FRAME_PASSKEY_CHANNEL,
  FRAME_SUBMIT_CHANNEL,
  FRAME_SUBMITTED_CHANNEL,
  FRAME_USERNAME_CHANNEL,
  type PeekField,
  type PeekSnapshot,
  readFrameField,
  readFrameFilled,
  readFrameForms,
  readFramePasskey,
  readFrameSubmit,
  readFrameSubmitted,
  readFrameUsername,
  WEB_SIGNIN_CHANNEL,
  WEB_SIGNIN_FIELD_CHANNEL,
} from '../onepassword/peek-protocol.js';
import type { FrameHandle, GuestHandle, PeekSignin } from './peek-signin.js';

/** The window that holds each attached guest, by guest id. */
const embedders = new Map<number, WebContents>();

/** Frame keys are this prefix and a count, so a key names no process or frame token. */
let framesMinted = 0;

/** A frame's origin, or null once it is gone or detached; a disposed frame throws on access. */
function originOf(frame: WebFrameMain): string | null {
  try {
    return frame.isDestroyed() || frame.detached ? null : frame.origin;
  } catch {
    return null;
  }
}

function isTop(frame: WebFrameMain): boolean {
  try {
    return frame.parent === null;
  } catch {
    return false;
  }
}

function frameHandle(frame: WebFrameMain, key: string): FrameHandle {
  return {
    key,
    top: isTop(frame),
    origin: () => originOf(frame),
    send(channel, payload): boolean {
      if (originOf(frame) === null) return false;
      try {
        frame.send(channel, payload);
        return true;
      } catch {
        return false;
      }
    },
  };
}

/** The origin and path of an address, with no query or fragment; null when it is not one. */
export function pathOf(url: string): string | null {
  try {
    const parsed = new URL(url);
    return `${parsed.origin}${parsed.pathname}`;
  } catch {
    return null;
  }
}

function guestHandle(guest: WebContents): GuestHandle {
  return {
    id: guest.id,
    title: () => (guest.isDestroyed() ? '' : guest.getTitle()),
    mainOrigin(): string | null {
      try {
        return guest.isDestroyed() ? null : originOf(guest.mainFrame);
      } catch {
        return null;
      }
    },
    mainPath: () => (guest.isDestroyed() ? null : pathOf(guest.getURL())),
    alive: () => !guest.isDestroyed(),
  };
}

/** The frame's `${processId}:${frameToken}`, or null when it is gone. */
function pairOf(frame: WebFrameMain): string | null {
  try {
    return `${frame.processId}:${frame.frameToken}`;
  } catch {
    return null;
  }
}

/** Feed one Peek web or local guest's frames to the coordinator, for the guest's life. */
export function attachGuest(guest: WebContents, embedder: WebContents, signin: PeekSignin): void {
  const id = guest.id;
  const handle = guestHandle(guest);
  /** This guest's frame keys and the frames they name, by `${processId}:${frameToken}`. */
  const keys = new Map<string, { key: string; frame: WebFrameMain }>();
  embedders.set(id, embedder);
  guest.ipc.on(FRAME_FORMS_CHANNEL, (event, raw: unknown) => {
    const frame = event.senderFrame;
    if (frame === null) return;
    const forms = readFrameForms(raw);
    const pair = pairOf(frame);
    if (forms === null || pair === null) return;
    // A frame that is gone never sends again; its key goes here, or frames that come and go would pile up.
    for (const [kept, known] of keys) if (originOf(known.frame) === null) keys.delete(kept);
    let key = keys.get(pair)?.key;
    if (key === undefined) {
      framesMinted += 1;
      key = `f${framesMinted}`;
      keys.set(pair, { key, frame });
    }
    signin.report(handle, frameHandle(frame, key), forms);
  });
  // Only a frame that reported a form has a key, and only the frame a fill went to has its fill id.
  guest.ipc.on(FRAME_FILLED_CHANNEL, (event, raw: unknown) => {
    const frame = event.senderFrame;
    if (frame === null) return;
    const answer = readFrameFilled(raw);
    const pair = pairOf(frame);
    const key = pair === null ? undefined : keys.get(pair)?.key;
    if (answer === null || key === undefined) return;
    signin.frameAnswer(id, key, answer);
  });
  guest.ipc.on(FRAME_SUBMITTED_CHANNEL, (event, raw: unknown) => {
    const frame = event.senderFrame;
    if (frame === null) return;
    const pair = pairOf(frame);
    const key = pair === null ? undefined : keys.get(pair)?.key;
    if (readFrameSubmitted(raw) === null || key === undefined) return;
    signin.submitted(id, key);
  });
  // A typed password: kept only by the coordinator, and only while capture is on.
  guest.ipc.on(FRAME_SUBMIT_CHANNEL, (event, raw: unknown) => {
    const frame = event.senderFrame;
    if (frame === null) return;
    const pair = pairOf(frame);
    const key = pair === null ? undefined : keys.get(pair)?.key;
    const submit = readFrameSubmit(raw);
    if (submit === null || key === undefined) return;
    signin.typedSubmit(handle, frameHandle(frame, key), submit);
  });
  guest.ipc.on(FRAME_USERNAME_CHANNEL, (event, raw: unknown) => {
    const frame = event.senderFrame;
    if (frame === null) return;
    const answer = readFrameUsername(raw);
    const pair = pairOf(frame);
    const key = pair === null ? undefined : keys.get(pair)?.key;
    if (answer === null || key === undefined) return;
    signin.frameUsername(id, key, answer);
  });
  // Any frame may ask for a passkey, one with no form included: its live origin names where, and the coordinator
  // hears only one of the page's own site.
  guest.ipc.on(FRAME_PASSKEY_CHANNEL, (event, raw: unknown) => {
    const frame = event.senderFrame;
    if (frame === null) return;
    const report = readFramePasskey(raw);
    if (report === null) return;
    signin.passkey(handle, originOf(frame), report);
  });
  // Only a frame that reported its forms has a key; the coordinator hears it only while that report showed a form of the
  // field's kind.
  guest.ipc.on(FRAME_FIELD_CHANNEL, (event, raw: unknown) => {
    const frame = event.senderFrame;
    if (frame === null) return;
    const report = readFrameField(raw);
    const pair = pairOf(frame);
    const key = pair === null ? undefined : keys.get(pair)?.key;
    if (report === null || key === undefined) return;
    signin.field(handle, frameHandle(frame, key), report);
  });
  // A committed main-frame document, not a started one: a navigation the guard refuses, or a download, leaves the page
  // and its forms where they are.
  guest.on('did-navigate', () => {
    keys.clear();
    signin.navigated(id);
  });
  guest.on('did-navigate-in-page', (_event, _url, isMainFrame) => {
    if (isMainFrame) signin.movedInPage(id);
  });
  guest.on('focus', () => signin.focused(id));
  guest.once('destroyed', () => {
    embedders.delete(id);
    signin.gone(id);
  });
}

/** "Open in 1Password" opens the app and no item in it: no link to one item is known to work. */
export const ONEPASSWORD_APP_URL = 'onepassword://';

/** Opens the 1Password app with `openExternal` (Electron's `shell.openExternal`); with no app, nothing opens. */
export function openOnePasswordApp(openExternal: (url: string) => Promise<void>): void {
  void openExternal(ONEPASSWORD_APP_URL).catch(() => undefined);
}

/** The registry's push: the snapshot goes to the window that holds its guest, while that window lives. */
export function pushSnapshot(snapshot: PeekSnapshot): void {
  const embedder = embedders.get(snapshot.guest);
  if (embedder === undefined || embedder.isDestroyed()) return;
  embedder.send(WEB_SIGNIN_CHANNEL, snapshot);
}

/** The registry's field push: to the window that holds its guest, while that window lives. */
export function pushField(field: PeekField): void {
  const embedder = embedders.get(field.guest);
  if (embedder === undefined || embedder.isDestroyed()) return;
  embedder.send(WEB_SIGNIN_FIELD_CHANNEL, field);
}
