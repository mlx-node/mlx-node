/**
 * The tools of the `mlx_browser` server. Input is read leniently (`args.ts`), the same reader the host signs with, so
 * the call the server sends is the call the user allowed. Every result is the host's reply or one `BROWSER_ERROR`
 * text: nothing is rethrown and nothing reaches stderr. This process drives no tab: each call is asked of the Portato
 * host over its local socket with the session's key (`broker-client.ts`).
 */

import { readBrowserArgs, type BrowserCall } from './args.js';
import {
  dropCall,
  lostReply,
  newBookingId,
  reserveCall,
  retireCall,
  runCall,
  type BrokerTarget,
} from './broker-client.js';
import { isKeyText, isToolCallId, type BrokerReply } from './broker-wire.js';
import { AGENT_UPDATE_REASON, formatErrorText } from './result-text.js';

const SCREENSHOT_TOOL = {
  name: 'browser_screenshot',
  description:
    'Show the visible part of the page as one image. Use it only when the item list is not enough: pictures, charts, layout.',
  inputSchema: { type: 'object', additionalProperties: false, properties: {} },
} as const;

/** The tools listed to every model; {@link SCREENSHOT_TOOL} joins them for a model that takes images. */
export const TEXT_TOOL_DEFINITIONS = [
  {
    name: 'browser_open',
    description:
      'Open a web page in the browser tab the user watches, and list its items: buttons, links, fields and headings, each with a ref like e5.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['url'],
      properties: {
        url: {
          type: 'string',
          minLength: 1,
          maxLength: 2048,
          description: 'Full https address. In Work also http://localhost:<port>',
        },
      },
    },
  },
  {
    name: 'browser_click',
    description: 'Click one item of the page by its ref. Returns what changed and the new list of items.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['ref'],
      properties: { ref: { type: 'string', maxLength: 12, description: 'A ref like e5 from the newest result' } },
    },
  },
  {
    name: 'browser_type',
    description:
      'Replace the text of a field with this text, or pick the dropdown option with this text. Returns what changed and the new list.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['ref', 'text'],
      properties: {
        ref: {
          type: 'string',
          maxLength: 12,
          description:
            'A ref like e3 of a textbox, searchbox, password, combobox, listbox or spinbutton (number field) item',
        },
        text: { type: 'string', maxLength: 2000, description: 'The text to type, or the option to pick' },
        press: {
          type: 'string',
          enum: ['Enter', 'Tab'],
          description: 'A key to press after typing. Enter submits a search box',
        },
      },
    },
  },
  {
    name: 'browser_press',
    description: 'Press one key in the page. Enter submits, Escape closes a menu or popup.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      required: ['key'],
      properties: {
        key: {
          type: 'string',
          enum: [
            'Enter',
            'Escape',
            'Tab',
            'Shift+Tab',
            'ArrowDown',
            'ArrowUp',
            'ArrowLeft',
            'ArrowRight',
            'PageDown',
            'PageUp',
            'Home',
            'End',
            'Backspace',
            'Space',
          ],
        },
      },
    },
  },
  {
    name: 'browser_snapshot',
    description:
      'List the items of the page again. Use offset to see more items ("next offset N" of the last result), or find to list only items with these words (offset is ignored when find is set).',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        offset: {
          type: 'integer',
          minimum: 0,
          maximum: 3000,
          description: 'Item to start at, from "next offset". Default 0; ignored when find is set',
        },
        find: { type: 'string', maxLength: 100, description: 'Only items whose line has these words' },
      },
    },
  },
  {
    name: 'browser_read',
    description:
      'Read the text of the page as Markdown, 12000 characters at a time. When the result says "next offset N", call again with offset N.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: {
        offset: { type: 'integer', minimum: 0, maximum: 500000, description: 'Character to start at. Default 0' },
        find: { type: 'string', maxLength: 100, description: 'Only paragraphs with these words' },
      },
    },
  },
  {
    name: 'browser_scroll',
    description: 'Scroll the page one screen to load more content. Returns what changed and the new list.',
    inputSchema: {
      type: 'object',
      additionalProperties: false,
      properties: { direction: { type: 'string', enum: ['down', 'up'], description: 'Default down' } },
    },
  },
  {
    name: 'browser_back',
    description: 'Go back to the previous page of the tab. Returns the list of that page.',
    inputSchema: { type: 'object', additionalProperties: false, properties: {} },
  },
] as const;

export const IMAGE_TOOL_DEFINITIONS = [...TEXT_TOOL_DEFINITIONS, SCREENSHOT_TOOL] as const;

export interface BrowserConfig {
  /** The host's socket path or named pipe; '' when the env names none. */
  endpoint: string;
  /** The session's key; '' when the env holds none that reads as one. */
  key: string;
  /** The model took images when the session started: `browser_screenshot` is listed. */
  images: boolean;
}

/** `MLX_BROWSER_ENDPOINT`, `MLX_BROWSER_KEY` and `MLX_BROWSER_IMAGES` (`1` lists the screenshot tool). */
export function readBrowserConfig(env: NodeJS.ProcessEnv): BrowserConfig {
  const key = env.MLX_BROWSER_KEY ?? '';
  return {
    endpoint: env.MLX_BROWSER_ENDPOINT ?? '',
    key: isKeyText(key) ? key : '',
    images: env.MLX_BROWSER_IMAGES === '1',
  };
}

function endsWith(value: string, suffix: string): boolean {
  return value.length >= suffix.length && value.slice(value.length - suffix.length) === suffix;
}

/**
 * Deletes the `MLX_BROWSER_*`, `MLX_GMAIL_*` and `PORTATO_GOOGLE_*` variables, `XAI_API_KEY`, and every name that ends
 * in `_API_KEY`, `_TOKEN` or `_SECRET`.
 */
export function scrubEnv(env: NodeJS.ProcessEnv): void {
  for (const name of Object.keys(env)) {
    if (
      name.startsWith('MLX_BROWSER_') ||
      name.startsWith('MLX_GMAIL_') ||
      name.startsWith('PORTATO_GOOGLE_') ||
      name === 'XAI_API_KEY' ||
      endsWith(name, '_API_KEY') ||
      endsWith(name, '_TOKEN') ||
      endsWith(name, '_SECRET')
    ) {
      delete env[name];
    }
  }
}

export interface BrowserDeps {
  /**
   * Books one call with the host as `id`, under the request `toolCallId`; `live` is read as the line goes out (false:
   * a retire of `toolCallId` goes in its place). Resolves to whether the booking went out. Tests pass a fake.
   */
  reserve: (
    target: BrokerTarget,
    id: string,
    toolCallId: string,
    call: BrowserCall,
    live: () => boolean,
  ) => Promise<boolean>;
  /** Runs the call booked as `id`; `signal` closes the connection. */
  run: (target: BrokerTarget, id: string, signal: AbortSignal) => Promise<BrokerReply>;
  /** Drops the booking `id` at the host. */
  drop: (target: BrokerTarget, id: string) => Promise<void>;
  /** Spends the grant of `toolCallId` at the host, booking nothing. */
  retire: (target: BrokerTarget, toolCallId: string) => Promise<void>;
}

export const PRODUCTION_DEPS: BrowserDeps = {
  reserve: (target, id, toolCallId, call, live) => reserveCall(target, id, toolCallId, call, live),
  run: (target, id, signal) => runCall(target, id, signal),
  drop: (target, id) => dropCall(target, id),
  retire: (target, toolCallId) => retireCall(target, toolCallId),
};

function errorReply(code: 'bad-request' | 'off', reason: string | null = null): BrokerReply {
  return { text: formatErrorText(code, reason), image: null };
}

/**
 * A call booked as its frame arrived, and where it is on the wire: `reserved` once its booking line went out (the host
 * may hold it), `running` once its run was asked; `dropped` once the agent cancelled it.
 */
interface Booked {
  id: string;
  booked: Promise<void>;
  reserved?: true;
  running?: true;
  dropped?: true;
}

/** A call as its frame arrived: its reply, when it never reaches the host, or its booking. */
export type BrowserBooking = { reply: BrokerReply } | Booked;

export class BrowserTools {
  private readonly config: BrowserConfig;
  private readonly deps: BrowserDeps;
  /** The last booking sent: each waits for the one before, so bookings reach the host in frame order. */
  private booking: Promise<void> = Promise.resolve();

  constructor(config: BrowserConfig, deps: BrowserDeps = PRODUCTION_DEPS) {
    this.config = config;
    this.deps = deps;
  }

  definitions(): readonly unknown[] {
    return this.config.images ? IMAGE_TOOL_DEFINITIONS : TEXT_TOOL_DEFINITIONS;
  }

  /**
   * A `tools/call` frame arrived: the call is booked with the host now, before it waits its turn, under the tool call
   * id of the permission request that allowed it. A frame that names none comes from an agent older than the app: it
   * is refused, there is no other way to bind it. A screenshot is booked even when it is not listed: the host checks
   * the model. A call the agent cancelled before its booking line went out (an earlier one is slow, or its connection
   * was still opening) books nothing: a retire spends its grant in its place, so no Stop meanwhile counts it.
   */
  reserve(name: string, args: unknown, toolCallId: string | null): BrowserBooking {
    const call = readBrowserArgs(name, args);
    if (call === null || name !== call.tool) return { reply: errorReply('bad-request') };
    if (this.config.endpoint === '' || this.config.key === '') return { reply: errorReply('off') };
    if (!isToolCallId(toolCallId)) return { reply: errorReply('off', AGENT_UPDATE_REASON) };
    const target = this.target();
    const booking: Booked = { id: newBookingId(), booked: this.booking };
    booking.booked = this.booking
      .then(() =>
        booking.dropped === true
          ? this.deps.retire(target, toolCallId)
          : this.deps
              .reserve(target, booking.id, toolCallId, call, () => booking.dropped !== true)
              .then((sent) => {
                if (sent) booking.reserved = true;
              }),
      )
      .catch(() => {});
    this.booking = booking.booked;
    return booking;
  }

  /**
   * The agent cancelled the call, waiting or in its turn; where its booking is on the wire decides. Not sent yet: a
   * retire goes in its place ({@link reserve}). Sent: dropped as soon as its line was answered, not when the call's
   * turn comes, so a Stop meanwhile does not count it as its owner's. Running: its signal closes the run, which drops
   * it. A call that was not running then asks nothing in its turn.
   */
  drop(booking: BrowserBooking): void {
    if ('reply' in booking || booking.dropped === true) return;
    booking.dropped = true;
    if (booking.running === true) return;
    const target = this.target();
    void booking.booked
      .then(() => (booking.reserved === true ? this.deps.drop(target, booking.id) : undefined))
      .catch(() => {});
  }

  /** The booked call in its turn, once its booking reached the host; `signal` aborts when the agent cancels it. */
  async call(booking: BrowserBooking, signal: AbortSignal): Promise<BrokerReply> {
    if ('reply' in booking) return booking.reply;
    await booking.booked;
    if (booking.dropped === true) return lostReply();
    booking.running = true;
    try {
      return await this.deps.run(this.target(), booking.id, signal);
    } catch {
      return lostReply();
    }
  }

  private target(): BrokerTarget {
    return { endpoint: this.config.endpoint, key: this.config.key };
  }
}
