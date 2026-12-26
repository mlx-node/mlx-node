/**
 * Local socket wire protocol between `mlx_imessage` (stdio MCP server) and `IMessageBroker` (Control Panel host).
 * Zero imports: shared by child and host.
 */

export const REQUEST_MAX_BYTES = 64 * 1024;
export const REPLY_MAX_BYTES = 512 * 1024;
export const REQUEST_ARRIVE_MS = 5_000;
export const HOST_READ_MS = 30_000;
export const CLIENT_WAIT_MS = 45_000;
export const KEY_HEX_CHARS = 64;

export type IMessageBrokerRequest =
  | { tool: 'list_chats'; limit: number; query: string | null }
  | { tool: 'get_messages'; chatId: string; since: string | null; limit: number }
  | {
      tool: 'search_messages';
      query: string;
      contact: string | null;
      since: string | null;
      until: string | null;
      limit: number;
    }
  | { tool: 'send_message'; target: string; text: string; attachmentPath: string | null };

export interface IMessageBrokerAsk {
  v: 1;
  key: string;
  request: IMessageBrokerRequest;
}

/** Exact 64 lowercase hex characters (32 random bytes). */
export function isKeyText(value: unknown): value is string {
  if (typeof value !== 'string' || value.length !== KEY_HEX_CHARS) return false;
  for (let i = 0; i < value.length; i++) {
    const c = value.charCodeAt(i);
    if (!((c >= 48 && c <= 57) || (c >= 97 && c <= 102))) return false;
  }
  return true;
}

export function askLine(key: string, request: IMessageBrokerRequest): string {
  const payload: IMessageBrokerAsk = { v: 1, key, request };
  return `${JSON.stringify(payload)}\n`;
}

export function replyLine(text: string): string {
  return `${JSON.stringify({ v: 1, text })}\n`;
}

export function readReplyLine(line: string): string | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch {
    return null;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null;
  const rec = parsed as Record<string, unknown>;
  if (rec.v !== 1 || typeof rec.text !== 'string' || Object.keys(rec).length !== 2) return null;
  return rec.text;
}
