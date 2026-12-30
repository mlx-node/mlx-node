/**
 * Output guard for `mlx delegate` headless runs.
 *
 * `mlx-agent` in `-p` headless mode returns exit code 0 even when a tool call
 * is cancelled by a permission check (`stopReason: "cancelled"`) or refused,
 * writing only a newline in `plain` mode. This module inspects the structured
 * stream from `mlx-agent` — streaming plain text live when the caller expects
 * plain output, or forwarding structured bytes verbatim — and turns blocked,
 * cancelled, or answerless turns into a clear stderr diagnostic and exit code 1.
 */

import { StringDecoder } from 'node:string_decoder';

import { agentOptionConsumesNext } from './agent/args.js';

export type DelegateOutputMode = 'plain' | 'json' | 'streaming-json' | 'streaming-messages-json';

export interface DelegateOutputIo {
  stdout?: Pick<NodeJS.WriteStream, 'write'>;
  stderr?: Pick<NodeJS.WriteStream, 'write'>;
  /** Override max bytes buffered for `--output-format json` verification (primarily for tests). */
  maxJsonInspectBytes?: number;
}

export interface DelegateOutputGuard {
  onStdoutChunk(chunk: Buffer | string): void;
  finish(exitCode: number): number;
}

const VALID_OUTPUT_FORMATS: ReadonlySet<DelegateOutputMode> = new Set([
  'plain',
  'json',
  'streaming-json',
  'streaming-messages-json',
]);

/** Max stdout bytes buffered for single-object `--output-format json` inspection (32 MiB). */
export const MAX_JSON_INSPECT_BYTES = 32 * 1024 * 1024;

function normalizeFormat(raw: string): DelegateOutputMode | undefined {
  const lowered = raw.trim().toLowerCase();
  if (VALID_OUTPUT_FORMATS.has(lowered as DelegateOutputMode)) {
    return lowered as DelegateOutputMode;
  }
  return undefined;
}

/**
 * Resolve the caller's requested headless `--output-format` without touching
 * option values or literal positional text after `--`.
 *
 * Matches `mlx-agent` precedence (`main.rs`): when `--json-schema` is present,
 * both implicit and explicit `plain` promote to `json`.
 */
export function detectOutputFormat(argv: readonly string[]): DelegateOutputMode {
  let explicit: DelegateOutputMode | undefined;
  let hasJsonSchema = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--') break;
    if (arg === '--output-format') {
      const value = argv[i + 1];
      if (value !== undefined) {
        explicit = normalizeFormat(value) ?? explicit;
        i++;
      }
      continue;
    }
    if (arg.startsWith('--output-format=')) {
      const value = arg.slice('--output-format='.length);
      explicit = normalizeFormat(value) ?? explicit;
      continue;
    }
    if (arg === '--json-schema') {
      hasJsonSchema = true;
      if (i + 1 < argv.length) i++;
      continue;
    }
    if (arg.startsWith('--json-schema=')) {
      hasJsonSchema = true;
      continue;
    }
    if (agentOptionConsumesNext(argv, i)) {
      if (i + 1 < argv.length) i++;
    }
  }

  if (hasJsonSchema && (explicit === undefined || explicit === 'plain')) {
    return 'json';
  }
  return explicit ?? 'plain';
}

/**
 * Rewrite `argv` so `mlx-agent` emits `streaming-json` for our plain-mode
 * output guard without introducing a duplicate `--output-format` flag if the
 * caller explicitly passed `--output-format plain`.
 */
export function withStreamingJsonForPlain(argv: readonly string[]): string[] {
  const out = [...argv];
  let replaced = false;

  for (let i = 0; i < out.length; i++) {
    const arg = out[i]!;
    if (arg === '--') break;
    if (arg === '--output-format') {
      if (i + 1 < out.length) {
        out[i + 1] = 'streaming-json';
        replaced = true;
        i++;
      }
      continue;
    }
    if (arg.startsWith('--output-format=')) {
      out[i] = '--output-format=streaming-json';
      replaced = true;
      continue;
    }
    if (agentOptionConsumesNext(out, i)) {
      if (i + 1 < out.length) i++;
    }
  }

  return replaced ? out : ['--output-format', 'streaming-json', ...out];
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function extractContentTexts(content: unknown): string[] {
  const out: string[] = [];
  if (typeof content === 'string') {
    if (content.trim() !== '') out.push(content.trim());
    return out;
  }
  if (!Array.isArray(content)) return out;
  for (const item of content) {
    const rec = asRecord(item);
    if (!rec) continue;
    if (typeof rec.text === 'string' && rec.text.trim() !== '') {
      out.push(rec.text.trim());
      continue;
    }
    const nested = asRecord(rec.content);
    if (nested && typeof nested.text === 'string' && nested.text.trim() !== '') {
      out.push(nested.text.trim());
    }
  }
  return out;
}

function isPermissionCancelText(reason: string): boolean {
  const lower = reason.toLowerCase();
  return (
    lower.includes('user cancelled the execution') ||
    lower.includes('auto mode blocked') ||
    lower.includes('permission') ||
    lower.includes('not pre-approved')
  );
}

function isBlockedStopReason(reason: string | undefined): boolean {
  return reason === 'cancelled' || reason === 'refusal';
}

function formatBlockedDiagnostic(params: {
  stopReason?: string;
  errorMessage?: string;
  maxTurnsReached?: boolean;
  blockedReason?: string;
  emptyResult?: boolean;
}): string {
  const { stopReason, errorMessage, maxTurnsReached, blockedReason, emptyResult } = params;
  if (errorMessage !== undefined && errorMessage.trim() !== '') {
    return `mlx delegate: ${errorMessage.trim()}`;
  }
  if (maxTurnsReached) {
    return 'mlx delegate: stopped (max_turns_reached).';
  }
  if (isBlockedStopReason(stopReason)) {
    if (blockedReason) {
      const hint = isPermissionCancelText(blockedReason)
        ? ' Pass --caller-approved after approving the task, or adjust permission rules.'
        : '';
      return `mlx delegate: stopped (${stopReason}): ${blockedReason}${hint}`;
    }
    const hint =
      stopReason === 'cancelled'
        ? ' A tool call may have been cancelled by permissions; pass --caller-approved after approving the task.'
        : '';
    return `mlx delegate: stopped (${stopReason}).${hint}`;
  }
  if (blockedReason) {
    const hint = isPermissionCancelText(blockedReason)
      ? ' Pass --caller-approved after approving the task, or adjust permission rules.'
      : '';
    return `mlx delegate: tool execution blocked and no answer was produced: ${blockedReason}${hint}`;
  }
  if (emptyResult) {
    return 'mlx delegate: worker exited without producing an answer.';
  }
  return 'mlx delegate: worker failed.';
}

/**
 * Create a streaming stdout inspector for `mlx delegate`.
 *
 * - `'plain'`: consumes `streaming-json` NDJSON from `mlx-agent` using a
 *   stateful UTF-8 decoder, writes `text` chunks live to `stdout`, and converts
 *   cancelled/blocked/empty turns into a stderr diagnostic and exit code 1.
 * - `'json' | 'streaming-json' | 'streaming-messages-json'`: forwards every
 *   stdout buffer verbatim while inspecting with a stateful UTF-8 decoder, and
 *   converts cancelled/refusal/error/blocked-empty/answerless turns into a
 *   stderr diagnostic and exit code 1.
 */
export function createDelegateOutputGuard(mode: DelegateOutputMode, io: DelegateOutputIo = {}): DelegateOutputGuard {
  const stdout = io.stdout ?? process.stdout;
  const stderr = io.stderr ?? process.stderr;
  const maxJsonBytes = io.maxJsonInspectBytes ?? MAX_JSON_INSPECT_BYTES;
  const decoder = new StringDecoder('utf8');

  let lineBuffer = '';
  let jsonBuffer = '';
  let jsonBufferOverflow = false;

  let hasText = false;
  let hasNonWhitespaceText = false;
  let hasValidStructuredOutput = false;
  let lastEndedWithNewline = false;
  let blockedByPermission = false;
  let hasTextAfterLastBlock = false;

  let stopReason: string | undefined;
  let isError = false;
  let errorMessage: string | undefined;
  let maxTurnsReached = false;
  const failedTools: string[] = [];

  const inspectStructuredFields = (parsed: Record<string, unknown>): void => {
    if (typeof parsed.structuredOutputError === 'string' && parsed.structuredOutputError.trim() !== '') {
      isError = true;
      errorMessage = parsed.structuredOutputError;
      return;
    }
    if (typeof parsed.structured_output_error === 'string' && parsed.structured_output_error.trim() !== '') {
      isError = true;
      errorMessage = parsed.structured_output_error;
      return;
    }
    if ('structuredOutput' in parsed && parsed.structuredOutput !== undefined) {
      hasValidStructuredOutput = true;
    }
    if ('structured_output' in parsed && parsed.structured_output !== undefined && parsed.structured_output !== null) {
      hasValidStructuredOutput = true;
    }
  };

  const inspectAcpEvent = (parsed: Record<string, unknown>, emitPlain: boolean): void => {
    const type = parsed.type;
    if (type === 'text' && typeof parsed.data === 'string') {
      if (emitPlain && parsed.data.length > 0) {
        stdout.write(parsed.data);
      }
      if (parsed.data.length > 0) {
        hasText = true;
        if (parsed.data.trim().length > 0) {
          hasNonWhitespaceText = true;
          hasTextAfterLastBlock = true;
        }
        lastEndedWithNewline = parsed.data.endsWith('\n');
      }
      return;
    }
    if (type === 'tool_call_update' && parsed.status === 'failed') {
      for (const text of extractContentTexts(parsed.content)) {
        failedTools.push(text);
        if (isPermissionCancelText(text)) {
          blockedByPermission = true;
          hasTextAfterLastBlock = false;
        }
      }
      return;
    }
    if (type === 'error' && typeof parsed.message === 'string') {
      isError = true;
      errorMessage = parsed.message;
      return;
    }
    if (type === 'max_turns_reached') {
      maxTurnsReached = true;
      return;
    }
    if (type === 'end') {
      if (typeof parsed.stopReason === 'string') stopReason = parsed.stopReason;
      else if (typeof parsed.stop_reason === 'string') stopReason = parsed.stop_reason;
      inspectStructuredFields(parsed);
    }
  };

  const inspectMessagesEvent = (parsed: Record<string, unknown>): void => {
    const type = parsed.type;
    if (type === 'assistant') {
      const msg = asRecord(parsed.message);
      const content = msg?.content;
      if (Array.isArray(content)) {
        for (const block of content) {
          const rec = asRecord(block);
          if (rec?.type === 'text' && typeof rec.text === 'string' && rec.text.trim() !== '') {
            hasText = true;
            hasNonWhitespaceText = true;
            hasTextAfterLastBlock = true;
          }
        }
      }
      return;
    }
    if (type === 'user') {
      const msg = asRecord(parsed.message);
      const content = msg?.content;
      if (Array.isArray(content)) {
        for (const block of content) {
          const rec = asRecord(block);
          if (rec?.type === 'tool_result' && rec.is_error === true) {
            for (const text of extractContentTexts(rec.content)) {
              failedTools.push(text);
              if (isPermissionCancelText(text)) {
                blockedByPermission = true;
                hasTextAfterLastBlock = false;
              }
            }
          }
        }
      }
      return;
    }
    if (type === 'result') {
      if (parsed.is_error === true) isError = true;
      if (typeof parsed.stop_reason === 'string') stopReason = parsed.stop_reason;
      else if (typeof parsed.stopReason === 'string') stopReason = parsed.stopReason;
      if (typeof parsed.result === 'string' && parsed.result.trim() !== '') {
        hasText = true;
        hasNonWhitespaceText = true;
      }
      inspectStructuredFields(parsed);
      if (Array.isArray(parsed.errors)) {
        const firstErr = parsed.errors.find((e) => typeof e === 'string' && e.trim() !== '');
        if (typeof firstErr === 'string' && firstErr !== stopReason) {
          errorMessage = firstErr;
        }
      }
      return;
    }
    if (type === 'error') {
      isError = true;
      if (typeof parsed.message === 'string') errorMessage = parsed.message;
    }
  };

  const processLine = (rawLine: string): void => {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
    const trimmed = line.trim();
    if (trimmed === '') return;

    let parsedVal: unknown;
    try {
      parsedVal = JSON.parse(trimmed);
    } catch {
      if (mode === 'plain') {
        stdout.write(`${line}\n`);
        hasText = true;
        hasNonWhitespaceText = true;
        lastEndedWithNewline = true;
      }
      return;
    }

    const parsed = asRecord(parsedVal);
    if (!parsed) return;

    if (mode === 'plain') {
      inspectAcpEvent(parsed, true);
    } else if (mode === 'streaming-json') {
      inspectAcpEvent(parsed, false);
    } else if (mode === 'streaming-messages-json') {
      inspectMessagesEvent(parsed);
    }
  };

  const feedLines = (text: string): void => {
    lineBuffer += text;
    let nl = lineBuffer.indexOf('\n');
    while (nl !== -1) {
      const line = lineBuffer.slice(0, nl);
      lineBuffer = lineBuffer.slice(nl + 1);
      processLine(line);
      nl = lineBuffer.indexOf('\n');
    }
  };

  const appendJsonText = (text: string): void => {
    if (jsonBufferOverflow || text.length === 0) return;
    if (jsonBuffer.length + text.length > maxJsonBytes) {
      jsonBufferOverflow = true;
      jsonBuffer = '';
    } else {
      jsonBuffer += text;
    }
  };

  return {
    onStdoutChunk(chunk: Buffer | string): void {
      const text = typeof chunk === 'string' ? chunk : decoder.write(chunk);
      if (mode === 'plain') {
        feedLines(text);
        return;
      }
      // Structured modes always forward stdout byte-for-byte.
      stdout.write(chunk);
      if (mode === 'json') {
        appendJsonText(text);
        return;
      }
      feedLines(text);
    },

    finish(exitCode: number): number {
      const decodedTail = decoder.end();
      if (mode === 'json') {
        appendJsonText(decodedTail);
        if (!jsonBufferOverflow && jsonBuffer.trim() !== '') {
          try {
            const parsed = asRecord(JSON.parse(jsonBuffer.trim()));
            if (parsed) {
              if (typeof parsed.stopReason === 'string') stopReason = parsed.stopReason;
              else if (typeof parsed.stop_reason === 'string') stopReason = parsed.stop_reason;
              if (typeof parsed.text === 'string' && parsed.text.trim() !== '') {
                hasText = true;
                hasNonWhitespaceText = true;
              }
              if (parsed.is_error === true) isError = true;
              if (typeof parsed.error === 'string') {
                isError = true;
                errorMessage = parsed.error;
              }
              inspectStructuredFields(parsed);
            }
          } catch {
            // Non-JSON output is left for the caller to handle.
          }
        }
      } else {
        if (decodedTail !== '') feedLines(decodedTail);
        if (lineBuffer.trim() !== '') {
          processLine(lineBuffer);
          lineBuffer = '';
        }
      }

      if (mode === 'plain' && hasText && !lastEndedWithNewline) {
        stdout.write('\n');
      }

      if (exitCode !== 0) return exitCode;

      if (mode === 'json' && jsonBufferOverflow) {
        stderr.write('mlx delegate: JSON output exceeded inspection limit and could not be verified.\n');
        return 1;
      }

      const hasAnswer = hasNonWhitespaceText || hasValidStructuredOutput;
      const answeredAfterBlock = !blockedByPermission || hasTextAfterLastBlock || hasValidStructuredOutput;
      const blockedReason = failedTools.length > 0 ? failedTools[failedTools.length - 1] : undefined;
      const blockedByStop = isBlockedStopReason(stopReason) || isError || maxTurnsReached;
      const emptyResult = !hasAnswer || !answeredAfterBlock;

      if (blockedByStop || emptyResult) {
        const message = formatBlockedDiagnostic({
          stopReason,
          errorMessage,
          maxTurnsReached,
          blockedReason,
          emptyResult,
        });
        stderr.write(`${message}\n`);
        return 1;
      }

      return 0;
    },
  };
}
