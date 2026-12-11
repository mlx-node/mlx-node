/**
 * Hand-written (zero-regex) TOML parser for reading `mlx-agent` marketplace policy and config layers.
 *
 * Parses standard TOML tables, array-of-tables (`[[...]]`), dotted keys, quoted keys, inline tables,
 * multi-line arrays, basic/literal/multi-line strings, booleans, numbers, and RFC 3339 dates/times so
 * unrelated sections (`[mcp_servers]`, `[models]`, etc.) parse cleanly without logging or retaining secrets.
 */

export type TomlParseResult = { ok: true; data: Record<string, unknown> } | { ok: false; error: string };

const MAX_NESTING_DEPTH = 64;

class TomlSyntaxError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TomlSyntaxError';
  }
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function createTable(): Record<string, unknown> {
  return Object.create(null) as Record<string, unknown>;
}

function defineProp(target: Record<string, unknown>, key: string, value: unknown): void {
  Object.defineProperty(target, key, {
    value,
    enumerable: true,
    writable: true,
    configurable: true,
  });
}

function isDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x39;
}

function isHexDigit(code: number): boolean {
  return isDigit(code) || (code >= 0x61 && code <= 0x66) || (code >= 0x41 && code <= 0x46);
}

function isOctalDigit(code: number): boolean {
  return code >= 0x30 && code <= 0x37;
}

function isBinaryDigit(code: number): boolean {
  return code === 0x30 || code === 0x31;
}

function isBareKeyChar(code: number): boolean {
  return (
    (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x61 && code <= 0x7a) ||
    isDigit(code) ||
    code === 0x5f || // _
    code === 0x2d // -
  );
}

function isInlineWs(code: number): boolean {
  return code === 0x20 || code === 0x09;
}

function isValueDelimiter(code: number): boolean {
  return (
    code === 0x20 ||
    code === 0x09 ||
    code === 0x0a ||
    code === 0x0d ||
    code === 0x23 || // #
    code === 0x2c || // ,
    code === 0x5d || // ]
    code === 0x7d // }
  );
}

function isValidDigitSeq(text: string, check: (code: number) => boolean): boolean {
  if (text.length === 0) return false;
  let prevUnderscore = false;
  for (let i = 0; i < text.length; i += 1) {
    const code = text.charCodeAt(i);
    if (code === 0x5f) {
      if (i === 0 || i === text.length - 1 || prevUnderscore) return false;
      prevUnderscore = true;
    } else if (check(code)) {
      prevUnderscore = false;
    } else {
      return false;
    }
  }
  return true;
}

function isValidDecimalIntDigits(text: string): boolean {
  if (text.length === 0) return false;
  if (text === '0') return true;
  if (text.charCodeAt(0) === 0x30) return false;
  return isValidDigitSeq(text, isDigit);
}

function stripUnderscores(text: string): string {
  if (!text.includes('_')) return text;
  let out = '';
  for (let i = 0; i < text.length; i += 1) {
    const ch = text.charAt(i);
    if (ch !== '_') out += ch;
  }
  return out;
}

function parseTomlInteger(token: string): number | null {
  if (token.length === 0) return null;

  if (token.startsWith('0x')) {
    const body = token.slice(2);
    if (!isValidDigitSeq(body, isHexDigit)) return null;
    return Number.parseInt(stripUnderscores(body), 16);
  }
  if (token.startsWith('0o')) {
    const body = token.slice(2);
    if (!isValidDigitSeq(body, isOctalDigit)) return null;
    return Number.parseInt(stripUnderscores(body), 8);
  }
  if (token.startsWith('0b')) {
    const body = token.slice(2);
    if (!isValidDigitSeq(body, isBinaryDigit)) return null;
    return Number.parseInt(stripUnderscores(body), 2);
  }

  let sign = '';
  let body = token;
  if (token.startsWith('+') || token.startsWith('-')) {
    sign = token.charAt(0);
    body = token.slice(1);
  }
  if (!isValidDecimalIntDigits(body)) return null;
  const value = Number(`${sign}${stripUnderscores(body)}`);
  return Number.isNaN(value) ? null : value;
}

function parseTomlFloat(token: string): number | null {
  if (token.length === 0) return null;

  let sign = '';
  let body = token;
  if (token.startsWith('+') || token.startsWith('-')) {
    sign = token.charAt(0);
    body = token.slice(1);
  }

  if (body === 'inf') return sign === '-' ? -Infinity : Infinity;
  if (body === 'nan') return Number.NaN;

  const expIdxLower = body.indexOf('e');
  const expIdxUpper = body.indexOf('E');
  if (expIdxLower !== -1 && expIdxUpper !== -1) return null;
  const expIdx = expIdxLower !== -1 ? expIdxLower : expIdxUpper;

  let mantissa = body;
  let expPart: string | null = null;
  if (expIdx !== -1) {
    if (body.indexOf('e', expIdx + 1) !== -1 || body.indexOf('E', expIdx + 1) !== -1) return null;
    mantissa = body.slice(0, expIdx);
    expPart = body.slice(expIdx + 1);
    if (expPart.startsWith('+') || expPart.startsWith('-')) {
      expPart = expPart.slice(1);
    }
    if (!isValidDigitSeq(expPart, isDigit)) return null;
  }

  const dotIdx = mantissa.indexOf('.');
  if (dotIdx === -1 && expPart === null) return null;

  if (dotIdx !== -1) {
    if (mantissa.indexOf('.', dotIdx + 1) !== -1) return null;
    const intPart = mantissa.slice(0, dotIdx);
    const fracPart = mantissa.slice(dotIdx + 1);
    if (!isValidDecimalIntDigits(intPart) || !isValidDigitSeq(fracPart, isDigit)) return null;
  } else if (!isValidDecimalIntDigits(mantissa)) {
    return null;
  }

  const value = Number(`${sign}${stripUnderscores(body)}`);
  return Number.isNaN(value) ? null : value;
}

function parseTwoDigits(text: string, offset: number): number {
  const c0 = text.charCodeAt(offset);
  const c1 = text.charCodeAt(offset + 1);
  if (!isDigit(c0) || !isDigit(c1)) return -1;
  return (c0 - 0x30) * 10 + (c1 - 0x30);
}

function isDatePart(text: string): boolean {
  if (text.length !== 10) return false;
  if (text.charCodeAt(4) !== 0x2d || text.charCodeAt(7) !== 0x2d) return false;
  for (let i = 0; i < 4; i += 1) {
    if (!isDigit(text.charCodeAt(i))) return false;
  }
  const month = parseTwoDigits(text, 5);
  const day = parseTwoDigits(text, 8);
  return month >= 1 && month <= 12 && day >= 1 && day <= 31;
}

function isTimePart(text: string): boolean {
  if (text.length < 8) return false;
  if (text.charCodeAt(2) !== 0x3a || text.charCodeAt(5) !== 0x3a) return false;
  const hour = parseTwoDigits(text, 0);
  const minute = parseTwoDigits(text, 3);
  const second = parseTwoDigits(text, 6);
  if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 60) return false;
  if (text.length === 8) return true;
  if (text.charCodeAt(8) !== 0x2e || text.length < 10) return false;
  for (let i = 9; i < text.length; i += 1) {
    if (!isDigit(text.charCodeAt(i))) return false;
  }
  return true;
}

function isOffsetTimePart(text: string): boolean {
  if (text.length < 9) return false;
  const last = text.charAt(text.length - 1);
  if (last === 'Z' || last === 'z') {
    return isTimePart(text.slice(0, -1));
  }
  if (text.length < 14) return false;
  const offsetStart = text.length - 6;
  const sign = text.charAt(offsetStart);
  if ((sign !== '+' && sign !== '-') || text.charCodeAt(offsetStart + 3) !== 0x3a) return false;
  const offH = parseTwoDigits(text, offsetStart + 1);
  const offM = parseTwoDigits(text, offsetStart + 4);
  if (offH < 0 || offH > 23 || offM < 0 || offM > 59) return false;
  return isTimePart(text.slice(0, offsetStart));
}

function isTomlDateOrTime(token: string): boolean {
  if (isDatePart(token) || isTimePart(token)) return true;
  if (token.length > 11 && isDatePart(token.slice(0, 10))) {
    const sep = token.charAt(10);
    if (sep === 'T' || sep === 't' || sep === ' ') {
      const rest = token.slice(11);
      return isTimePart(rest) || isOffsetTimePart(rest);
    }
  }
  return false;
}

class TomlParser {
  private readonly src: string;
  private readonly len: number;
  private pos = 0;

  private readonly root: Record<string, unknown> = createTable();
  private currentTable: Record<string, unknown> = this.root;
  private readonly explicitTables = new WeakSet<object>();
  private readonly dottedDefinedTables = new WeakSet<object>();
  private readonly inlineTables = new WeakSet<object>();
  private readonly arrayTables = new WeakSet<unknown[]>();

  constructor(input: string) {
    this.src = input.startsWith('\uFEFF') ? input.slice(1) : input;
    this.len = this.src.length;
  }

  parse(): Record<string, unknown> {
    while (this.pos < this.len) {
      this.skipWsAndComments();
      if (this.pos >= this.len) break;

      const ch = this.src.charCodeAt(this.pos);
      if (ch === 0x5b) {
        if (this.pos + 1 < this.len && this.src.charCodeAt(this.pos + 1) === 0x5b) {
          this.parseArrayOfTablesHeader();
        } else {
          this.parseTableHeader();
        }
      } else {
        this.parseKeyValueStatement();
      }
    }
    return this.root;
  }

  private skipInlineWs(): void {
    while (this.pos < this.len && isInlineWs(this.src.charCodeAt(this.pos))) {
      this.pos += 1;
    }
  }

  private skipComment(): void {
    if (this.pos >= this.len || this.src.charCodeAt(this.pos) !== 0x23) return;
    this.pos += 1;
    while (this.pos < this.len) {
      const code = this.src.charCodeAt(this.pos);
      if (code === 0x0a) break;
      if (code === 0x0d) {
        if (this.pos + 1 < this.len && this.src.charCodeAt(this.pos + 1) === 0x0a) break;
        throw new TomlSyntaxError('Bare CR in comment');
      }
      if ((code < 0x20 && code !== 0x09) || code === 0x7f) {
        throw new TomlSyntaxError('Invalid control character in comment');
      }
      this.pos += 1;
    }
  }

  private consumeNewlineIfPresent(): boolean {
    if (this.pos >= this.len) return false;
    const code = this.src.charCodeAt(this.pos);
    if (code === 0x0a) {
      this.pos += 1;
      return true;
    }
    if (code === 0x0d) {
      if (this.pos + 1 < this.len && this.src.charCodeAt(this.pos + 1) === 0x0a) {
        this.pos += 2;
        return true;
      }
      throw new TomlSyntaxError('Bare CR is not allowed in TOML');
    }
    return false;
  }

  private skipWsAndComments(): void {
    while (this.pos < this.len) {
      this.skipInlineWs();
      if (this.pos >= this.len) break;
      const code = this.src.charCodeAt(this.pos);
      if (code === 0x23) {
        this.skipComment();
        continue;
      }
      if (this.consumeNewlineIfPresent()) continue;
      break;
    }
  }

  private expectEndOfLine(): void {
    this.skipInlineWs();
    if (this.pos < this.len && this.src.charCodeAt(this.pos) === 0x23) {
      this.skipComment();
    }
    if (this.pos >= this.len) return;
    if (!this.consumeNewlineIfPresent()) {
      throw new TomlSyntaxError(`Unexpected trailing character at offset ${this.pos}`);
    }
  }

  private parseEscape(): string {
    // Caller is on `\`
    this.pos += 1;
    if (this.pos >= this.len) throw new TomlSyntaxError('Unterminated escape sequence');
    const ch = this.src.charAt(this.pos);
    this.pos += 1;
    if (ch === 'b') return '\b';
    if (ch === 't') return '\t';
    if (ch === 'n') return '\n';
    if (ch === 'f') return '\f';
    if (ch === 'r') return '\r';
    if (ch === '"') return '"';
    if (ch === '\\') return '\\';
    if (ch === 'u') return this.parseUnicodeEscape(4);
    if (ch === 'U') return this.parseUnicodeEscape(8);
    throw new TomlSyntaxError('Invalid escape sequence');
  }

  private parseUnicodeEscape(digits: number): string {
    if (this.pos + digits > this.len) throw new TomlSyntaxError('Truncated Unicode escape');
    for (let i = 0; i < digits; i += 1) {
      if (!isHexDigit(this.src.charCodeAt(this.pos + i))) {
        throw new TomlSyntaxError('Invalid hex digit in Unicode escape');
      }
    }
    const hex = this.src.slice(this.pos, this.pos + digits);
    this.pos += digits;
    const codePoint = Number.parseInt(hex, 16);
    if (codePoint > 0x10ffff || (codePoint >= 0xd800 && codePoint <= 0xdfff)) {
      throw new TomlSyntaxError('Invalid Unicode scalar value');
    }
    return String.fromCodePoint(codePoint);
  }

  private parseBasicString(): string {
    // Caller is on `"`
    this.pos += 1;
    let out = '';
    while (this.pos < this.len) {
      const code = this.src.charCodeAt(this.pos);
      if (code === 0x22) {
        this.pos += 1;
        return out;
      }
      if (code === 0x5c) {
        out += this.parseEscape();
        continue;
      }
      if (code === 0x0a || code === 0x0d) {
        throw new TomlSyntaxError('Newline is not allowed in single-line basic string');
      }
      if ((code < 0x20 && code !== 0x09) || code === 0x7f) {
        throw new TomlSyntaxError('Control character is not allowed in basic string');
      }
      out += this.src.charAt(this.pos);
      this.pos += 1;
    }
    throw new TomlSyntaxError('Unterminated basic string');
  }

  private parseMultilineBasicString(): string {
    // Caller is on `"""`
    this.pos += 3;
    this.consumeNewlineIfPresent();
    let out = '';
    while (this.pos < this.len) {
      const code = this.src.charCodeAt(this.pos);
      if (code === 0x22) {
        let count = 0;
        while (this.pos + count < this.len && this.src.charCodeAt(this.pos + count) === 0x22) {
          count += 1;
        }
        if (count < 3) {
          out += '"'.repeat(count);
          this.pos += count;
          continue;
        }
        if (count <= 5) {
          out += '"'.repeat(count - 3);
          this.pos += count;
          return out;
        }
        throw new TomlSyntaxError('Too many consecutive quotes in multiline basic string');
      }
      if (code === 0x5c) {
        // Line-ending backslash trims trailing inline whitespace and all subsequent whitespace/newlines.
        let look = this.pos + 1;
        while (look < this.len && isInlineWs(this.src.charCodeAt(look))) look += 1;
        if (
          look < this.len &&
          (this.src.charCodeAt(look) === 0x0a ||
            (this.src.charCodeAt(look) === 0x0d && look + 1 < this.len && this.src.charCodeAt(look + 1) === 0x0a))
        ) {
          this.pos = look;
          this.consumeNewlineIfPresent();
          while (this.pos < this.len) {
            const ws = this.src.charCodeAt(this.pos);
            if (isInlineWs(ws)) {
              this.pos += 1;
            } else if (!this.consumeNewlineIfPresent()) {
              break;
            }
          }
          continue;
        }
        out += this.parseEscape();
        continue;
      }
      if (code === 0x0d) {
        if (this.pos + 1 < this.len && this.src.charCodeAt(this.pos + 1) === 0x0a) {
          out += '\n';
          this.pos += 2;
          continue;
        }
        throw new TomlSyntaxError('Bare CR in multiline basic string');
      }
      if ((code < 0x20 && code !== 0x09 && code !== 0x0a) || code === 0x7f) {
        throw new TomlSyntaxError('Control character is not allowed in multiline basic string');
      }
      out += this.src.charAt(this.pos);
      this.pos += 1;
    }
    throw new TomlSyntaxError('Unterminated multiline basic string');
  }

  private parseLiteralString(): string {
    // Caller is on `'`
    this.pos += 1;
    let out = '';
    while (this.pos < this.len) {
      const code = this.src.charCodeAt(this.pos);
      if (code === 0x27) {
        this.pos += 1;
        return out;
      }
      if (code === 0x0a || code === 0x0d) {
        throw new TomlSyntaxError('Newline is not allowed in single-line literal string');
      }
      if ((code < 0x20 && code !== 0x09) || code === 0x7f) {
        throw new TomlSyntaxError('Control character is not allowed in literal string');
      }
      out += this.src.charAt(this.pos);
      this.pos += 1;
    }
    throw new TomlSyntaxError('Unterminated literal string');
  }

  private parseMultilineLiteralString(): string {
    // Caller is on `'''`
    this.pos += 3;
    this.consumeNewlineIfPresent();
    let out = '';
    while (this.pos < this.len) {
      const code = this.src.charCodeAt(this.pos);
      if (code === 0x27) {
        let count = 0;
        while (this.pos + count < this.len && this.src.charCodeAt(this.pos + count) === 0x27) {
          count += 1;
        }
        if (count < 3) {
          out += "'".repeat(count);
          this.pos += count;
          continue;
        }
        if (count <= 5) {
          out += "'".repeat(count - 3);
          this.pos += count;
          return out;
        }
        throw new TomlSyntaxError('Too many consecutive apostrophes in multiline literal string');
      }
      if (code === 0x0d) {
        if (this.pos + 1 < this.len && this.src.charCodeAt(this.pos + 1) === 0x0a) {
          out += '\n';
          this.pos += 2;
          continue;
        }
        throw new TomlSyntaxError('Bare CR in multiline literal string');
      }
      if ((code < 0x20 && code !== 0x09 && code !== 0x0a) || code === 0x7f) {
        throw new TomlSyntaxError('Control character is not allowed in multiline literal string');
      }
      out += this.src.charAt(this.pos);
      this.pos += 1;
    }
    throw new TomlSyntaxError('Unterminated multiline literal string');
  }

  private parseKeySegment(): string {
    if (this.pos >= this.len) throw new TomlSyntaxError('Expected key');
    const code = this.src.charCodeAt(this.pos);
    if (code === 0x22) return this.parseBasicString();
    if (code === 0x27) return this.parseLiteralString();
    const start = this.pos;
    while (this.pos < this.len && isBareKeyChar(this.src.charCodeAt(this.pos))) {
      this.pos += 1;
    }
    if (this.pos === start) {
      throw new TomlSyntaxError(`Expected bare or quoted key at offset ${this.pos}`);
    }
    return this.src.slice(start, this.pos);
  }

  private parseKeyPath(): string[] {
    const path: string[] = [this.parseKeySegment()];
    while (this.pos < this.len) {
      this.skipInlineWs();
      if (this.pos < this.len && this.src.charCodeAt(this.pos) === 0x2e) {
        this.pos += 1;
        this.skipInlineWs();
        path.push(this.parseKeySegment());
      } else {
        break;
      }
    }
    return path;
  }

  private navigateHeaderParent(segments: readonly string[]): Record<string, unknown> {
    let cursor = this.root;
    for (const seg of segments) {
      if (!Object.hasOwn(cursor, seg)) {
        const created = createTable();
        defineProp(cursor, seg, created);
        cursor = created;
        continue;
      }
      const existing = cursor[seg];
      if (Array.isArray(existing)) {
        if (!this.arrayTables.has(existing) || existing.length === 0) {
          throw new TomlSyntaxError('Cannot traverse non-table array');
        }
        const last = existing[existing.length - 1];
        if (!isPlainRecord(last)) {
          throw new TomlSyntaxError('Invalid array-of-tables element');
        }
        cursor = last;
        continue;
      }
      if (!isPlainRecord(existing)) {
        throw new TomlSyntaxError('Cannot redefine scalar as a table');
      }
      if (this.inlineTables.has(existing)) {
        throw new TomlSyntaxError('Cannot extend inline table');
      }
      cursor = existing;
    }
    return cursor;
  }

  private parseTableHeader(): void {
    this.pos += 1; // `[`
    this.skipInlineWs();
    const path = this.parseKeyPath();
    this.skipInlineWs();
    if (this.pos >= this.len || this.src.charCodeAt(this.pos) !== 0x5d) {
      throw new TomlSyntaxError('Expected "]" to close table header');
    }
    this.pos += 1;
    this.expectEndOfLine();

    const parent = this.navigateHeaderParent(path.slice(0, -1));
    const leaf = path[path.length - 1]!;
    if (!Object.hasOwn(parent, leaf)) {
      const table = createTable();
      this.explicitTables.add(table);
      defineProp(parent, leaf, table);
      this.currentTable = table;
      return;
    }
    const existing = parent[leaf];
    if (
      !isPlainRecord(existing) ||
      this.explicitTables.has(existing) ||
      this.dottedDefinedTables.has(existing) ||
      this.inlineTables.has(existing)
    ) {
      throw new TomlSyntaxError('Cannot redefine table');
    }
    this.explicitTables.add(existing);
    this.currentTable = existing;
  }

  private parseArrayOfTablesHeader(): void {
    this.pos += 2; // `[[`
    this.skipInlineWs();
    const path = this.parseKeyPath();
    this.skipInlineWs();
    if (
      this.pos + 1 >= this.len ||
      this.src.charCodeAt(this.pos) !== 0x5d ||
      this.src.charCodeAt(this.pos + 1) !== 0x5d
    ) {
      throw new TomlSyntaxError('Expected "]]" to close array-of-tables header');
    }
    this.pos += 2;
    this.expectEndOfLine();

    const parent = this.navigateHeaderParent(path.slice(0, -1));
    const leaf = path[path.length - 1]!;
    let arr: unknown[];
    if (!Object.hasOwn(parent, leaf)) {
      arr = [];
      this.arrayTables.add(arr);
      defineProp(parent, leaf, arr);
    } else {
      const existing = parent[leaf];
      if (!Array.isArray(existing) || !this.arrayTables.has(existing)) {
        throw new TomlSyntaxError('Cannot append array-of-tables entry');
      }
      arr = existing;
    }
    const element = createTable();
    arr.push(element);
    this.currentTable = element;
  }

  private assignPath(target: Record<string, unknown>, path: readonly string[], value: unknown): void {
    let cursor = target;
    for (let i = 0; i < path.length - 1; i += 1) {
      const seg = path[i]!;
      if (!Object.hasOwn(cursor, seg)) {
        const next = createTable();
        this.dottedDefinedTables.add(next);
        defineProp(cursor, seg, next);
        cursor = next;
        continue;
      }
      const existing = cursor[seg];
      if (!isPlainRecord(existing) || this.explicitTables.has(existing) || this.inlineTables.has(existing)) {
        throw new TomlSyntaxError('Cannot assign dotted key through existing table');
      }
      cursor = existing;
    }
    const leaf = path[path.length - 1]!;
    if (Object.hasOwn(cursor, leaf)) {
      throw new TomlSyntaxError('Duplicate key');
    }
    defineProp(cursor, leaf, value);
  }

  private parseKeyValueStatement(): void {
    const path = this.parseKeyPath();
    this.skipInlineWs();
    if (this.pos >= this.len || this.src.charCodeAt(this.pos) !== 0x3d) {
      throw new TomlSyntaxError(`Expected "=" after key at offset ${this.pos}`);
    }
    this.pos += 1;
    this.skipInlineWs();
    const value = this.parseValue(0);
    this.expectEndOfLine();
    this.assignPath(this.currentTable, path, value);
  }

  private parseValue(depth: number): unknown {
    if (depth > MAX_NESTING_DEPTH) {
      throw new TomlSyntaxError('TOML nesting depth exceeded');
    }
    if (this.pos >= this.len) throw new TomlSyntaxError('Unexpected end of input expecting value');
    const code = this.src.charCodeAt(this.pos);
    if (code === 0x22) {
      if (this.src.startsWith('"""', this.pos)) return this.parseMultilineBasicString();
      return this.parseBasicString();
    }
    if (code === 0x27) {
      if (this.src.startsWith("'''", this.pos)) return this.parseMultilineLiteralString();
      return this.parseLiteralString();
    }
    if (code === 0x5b) return this.parseArray(depth + 1);
    if (code === 0x7b) return this.parseInlineTable(depth + 1);
    return this.parseBareValue();
  }

  private parseArray(depth: number): unknown[] {
    this.pos += 1; // `[`
    const items: unknown[] = [];
    while (true) {
      this.skipWsAndComments();
      if (this.pos >= this.len) throw new TomlSyntaxError('Unterminated array');
      if (this.src.charCodeAt(this.pos) === 0x5d) {
        this.pos += 1;
        return items;
      }
      items.push(this.parseValue(depth));
      this.skipWsAndComments();
      if (this.pos >= this.len) throw new TomlSyntaxError('Unterminated array');
      const next = this.src.charCodeAt(this.pos);
      if (next === 0x2c) {
        this.pos += 1;
        continue;
      }
      if (next === 0x5d) {
        this.pos += 1;
        return items;
      }
      throw new TomlSyntaxError('Expected "," or "]" in array');
    }
  }

  private parseInlineTable(depth: number): Record<string, unknown> {
    this.pos += 1; // `{`
    const table = createTable();
    this.inlineTables.add(table);

    this.skipWsAndComments();
    if (this.pos < this.len && this.src.charCodeAt(this.pos) === 0x7d) {
      this.pos += 1;
      return table;
    }

    while (true) {
      this.skipWsAndComments();
      if (this.pos >= this.len) throw new TomlSyntaxError('Unterminated inline table');
      if (this.src.charCodeAt(this.pos) === 0x7d) {
        this.pos += 1;
        return table;
      }
      const path = this.parseKeyPath();
      this.skipInlineWs();
      if (this.pos >= this.len || this.src.charCodeAt(this.pos) !== 0x3d) {
        throw new TomlSyntaxError('Expected "=" in inline table');
      }
      this.pos += 1;
      this.skipInlineWs();
      const val = this.parseValue(depth);
      this.assignPath(table, path, val);
      this.skipWsAndComments();
      if (this.pos >= this.len) throw new TomlSyntaxError('Unterminated inline table');
      const next = this.src.charCodeAt(this.pos);
      if (next === 0x2c) {
        this.pos += 1;
        continue;
      }
      if (next === 0x7d) {
        this.pos += 1;
        return table;
      }
      throw new TomlSyntaxError('Expected "," or "}" in inline table');
    }
  }

  private parseBareValue(): unknown {
    const start = this.pos;
    while (this.pos < this.len && !isValueDelimiter(this.src.charCodeAt(this.pos))) {
      this.pos += 1;
    }
    let token = this.src.slice(start, this.pos);

    // Handle space-separated RFC 3339 date-time (e.g. `1979-05-27 07:32:00Z`).
    if (
      isDatePart(token) &&
      this.pos + 3 < this.len &&
      this.src.charCodeAt(this.pos) === 0x20 &&
      isDigit(this.src.charCodeAt(this.pos + 1)) &&
      isDigit(this.src.charCodeAt(this.pos + 2)) &&
      this.src.charCodeAt(this.pos + 3) === 0x3a
    ) {
      const timeStart = this.pos + 1;
      this.pos = timeStart;
      while (this.pos < this.len && !isValueDelimiter(this.src.charCodeAt(this.pos))) {
        this.pos += 1;
      }
      token = `${token} ${this.src.slice(timeStart, this.pos)}`;
    }

    if (token === '') {
      throw new TomlSyntaxError(`Expected value at offset ${start}`);
    }
    if (token === 'true') return true;
    if (token === 'false') return false;

    const intVal = parseTomlInteger(token);
    if (intVal !== null) return intVal;

    const floatVal = parseTomlFloat(token);
    if (floatVal !== null) return floatVal;

    if (isTomlDateOrTime(token)) return token;

    throw new TomlSyntaxError(`Invalid TOML value token at offset ${start}`);
  }
}

/**
 * Parses standard TOML into a plain null-prototype object tree.
 * Returns `{ ok: false, error }` on syntax errors without leaking file contents or secrets.
 */
export function parseToml(text: string): TomlParseResult {
  try {
    const parser = new TomlParser(text);
    return { ok: true, data: parser.parse() };
  } catch (error) {
    return {
      ok: false,
      error: error instanceof Error ? error.message : 'Invalid TOML syntax',
    };
  }
}
