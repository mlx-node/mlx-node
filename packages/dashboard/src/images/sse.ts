/**
 * Reads the `data` of server-sent events from the pieces a socket gives. A finished picture is one line of many
 * megabytes, so a line is joined only once its end is here.
 */

const NEWLINE = 0x0a;

export class SseReader {
  private pieces: Buffer[] = [];
  private pieceBytes = 0;
  private data: string[] = [];

  constructor(private readonly maxLineBytes: number) {}

  /** The data of every event that ends in `chunk`. Throws when a line is longer than the limit. */
  push(chunk: Buffer): string[] {
    const events: string[] = [];
    let from = 0;
    for (;;) {
      const end = chunk.indexOf(NEWLINE, from);
      const piece = end === -1 ? chunk.subarray(from) : chunk.subarray(from, end);
      this.pieceBytes += piece.length;
      if (this.pieceBytes > this.maxLineBytes) throw new Error('An event of the engine is too long.');
      if (piece.length > 0) this.pieces.push(piece);
      if (end === -1) return events;
      const event = this.endLine();
      if (event !== null) events.push(event);
      from = end + 1;
    }
  }

  private endLine(): string | null {
    let line = Buffer.concat(this.pieces, this.pieceBytes).toString('utf8');
    this.pieces = [];
    this.pieceBytes = 0;
    if (line.endsWith('\r')) line = line.slice(0, -1);
    if (line === '') {
      const event = this.data.length === 0 ? null : this.data.join('\n');
      this.data = [];
      return event;
    }
    if (line.startsWith('data:')) this.data.push(line.slice(line[5] === ' ' ? 6 : 5));
    return null;
  }
}
