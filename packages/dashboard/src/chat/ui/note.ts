/**
 * The hidden note of a view event: the engine writes it (`UiDocs.sent`), the agent host sends it as one `resource`
 * block after the files and before a model note. An agent that takes no embedded resources gets its fallback lines
 * at the end of the visible text instead.
 */

/** The label of the ui note's resource uri. */
export const UI_NOTE_NAME = 'ui-event';

function noteLines(note: string): string[] {
  const lines: string[] = [];
  let start = 0;
  for (let i = 0; i <= note.length; i++) {
    if (i < note.length && note.charCodeAt(i) !== 0x0a) continue;
    let line = note.slice(start, i);
    if (line.endsWith('\r')) line = line.slice(0, -1);
    lines.push(line);
    start = i + 1;
  }
  while (lines.length > 0 && lines[lines.length - 1]!.trim() === '') lines.pop();
  return lines;
}

/** The note's lines for the visible text: a Fix note's error lines, else its last two lines. */
export function uiNoteFallback(note: string): string {
  const lines = noteLines(note).slice(1);
  const errors = lines.filter((line) => line.startsWith('- '));
  return (errors.length > 0 ? errors : lines.slice(-2)).join('\n');
}

/** The prompt text an agent with no embedded resources gets: the visible text, then the note's fallback lines. */
export function withUiFallback(text: string, note: string): string {
  const fallback = uiNoteFallback(note);
  return fallback === '' ? text : `${text}\n\n${fallback}`;
}
