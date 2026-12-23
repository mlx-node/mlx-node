/**
 * The agent takes `@` and the word after it as a path and puts the text of that file into the message, without a card.
 * Personal reads no file of the computer, and a pasted mail can hold such a path, so its messages go out with another
 * sign that looks the same. Its working folder is empty, so a path inside of it names nothing: the `@` of
 * `https://www.youtube.com/@name` stays, and the agent can open that address.
 */

/** As the agent finds one: an `@` that is not the middle of an email address. */
const FILE_MARK = /(?<![\p{L}\p{N}_])@/gu;
/** One with a path from the root or from a drive, or with its path in the next word. */
const MARK_OUT = /(?<![\p{L}\p{N}_])@(?=@?(?:$|[\\/]|[a-z]:))/giu;
const WORD = /[^\p{White_Space}]+/gu;
const WAY_UP = /\.\.[\\/]/;

export function withoutFileMarks(text: string): string {
  return text.replace(WORD, (word) => word.replace(WAY_UP.test(word) ? FILE_MARK : MARK_OUT, '＠'));
}

/** The message as the user wrote it. */
export function withFileMarks(text: string): string {
  return text.replaceAll('＠', '@');
}
