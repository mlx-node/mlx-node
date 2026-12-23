/** Which words of a message of the thread its user typed: a pasted part is somebody else's text. */

/** The letters an address is made of. Not white space, quotes or the punctuation that ends one in Chinese text. */
const ONE_ADDRESS = /^https?:\/\/[\p{L}\p{N}\p{M}!#$%&'()*+,\-./:;=?@[\]_~]+$/u;

/** A long link is pasted, not typed: a part that is one address and nothing else is the user's own. */
function isAddress(part: string): boolean {
  return ONE_ADDRESS.test(part.trim());
}

/** The pasted parts with text of somebody else. */
export function pastedTexts(pasted: readonly string[]): string[] {
  return pasted.filter((part) => part.trim() !== '' && !isAddress(part));
}

/** The message without its pasted texts. Only typed words can allow something, so every copy of a part goes. */
export function typedWords({ text, pasted }: { text: string; pasted: readonly string[] }): string {
  let typed = text;
  for (const part of pastedTexts(pasted).sort((a, b) => b.length - a.length)) typed = typed.split(part).join('\n');
  return typed.trim();
}

/** What the agent host asks of a message of the thread. */
export function typedOf(prompt: { text: string; pasted: readonly string[] }): { words: string; hasPasted: boolean } {
  return { words: typedWords(prompt), hasPasted: pastedTexts(prompt.pasted).length > 0 };
}
