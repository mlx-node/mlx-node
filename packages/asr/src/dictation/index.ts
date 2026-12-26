// Adapted from Voxt internal/compose and internal/session (Apache-2.0, see ../../NOTICE).
import { composeDictation, type DictationInput, type DictationMessage } from './compose.js';
import { joinDictation, splitDictation } from './pieces.js';

export * from './compose.js';
export { splitDictation } from './pieces.js';

export type DictationCompletion = (messages: DictationMessage[]) => Promise<string>;

export interface DictationResult {
  text: string;
  title?: string;
  /** A failed cleanup keeps the original speech. Surface these failures to the caller. */
  warnings: string[];
}

function cleanOutput(reply: string, source: string): string {
  const text = reply.trim();
  if (source.includes('<output>')) {
    return text.replace(/^<output>([\s\S]*)<\/output>$/, '$1').trim();
  }
  const tagged = text.match(/<output>([\s\S]*?)(?:<\/output>|$)/);
  if (tagged) return tagged[1].trim();
  return source.includes('<input>') ? text : text.replace(/^<input>([\s\S]*)<\/input>$/, '$1').trim();
}

// The source can already be in the target language. Retry echoes once, but
// fail only on clear script mismatch. Names and numbers alone are ambiguous.
function translationCheck(source: string, result: string, target: string) {
  const fold = (s: string) => s.toLowerCase().replace(/[\s\p{P}\p{S}]/gu, '');
  const echo = !!fold(source) && fold(source) === fold(result);
  let script: string | undefined;
  try {
    script = new Intl.Locale(target).maximize().script;
  } catch {
    // The prompt may name a language in free text.
  }
  if (!script) return { retry: echo, failed: false };
  const matcher =
    script === 'Jpan'
      ? /[\p{sc=Han}\p{sc=Hiragana}\p{sc=Katakana}]/u
      : script === 'Kore'
        ? /[\p{sc=Han}\p{sc=Hangul}]/u
        : ['Hans', 'Hant'].includes(script)
          ? /\p{sc=Han}/u
          : regexForScript(script);
  if (!matcher) return { retry: echo, failed: false };
  function share(text: string) {
    const letters = text.match(/\p{L}/gu) ?? [];
    return letters.length ? letters.filter((c) => matcher?.test(c)).length / letters.length : 1;
  }
  const from = share(source);
  const failed = from < 0.5 && share(result) < 0.25;
  return { retry: failed || (echo && (script === 'Latn' || from < 0.5)), failed };
}

function regexForScript(script: string) {
  try {
    return new RegExp('\\p{sc=' + script + '}', 'u');
  } catch {
    return undefined;
  }
}

function readAnswer(text: string): { title?: string; text: string } {
  const start = text.indexOf('{'),
    end = text.lastIndexOf('}');
  if (start >= 0 && end > start) {
    try {
      const answer = JSON.parse(text.slice(start, end + 1));
      if (typeof answer.content === 'string') {
        return {
          text: answer.content.trim(),
          title: typeof answer.title === 'string' ? answer.title.trim() : undefined,
        };
      }
    } catch {
      // Models without structured output may answer in plain text or Markdown.
    }
  }
  return { text };
}

/** Run after ASR has finalized the transcript, or pass selected/typed text directly. */
export async function runDictation(input: DictationInput, complete: DictationCompletion): Promise<DictationResult> {
  const warnings: string[] = [];
  if (input.task === 'transcribe') {
    const pieces = splitDictation(input.text, input.pieceWords);
    for (const [index, part] of pieces.entries()) {
      const messages = composeDictation(input, { piece: part.text });
      try {
        const reply = await complete(messages);
        if (!reply.trim()) throw new Error('Empty model reply');
        part.text = cleanOutput(reply, part.text);
      } catch (error) {
        if (error instanceof Error && error.name === 'AbortError') throw error;
        warnings.push(
          'Kept original speech for part ' +
            (index + 1) +
            ': ' +
            (error instanceof Error ? error.message : String(error)),
        );
      }
    }
    return { text: joinDictation(pieces), warnings };
  }
  if (input.task === 'translate') {
    const messages = composeDictation(input);
    if (!input.text.trim()) return { text: '', warnings };
    let text = (await complete(messages)).trim();
    if (!input.taskPrompt?.trim() && translationCheck(input.text, text, input.targetLanguage).retry) {
      text = (await complete(composeDictation(input, { strict: true }))).trim();
      if (translationCheck(input.text, text, input.targetLanguage).failed)
        throw new Error('Model did not translate the text');
    }
    if (!text) throw new Error('Empty translation');
    return { text, warnings };
  }

  let instruction = input.instruction;
  if (input.polishInstruction && instruction.trim()) {
    const polished = await runDictation(
      {
        task: 'transcribe',
        text: instruction,
        mainLanguage: input.mainLanguage,
        otherLanguages: input.otherLanguages,
        dictionary: input.dictionary,
        glossary: input.glossary,
      },
      complete,
    );
    warnings.push(...polished.warnings);
    instruction = polished.text || instruction;
  }
  const text = (await complete(composeDictation({ ...input, instruction }))).trim();
  const card = !input.taskPrompt?.trim() && !input.selection?.trim() && !input.typed?.trim() && !input.previous?.length;
  const answer = card ? readAnswer(text) : { text };
  if (!answer.text) throw new Error('Empty rewrite');
  return { ...answer, warnings };
}
