// Adapted from Voxt internal/session (Apache-2.0, see ../../NOTICE).
import { byteLength, onlyFillers } from './characters.js';
import { composeDictation, type DictationInput, type DictationMessage } from './compose.js';
import { joinDictation, splitDictation, type Piece } from './pieces.js';
import { cleanReply, readAnswer } from './reply.js';
import { judgeUntranslated, untranslated } from './translation.js';

export * from './compose.js';
export { splitDictation } from './pieces.js';
export { recognizerLanguage, transcriptionForm, writeHeard, type SpeechModel } from './recognize.js';
export { hasSpeech } from './speech.js';
export { recognizerPrompt, replaceAliases } from './terms.js';

/**
 * Asks the text model for its final answer. `maxTokens` is far above a healthy answer and only ends a model
 * that repeats itself. Reject when the answer was cut short.
 */
export type DictationCompletion = (messages: DictationMessage[], options: { maxTokens: number }) => Promise<string>;

export interface DictationWarning {
  /** 'kept-original': words stayed as heard. 'maybe-not-translated': the answer repeats the source. */
  code: 'kept-original' | 'maybe-not-translated';
  message: string;
}

export interface DictationResult {
  text: string;
  title?: string;
  warnings: DictationWarning[];
}

type InputOf<Task> = Extract<DictationInput, { task: Task }>;

const MIN_ANSWER_TOKENS = 4096;
/** A new text is as long as the user asks for. */
const MIN_REWRITE_TOKENS = 32_768;
/** A text in a script of three bytes a letter can take as many tokens as its English source has bytes. */
const ANSWER_GROWTH = 3;

function answerLimit(least: number, ...texts: string[]) {
  return { maxTokens: Math.max(least, ANSWER_GROWTH * byteLength(texts.join(''))) };
}

const isAbort = (error: unknown) => error instanceof Error && error.name === 'AbortError';

function keptOriginal(what: string, error: unknown): DictationWarning {
  const reason = error instanceof Error ? error.message : String(error);
  return { code: 'kept-original', message: what + ' was not cleaned up and keeps your original words: ' + reason };
}

async function cleanUp(input: InputOf<'transcribe'>, complete: DictationCompletion): Promise<DictationResult> {
  const warnings: DictationWarning[] = [];
  const parts = splitDictation(input.text, input.pieceWords);
  const cleaned: (Piece & { newLines?: boolean })[] = [];
  const dictation = input.taskPrompt?.trim() ? 'custom' : 'built-in';
  let answered = false;
  let failure: { error: unknown } | undefined;
  for (const [i, { text, after }] of parts.entries()) {
    const part = parts.length > 1 ? 'Part ' + (i + 1) + ' of ' + parts.length : 'The text';
    const messages = composeDictation(input, { piece: text });
    try {
      const reply = await complete(messages, answerLimit(MIN_ANSWER_TOKENS, text));
      const answer = cleanReply(reply, { source: text, dictation });
      // Empty tags say that nothing is left; an empty reply is a model that failed.
      if (answer || (reply.includes('<output>') && onlyFillers(text))) {
        cleaned.push({ text: answer, after, newLines: answer.split('\n').length > text.split('\n').length });
        answered = true;
        continue;
      }
      warnings.push(keptOriginal(part, 'the model returned no words'));
    } catch (error) {
      if (isAbort(error)) throw error;
      failure = { error };
      warnings.push(keptOriginal(part, error));
    }
    cleaned.push({ text, after });
  }
  if (failure && !answered) throw failure.error;
  return { text: joinDictation(cleaned), warnings };
}

async function translate(input: InputOf<'translate'>, complete: DictationCompletion): Promise<DictationResult> {
  const { text: source, targetLanguage: target } = input;
  const ask = async (strict: boolean) =>
    cleanReply(await complete(composeDictation(input, { strict }), answerLimit(MIN_ANSWER_TOKENS, source)), { source });
  if (!source.trim()) return { text: '', warnings: [] };
  let text = await ask(false);
  if (!text) throw new Error('Empty translation');
  if (input.taskPrompt?.trim() || !untranslated(source, text, target)) return { text, warnings: [] };
  try {
    text = (await ask(true)) || text;
  } catch (error) {
    // The first answer may still be usable, for example a text of names.
    if (isAbort(error)) throw error;
  }
  const verdict = untranslated(source, text, target) ? judgeUntranslated(source, text, target) : 'fine';
  if (verdict === 'failed') throw new Error('Model did not translate the text');
  if (verdict === 'fine') return { text, warnings: [] };
  return { text, warnings: [{ code: 'maybe-not-translated', message: 'The model may not have translated the text.' }] };
}

async function rewrite(input: InputOf<'rewrite'>, complete: DictationCompletion): Promise<DictationResult> {
  const warnings: DictationWarning[] = [];
  const { selection = '', typed = '', previous = [] } = input;
  let { instruction } = input;
  if (input.polishInstruction && instruction.trim()) {
    const { mainLanguage, otherLanguages, dictionary, glossary } = input;
    try {
      const polished = await cleanUp(
        { task: 'transcribe', text: instruction, mainLanguage, otherLanguages, dictionary, glossary },
        complete,
      );
      warnings.push(...polished.warnings);
      instruction = polished.text || instruction;
    } catch (error) {
      if (isAbort(error)) throw error;
      warnings.push(keptOriginal('The instruction', error));
    }
  }
  // A follow-up works on the earlier texts and answers too.
  const earlier = previous.flatMap((turn) => [turn.instruction, turn.selection ?? '', turn.typed ?? '', turn.answer]);
  const sent = [selection, typed, instruction, ...earlier];
  const reply = await complete(composeDictation({ ...input, instruction }), answerLimit(MIN_REWRITE_TOKENS, ...sent));
  const fromScratch = !input.taskPrompt?.trim() && !selection.trim() && !typed.trim() && !previous.length;
  const answer = (fromScratch && readAnswer(reply, sent)) || {
    text: cleanReply(reply, { source: selection.trim() || typed.trim() || instruction, sent, rewrite: true }),
  };
  if (!answer.text) throw new Error('Empty rewrite');
  return { ...answer, warnings };
}

/** Run after ASR has finalized the transcript, or pass selected or typed text directly. */
export async function runDictation(input: DictationInput, complete: DictationCompletion): Promise<DictationResult> {
  if (input.task === 'transcribe') return cleanUp(input, complete);
  if (input.task === 'translate') return translate(input, complete);
  return rewrite(input, complete);
}
