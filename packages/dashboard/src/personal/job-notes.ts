/**
 * Whether a note only says what a job does. A request to remind, to watch or to do something at a time is kept as a job
 * already, and as a note it would come back into each talk and each run.
 */

import { sharesWord } from './evidence.js';
import { isTimeWord } from './said-time.js';
import type { NoteKind } from './types.js';
import { EMPTY_WORDS, plain, realWords, sharedWords, tellingWords, type Word, wordsOf } from './words.js';

function split(words: string): Set<string> {
  return new Set(words.split(' '));
}

/** Without accents, as all words here. */
const REMIND = split(
  'remind reminder reminding wake alarm erinnere erinner erinnern erinnerst erinnerung weck wecke rappelle rappelez rappeler ' +
    'rappel recuerda recuerdame recuerdeme recordar recordarme recordatorio ricorda ricordami ricordare ricordarmi ' +
    'promemoria lembra lembre lembrar lembrete herinner herinneren herinnering',
);
/** Other words that ask for a job, before what it is about. */
const ASKING = split(
  'set create make add put give tell show send let know notify alert ping timer watch monitor check every each daily weekly ' +
    'monthly hourly background task start can could would ' +
    'stell stelle setz setze erstell erstelle schick schicke sag sage gib zeig zeige bescheid jeden jede jedes kannst konntest ' +
    'mets mettez envoie envoyez dis dites donne montre chaque tous toutes peux pourrais ' +
    'ponme enviame mandame dime dame avisame cada puedes podrias metti inviami mandami dimmi dammi avvisami ogni puoi potresti ' +
    'cria envia envie manda mande avisa avise zet stuur geef vertel elke iedere',
);
const LITTLE = split('daran eraan');

/** What the job is to do: the user's sentence without the words that ask for it and the words of time. */
export function wishIn(sentence: string): string {
  const words = wordsOf(sentence);
  const isTime = ({ text }: Word): boolean => isTimeWord(text) || LITTLE.has(plain(text));
  const asked = words.find(({ text }) => REMIND.has(plain(text)));
  const after = sentence.slice(asked?.end ?? sentence.length);
  // "I play tennis on Monday, remind me to pack": only packing is asked for. The German verb can stand last.
  if (tellingWords(after).some((word) => !isTime(word))) return without(after, isTime);
  const first = words.findIndex(
    (word) => word.cjk || !(isTime(word) || ASKING.has(plain(word.text)) || EMPTY_WORDS.has(word.text)),
  );
  const start = words[first]?.start ?? sentence.length;
  return without(sentence, (word) => word.start < start || isTime(word) || word.start === asked?.start);
}

/** The text without some of its words, which are never Chinese, Japanese or Korean. */
function without(text: string, isGone: (word: Word) => boolean): string {
  let out = text;
  for (const word of wordsOf(text)) {
    if (!word.cjk && isGone(word))
      out = out.slice(0, word.start) + ' '.repeat(word.end - word.start) + out.slice(word.end);
  }
  return out;
}

/**
 * The note has the first word of the wish, which is what is to be done, and at least half of the others. "Lena is the
 * sister of the user" has no word of calling her.
 */
export function saysWish(note: { kind: NoteKind; text: string }, wish: string): boolean {
  const { size } = realWords(wish);
  if (size === 0) return false;
  const [first] = tellingWords(wish);
  if (first !== undefined && !sharesWord(first.text, note.text)) return false;
  const shared = sharedWords(wish, note.text);
  // "Remind me of my sister Lena's birthday": who she is stays worth a note.
  return note.kind === 'person' && first !== undefined ? shared === size : shared * 2 >= size;
}

const ORDERS_CJK = ['提醒', '叫醒', 'リマインド'];

/** The note itself is an order to remind somebody, whatever the user said. */
export function isOrder(note: string): boolean {
  const [first] = wordsOf(note);
  return REMIND.has(plain(first?.text ?? '')) || ORDERS_CJK.some((order) => note.trimStart().startsWith(order));
}
