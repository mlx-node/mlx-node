/**
 * Whether a sentence of the user says what a note says. "Am I allergic to nuts?" only asks, and "I am not vegetarian
 * any more" says the opposite. A doubtful sentence counts as said, so that nothing the user told gets lost: "What can I
 * cook for Lena, who is allergic to nuts?" asks something else and tells it.
 */

import { asksToRemember, QUESTION_WORDS } from './intent-words.js';
import {
  bareWords,
  cutWord,
  hasCapital,
  NEGATIONS,
  realWords,
  sameStart,
  tellingWords,
  type Word,
  wordsOf,
} from './words.js';

function split(words: string): Set<string> {
  return new Set(words.split(' '));
}

// ---- The words of a note in a sentence ---------------------------------------------------------------------------

/** What a note calls the user, and what the user calls themselves. */
const USER_CJK =
  /^(?:(?:用户|用戶|使用者|ユーザー|利用者|私|僕|俺|我[们們]?|사용자)[的はがのも는은이가의]?|[저나][는도의]|[제내]가?(?=\s))\s*/u;

/** A Chinese, Japanese or Korean text without its marks and without the user at its start. */
export function aboutUserCjk(text: string): string {
  return text.normalize('NFKC').trim().replace(USER_CJK, '');
}

/** The text is about the user, by its first word. */
export function isUserCjk(text: string): boolean {
  return USER_CJK.test(text.normalize('NFKC').trim());
}

const PAIR = /^[^\p{Script=Latin}\p{N}]{2}$/u;
/** Endings differ in Chinese, Japanese and Korean, so most of the pairs are enough. */
const MOST_PAIRS = 0.6;

/** The part of `words` that is in `text`, from 0 to 1. */
function shareIn(words: ReadonlySet<string>, text: ReadonlySet<string>): number {
  const all = [...words];
  const found = all.filter((word) => text.has(word) || [...text].some((other) => sameStart(word, other)));
  return all.length === 0 ? 0 : found.length / all.length;
}

function isInside(words: ReadonlySet<string>, text: ReadonlySet<string>): boolean {
  const pairs = new Set([...words].filter((word) => PAIR.test(word)));
  const others = new Set([...words].filter((word) => !pairs.has(word)));
  if (words.size === 0) return false;
  return (others.size === 0 || shareIn(others, text) === 1) && (pairs.size === 0 || shareIn(pairs, text) >= MOST_PAIRS);
}

/** Polite and plain ends of a Japanese or Korean sentence. */
const ENDINGS_CJK = /(?:입니다|이에요|예요|에요|이다|합니다|다|요|です|でした|である)(?=[\s。.!?！？]|$)/gu;
const PARTICLES_CJK =
  /(?<=[\p{Script=Han}\p{Script=Katakana}ー])[はがをもにで](?=[\p{Script=Han}\p{Script=Katakana}])/gu;
const USERS_CJK = /(?:用户|用戶|使用者|ユーザー|利用者|사용자|我[们們]?|私|僕|俺)[的の의]?/gu;

/** Korean marks one thing in many ways: "재즈는", "재즈를". */
const PARTICLES_KO = /(?<=[가-힣]{2})[은는이가을를](?=\s|$)/gu;

/** What a note says without its "not", so that it can be compared with a sentence that turns it around. */
function wordsWithoutNo(text: string): Set<string> {
  const words = realWords(
    aboutUserCjk(withoutNoCjk(text))
      .replace(USERS_CJK, '')
      .replace(PARTICLES_CJK, '')
      .replace(ENDINGS_CJK, '')
      .replace(PARTICLES_KO, '는'),
  );
  return new Set([...words].filter((word) => !NEGATIONS.has(word) && !AUXILIARY.has(word)));
}

// ---- Only asked --------------------------------------------------------------------------------------------------

/** "To be", "to have" and their like: they say nothing about what is asked. At the start of a clause they ask. */
const AUXILIARY = split(
  'am is are was were do does did has have had can could will would should may must isnt arent wasnt dont doesnt didnt ' +
    'hasnt havent cant couldnt shouldnt bin bist ist sind war waren habe hast hat haben hatte kann können darf muss soll ' +
    'sollte suis es est sommes êtes sont ai as avons avez ont soy eres somos estoy está están tengo tienes tiene sono sei ' +
    'siamo ho hai ha abbiamo sou és somos tenho tens tem temos ben bent heb hebt heeft hebben können könnte peut puis puedo ' +
    'podemos posso possiamo kan kunnen être essere ser estar',
);
/** Words of asking: "do you know if", "tell me". In front of "that" they tell: "did you know that". */
const ASKING = split(
  'know tell remember think say sure check wonder guess weißt weisst wissen sag sagen denkst glaubst sicher sais savez dis ' +
    'dites crois penses sabes sabe dime crees recuerdas sai dimmi credi ricordi sabe diz acha lembra weet zeg denk ' +
    'ever still really actually jemals wirklich eigentlich vraiment déjà realmente davvero ooit eigenlijk nog toujours encore todavía ancora ainda anything something anyone somebody etwas jemand irgendwas irgendetwas quelque chose algo qualcosa iets iemand',
);
const THAT = split('that dass daß que che dat');
/** "Est-ce que" asks. */
const IS_THAT = split('ce es');
const WHETHER = split('if whether ob si se of');
/** Before "that" they ask whether it is so: "is it true that Lena is allergic?" Else it is so: "why is it that …". */
const TRUTH = split(
  'true right correct possible sure think believe say says mean means wahr richtig stimmt möglich sicher denkst glaubst ' +
    'meinst heißt vrai possible sûr crois penses pense dis dit cierto verdad posible seguro crees piensas dices vero ' +
    'possibile sicuro credi pensi dici verdade possível certeza achas acha waar klopt juist mogelijk zeker denk denkt',
);
/** A clause that gives a reason or goes on about something: "as I never drink wine", "where my sister lives". */
const TELLING_STARTS = split(
  'as since because given i he she we they who whose weil da denn ich er wir der dessen deren car puisque parce comme je il ' +
    'elle nous ils qui porque ya pues yo ella él nosotros perché siccome io lui lei noi pois eu ele ela want omdat ik hij ' +
    'zij wij die where wo où donde dove onde waar',
);
const OWN = split(
  'my our mein meine meinen meinem meiner unser unsere unseren unserem unserer mon ma mes notre nos mi mis nuestro nuestra ' +
    'mio mia miei mie nostro nostra meu minha meus minhas nosso nossa mijn onze',
);
const OR = split('or oder ou o of');
/** Before "I" or "we" it begins a part that is so. "If" does not. */
const WHEN = split(
  'when while since because before after weil während bevor nachdem quand parce omdat terwijl voordat nadat',
);
const WE = split('i im we my our ich wir mein meine que je nous mon ma ik mijn onze');
/** The noun after it belongs to the question: "which foods". */
const WHICH = split(
  'which what welche welcher welches welchen quel quelle quels quelles qué cuál quale quali qual quais welke',
);
/** The user asks for something to be done, or tells it as a question. */
const REQUESTS = [
  'can you|could you|will you|would you|please|did you know|kannst du|könntest du|würdest du|können sie|könnten sie',
  'würden sie|bitte|wusstest du|peux tu|pourrais tu|tu peux|tu pourrais|pouvez vous|pourriez vous|vous pouvez|savais tu',
  'tu savais que|puedes|podrías|podrias|puede|podría|sabías que|sabias que|puoi|potresti|sapevi che|lo sapevi|pode|podes',
  'poderia|podia|kun je|kunt u|kan je|wil je|zou je|wist je|why not|why dont you|why do you not|warum nicht',
  'pourquoi pas|pourquoi ne pas|por qué no|perché non|waarom niet|may i ask you|can i ask you|could i ask you',
  'do you think you could|darf ich dich bitten|darf ich sie bitten|te importa|le importa',
].flatMap((line) => line.split('|'));
/** So the user asks for the way they want things: "can we speak German?" Of a fact it is a question: "can we afford it?" */
const WISHES = [
  'can we|could we|shall we|do you think we could|would it be possible to|is it possible to|können wir|könnten wir',
  'wollen wir|sollen wir|geht das|on peut|peut on|on pourrait|pourrait on|est ce possible de|est il possible de',
  'serait il possible de|podemos|podríamos|podriamos|possiamo|potremmo|si può|poderíamos|podíamos|kunnen we|zullen we',
  'zouden we|mogen we|kan het',
].flatMap((line) => line.split('|'));
/** The user looks for a thing, and what is said beside it can be a fact: "is there a cake for my daughter Mia". */
const LOOKING = [
  'is there|are there|do you have|have you got|gibt es|hast du|haben sie|kennst du|y a t il|il y a|as tu|avez vous|connais tu',
  'hay|tienes|conoces|hai|conosci|tem|tens|há|is er|zijn er|heb je|ken je',
].flatMap((line) => line.split('|'));
/** Questions that people write without a question mark. */
const CLEAR_STARTS = [
  'am i|do i|did i|was i|have i|is my|are my|does my|has my|bin ich|habe ich|mag ich|ist mein|ist meine|suis je|ai je',
  'est ce que|soy yo|ben ik|heb ik|is mijn|i wonder if|i wonder whether|im not sure if|im not sure whether|i dont know if',
  'i dont know whether|check if|check whether|tell me if|tell me whether|ich weiß nicht ob|ich frage mich ob|schau nach ob',
  'je me demande si|je ne sais pas si|no sé si|me pregunto si|non so se|mi chiedo se|não sei se|ik weet niet of',
].flatMap((line) => line.split('|'));
/** After a statement it asks only for a nod: "Lena is allergic to nuts, right?" */
const TAGS = split(
  'right ok okay correct yes oder gell stimmts richtig ne nicht_wahr non hein n_est_ce_pas daccord verdad no vale vero ' +
    'giusto né certo toch isnt_she isnt_he isnt_it doesnt_she doesnt_he dont_i arent_i',
);

const PLEASE = /^(?:please|bitte) /;
const ENDS_ASKING = /[?？][^\p{L}\p{N}]*$/u;
const ENDS_ASKING_CJK = /(?:吗|嗎|ですか|ますか|でしょうか|까|나요|가요)[^\p{L}\p{N}]*$/u;
/** "是不是": the verb twice, with a "not" between them. */
const TWICE_CJK = /(\p{Script=Han})[不没沒]\1/u;
const HAS_CJK = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/u;

function clausesOf(sentence: string): string[] {
  return sentence.split(/[,;:()–—，、；：。]+/u).filter((part) => wordsOf(part).length > 0);
}

function flat(text: string): string {
  return wordsOf(text)
    .map((word) => word.text)
    .join(' ');
}

function startsWith(text: string, starts: readonly string[]): boolean {
  const words = `${text} `;
  return starts.some((start) => words.startsWith(`${start} `));
}

/** The user only asks about it. `isWish`: the note is about how the user wants things. */
export function onlyAsks(sentence: string, note: string, isWish = false): boolean {
  if (asksToRemember(sentence)) return false;
  if (HAS_CJK.test(sentence)) return !(isWish && WISHES_CJK.test(sentence)) && onlyAsksCjk(sentence, note);
  const clauses = clausesOf(sentence);
  // "Ada, am I allergic to nuts?"
  const wanted = wordsWithoutNo(note);
  if (clauses.length > 1 && isCall(clauses[0]) && shareIn(realWords(clauses[0]), wanted) === 0) clauses.shift();
  const first = flat(clauses[0] ?? '').replace(PLEASE, '');
  if (!ENDS_ASKING.test(sentence) && !startsWith(flat(clauses.join(' ')).replace(PLEASE, ''), CLEAR_STARTS))
    return false;
  const words = first.split(' ');
  const isYesNo = AUXILIARY.has(words[0]) && !startsWith(first, LOOKING);
  const hasWhether = clauses.some((clause) => wordsOf(clause).some((word) => WHETHER.has(word.text)));
  if (isWish && startsWith(first, WISHES)) return false;
  if (startsWith(first, REQUESTS) && !hasWhether) return false;
  if (
    !isYesNo &&
    clauses.length > 1 &&
    TAGS.has(
      flat(clauses[clauses.length - 1])
        .split(' ')
        .join('_'),
    )
  )
    return false;
  if (tellsInside(sentence, wanted) || tellsBeside(clauses, wanted, realWords(sentence))) return false;
  if (tellsOfOwn(sentence, wanted) || tellsWhen(sentence, wanted)) return false;
  // The whole question is about what the note says.
  const asked = clauses.filter((clause, i) => i === 0 || asksAlone(clause)).map(contentOf);
  if (asked.some((content) => content.size > 0 && shareIn(content, wanted) === 1)) return true;
  const share = shareIn(wanted, realWords(sentence));
  return isYesNo || hasWhether ? share < 1 : share < 0.5;
}

function isCall(clause: string): boolean {
  return wordsOf(clause).length <= 2 && !startsWith(flat(clause), REQUESTS);
}

function asksAlone(clause: string): boolean {
  const [first] = wordsOf(clause);
  return AUXILIARY.has(first.text) || WHETHER.has(first.text);
}

/** "Why is it that I never sleep well?" What stands after "that" is so. */
function tellsInside(sentence: string, wanted: ReadonlySet<string>): boolean {
  const words = wordsOf(sentence);
  const that = words.findIndex((word, at) => at > 1 && THAT.has(word.text) && !IS_THAT.has(words[at - 1].text));
  if (that === -1 || words.slice(0, that).some((word) => TRUTH.has(word.text) || WHETHER.has(word.text))) return false;
  return shareIn(wanted, realWords(sentence.slice(words[that].end))) >= 0.5;
}

/** "Lena is allergic to nuts, what can I cook?" One clause beside the question says at least half of it. */
function tellsBeside(clauses: readonly string[], wanted: ReadonlySet<string>, all: ReadonlySet<string>): boolean {
  const taken = new Set([...wanted].filter((word) => shareIn(new Set([word]), all) === 1));
  return clauses.some((clause, i) => {
    const [first, second] = wordsOf(clause);
    const isTelling = i > 0 && TELLING_STARTS.has(first.text) && !AUXILIARY.has(second?.text);
    if (!isTelling && (i === clauses.length - 1 || asksAlone(clause) || QUESTION_WORDS.has(first.text))) return false;
    return taken.size > 0 && shareIn(taken, realWords(clause)) >= 0.5;
  });
}

/** "Can my dog Bo eat grapes?" asks about grapes, and that the user has a dog called Bo is told on the way. */
function tellsOfOwn(sentence: string, wanted: ReadonlySet<string>): boolean {
  const words = bareWords(sentence);
  return words.some((word, at) => {
    if (!OWN.has(word.text)) return false;
    // "My dog" or "my dog Bo".
    return [words[at + 1], words[at + 2]].some((last, more) => {
      if (last === undefined || (more === 1 && !hasCapital(last, sentence))) return false;
      const own = realWords(sentence.slice(word.end, last.end));
      const next = words[at + 2 + more];
      const asked = contentOf(`${sentence.slice(0, word.start)} ${sentence.slice(last.end)}`);
      // The note says that and at most one word more, such as "called".
      const isAll = shareIn(own, wanted) === 1 && wanted.size <= own.size + 1;
      return isAll && !OR.has(next?.text) && asked.size > 0 && shareIn(asked, wanted) === 0;
    });
  });
}

/** "Do I need a jacket when I go to Oslo?" All that the note says stands behind the "when I". */
function tellsWhen(sentence: string, wanted: ReadonlySet<string>): boolean {
  const words = wordsOf(sentence);
  const when = words.findIndex((word, at) => at > 0 && WHEN.has(word.text) && WE.has(words[at + 1]?.text));
  if (when === -1) return false;
  const [before, after] = [sentence.slice(0, words[when].start), sentence.slice(words[when].end)];
  return shareIn(wanted, realWords(before)) === 0 && shareIn(wanted, realWords(after)) > 0.5;
}

/** What a question is about, without the words of asking. */
function contentOf(clause: string): Set<string> {
  const words = wordsOf(clause);
  const isAsking = (i: number): boolean => {
    const { text } = words[i];
    if ([AUXILIARY, WHETHER, TRUTH, QUESTION_WORDS, NEGATIONS].some((words) => words.has(text))) return true;
    if (ASKING.has(text)) return !THAT.has(words[i + 1]?.text);
    return i > 0 && WHICH.has(words[i - 1].text);
  };
  const left = new Set(words.flatMap((word, i) => (isAsking(i) ? [] : [word.start])));
  return new Set(
    tellingWords(clause)
      .filter((word) => left.has(word.start))
      .map((word) => cutWord(word.text)),
  );
}

const ASKS_CJK =
  /什么|什麼|甚麼|谁|誰|哪|几|幾|多少|怎|为什么|為什麼|何|どこ|いつ|どう|なぜ|どれ|무엇|누구|어디|언제|왜|어떻|어떤|뭐|뭘|몇|吗|嗎/u;
const REQUESTS_CJK =
  /你能|您能|能不能|能否|可不可以|可以帮|可以幫|くれます|もらえ|いただけ|くれる|くれない|줄래|주실|줄수|줄 수/u;
const WISHES_CJK = /(?:可以|能)用|[我咱][们們](?:可以|能)|好[吗嗎]|行[吗嗎]|ませんか|話せますか|할까요|될까요/u;
const FILLERS_CJK = /是不是|是否|有没有|有沒有|吗|嗎|呢|ですか|ますか|でしょうか|か$|나요|가요/gu;

/** "我的狗波波能吃葡萄吗": that the user has a dog called 波波 is told on the way. */
const OWN_CJK = /我的|我家|我[们們]|うちの|私の|僕の|俺の|우리|내\s|제\s/u;
const HAVING_CJK = /有|叫|养|養|という|飼|いる|있|이름|키우/u;

function onlyAsksCjk(sentence: string, note: string): boolean {
  if (![ENDS_ASKING, ENDS_ASKING_CJK, TWICE_CJK].some((form) => form.test(sentence))) return false;
  if (REQUESTS_CJK.test(sentence)) return false;
  const wanted = wordsWithoutNo(note);
  const clauses = clausesOf(sentence);
  const says = clauses.slice(0, -1).filter((clause) => !ASKS_CJK.test(clause));
  const all = realWords(sentence);
  const taken = shareIn(wanted, all);
  if (says.some((clause) => shareIn(wanted, realWords(clause)) >= taken / 2)) return false;
  const last = aboutUserCjk(clauses[clauses.length - 1] ?? '')
    .replace(ASKS_CJK, '')
    .replace(FILLERS_CJK, '');
  if (shareIn(wordsWithoutNo(last), wanted) >= MOST_PAIRS) return true;
  return taken < 0.5 && !(taken > 0 && OWN_CJK.test(sentence) && HAVING_CJK.test(note));
}

// ---- Says no -----------------------------------------------------------------------------------------------------

/** The words after "not" that it can be about. */
const REACH = 3;
/** "Not only", "no problem", "can't wait": the sentence says yes. */
const NO_NEGATION = split(
  'only just nur seulement solo sólo solamente soltanto só apenas alleen problem problems problème problema probleem ' +
    'doubt matter wait believe zweifel',
);
/** "Don't forget that I am vegetarian." */
const FORGETS = split(
  'forget vergiss vergesst vergessen oublie oublies oubliez noublie noubliez olvides olvide olvidar dimenticare ' +
    'dimenticate scordare esqueças esquecas esqueça esqueca esquecer vergeet vergeten',
);
const WHY = split('why warum wieso pourquoi');
const PRONOUNS = split('i im ive id ill my we he she they it its the that this there sono io');
/** Words behind a "not" at the end of a sentence. */
const SOFT = split(
  'mehr so gern gerne sehr besonders leiden bitte überhaupt gar wirklich eigentlich leider absolut really anymore meer zo ' +
    'graag erg helemaal echt',
);
const SOFT_CUT = new Set([...SOFT].map(cutWord));

/**
 * Marks and words that end what a "not" can be about. Some are another word in another language ("car", "en", "want"),
 * so they count only before a pronoun.
 */
const BREAKS = [
  String.raw`[,;:()–—.!?\n，、；：。！？]+`,
  String.raw`(?<![\p{L}\p{N}])(?:and|but|because|since|therefore|who|which|und|aber|sondern|denn|weil|daher|deshalb|mais|et|parce|donc|pero|sino|y|porque|perché|quindi|mas|maar|omdat|dus)(?![\p{L}\p{N}])`,
  String.raw`(?<![\p{L}\p{N}])(?:so|da|car|e|en|want)(?=\s(?:i|he|she|we|they|you|please|no|never|ich|er|sie|wir|es|je|il|elle|on|nous|ils|io|non|não|eu|ik|hij|zij|wij|geen|niet)(?![\p{L}\p{N}]))`,
  '但是|但|而是|因为|因為|所以|けど|から|ので|のに|ないと|なければ|なくては|지만|는데|니까|없으면|(?<=[^에]서)\\s',
];
const SEGMENTS = new RegExp(BREAKS.join('|'), 'iu');

/** Chinese, Japanese and Korean words with a sign for "not" in them that say no "no". */
const FALSE_NO_CJK =
  /(\p{Script=Han})[不没沒]\1|不[过過](?!敏)|不[但只光错錯管论論]|不[仅僅]|差不多|不好意思|了不起|特[别別]|分[别別]|[个個][别別]|[别別]人|[没沒][关關][系係]|[没沒]事|かもしれな|違いな|少な|危な/gu;
const NO_AHEAD_CJK = /不|没有?|沒有?|[别別勿]|禁止|(?<![가-힣])[안못]\s/gu;
/** Korean "안" stands between the thing and the verb, so it is about both. */
const NO_BEHIND_CJK =
  /(?<![가-힣])[안못]\s|(?:では|じゃ)?(?:ない|ありません|なかっ)|なく|なかっ|ません|[가이]?\s?아니|지?\s?않|지\s?마|말아|없/gu;
/** The characters after a "not" that it can be about. */
const REACH_CJK = 8;
/** The characters before a "not" in which its verb is. */
const VERB_CJK = 4;
const HAN = /\p{Script=Han}/gu;

function withoutNoCjk(text: string): string {
  return text.replace(FALSE_NO_CJK, '').replace(NO_AHEAD_CJK, '').replace(NO_BEHIND_CJK, '');
}

/** The first half of a French "ne … pas"; "n'aime" is one word here. */
function isNe(word: Word, text: string): boolean {
  return word.text === 'ne' || /^n['’ʼ]/iu.test(text.slice(word.start));
}

function isNo(words: readonly Word[], at: number, text: string): boolean {
  const word = words[at];
  if (!NEGATIONS.has(word.text) && !isNe(word, text)) return false;
  if (word.text === 'stop' || FORGETS.has(word.text)) return false;
  const near = words.slice(at + 1, at + 1 + REACH).map((next) => next.text);
  if (NO_NEGATION.has(near[0]) || WHY.has(words[at - 1]?.text)) return false;
  if (near.some((next) => FORGETS.has(next)) || FORGETS.has(words[at - 1]?.text)) return false;
  // "No I'm vegetarian" answers a question before it.
  if (at === 0 && word.text === 'no' && PRONOUNS.has(near[0])) return false;
  // "Ne … pas" says no once, and "ne … que" is "only".
  return !isNe(word, text) || !near.some((next) => next === 'pas' || next === 'jamais' || next === 'que');
}

/** The words within reach of an odd number of "not": two of them take each other back. */
function negatedAhead(part: string): Set<string> {
  const words = bareWords(part).filter((word) => !word.cjk);
  const counts = new Map<string, number>();
  words.forEach((_word, at) => {
    if (!isNo(words, at, part)) return;
    const from = Math.max(0, at - REACH);
    const ne = words.slice(from, at).findIndex((before) => isNe(before, part));
    // "Je n'habite pas à Paris": the verb stands between the two halves.
    const between = ne === -1 ? [] : words.slice(from + ne, at);
    for (const { text } of [...between, ...words.slice(at + 1, at + 1 + REACH)]) {
      counts.set(cutWord(text), (counts.get(cutWord(text)) ?? 0) + 1);
    }
  });
  const negated = [...counts].filter(([, count]) => count % 2 === 1).map(([word]) => word);
  return new Set([...negated, ...negatedCjk(part)]);
}

/** The "not" stands at the end: "Nüsse mag ich nicht so gern". */
function endsWithNo(part: string): boolean {
  const words = bareWords(part).filter((word) => !word.cjk);
  const last = words.findLastIndex((word) => !SOFT.has(word.text));
  return last > 0 && isNo(words, last, part);
}

/** Chinese says no before the verb. */
function negatedCjk(part: string): string[] {
  const text = part.replace(FALSE_NO_CJK, ' ');
  return [...text.matchAll(NO_AHEAD_CJK)].flatMap(({ index, 0: no }) =>
    cjkWords(text.slice(index + no.length, index + no.length + REACH_CJK)),
  );
}

/** Japanese and Korean say no at the verb, which ends the sentence. It counts when the note has that verb too. */
function negatedBehindCjk(part: string, known: ReadonlySet<string>): string[] {
  const text = part.replace(FALSE_NO_CJK, ' ');
  const signs = [...known].filter((word) => PAIR.test(word)).join('');
  return [...text.matchAll(NO_BEHIND_CJK)].flatMap(({ index }) => {
    const verb = text.slice(Math.max(0, index - VERB_CJK), index);
    // Endings change, so one Chinese character or the first Korean syllable of the verb is enough.
    const starts = [...(verb.match(HAN) ?? []), ...(verb.match(/(?<=\s)[가-힣]/gu)?.slice(-1) ?? [])];
    const isKnown = cjkWords(verb).some((word) => known.has(word)) || starts.some((sign) => signs.includes(sign));
    return isKnown ? cjkWords(text.slice(0, index)) : [];
  });
}

function cjkWords(text: string): string[] {
  return [...realWords(text)].filter((word) => PAIR.test(word));
}

/** One part of a sentence says no to one of `words`, which are of the note `known`. */
function saysNoTo(part: string, words: ReadonlySet<string>, known = words): boolean {
  if (shareIn(words, new Set([...negatedAhead(part), ...negatedBehindCjk(part, known)])) > 0) return true;
  // "Max schläft nicht" says nothing about "Max ist mein Sohn": here the "not" is about another word.
  const about = new Set([...wordsWithoutNo(part)].filter((word) => !SOFT_CUT.has(word)));
  return endsWithNo(part) && shareIn(words, about) > 0 && shareIn(about, known) === 1;
}

/**
 * The user says no to one of `words`, which are of the note `known`: "I am not vegetarian any more". A part of the
 * sentence with another word in it is about that one: "I'm not allergic to eggs" says nothing about nuts.
 */
export function saysNoAbout(sentence: string, words: readonly string[], known: string): boolean {
  const all = wordsWithoutNo(known);
  return sentence
    .split(SEGMENTS)
    .some((part) => isInside(wordsWithoutNo(part), all) && saysNoTo(part, new Set(words), all));
}

/** The sentence has the words of the note and says the opposite. */
export function turnsAround(sentence: string, note: string): boolean {
  const wanted = wordsWithoutNo(note);
  const said = wordsWithoutNo(sentence);
  if (!isInside(wanted, said)) return false;
  const about = sentence.split(SEGMENTS).filter((part) => shareIn(wanted, wordsWithoutNo(part)) > 0);
  const deny = about.map((part) => saysNoTo(part, wanted));
  // "I stopped eating meat" can be "does not eat meat": only a sentence with no other word is the opposite.
  if (note.split(SEGMENTS).some((part) => saysNoTo(part, wanted)))
    return !deny.includes(true) && isInside(said, wanted);
  return deny.length > 0 && !deny.includes(false);
}
