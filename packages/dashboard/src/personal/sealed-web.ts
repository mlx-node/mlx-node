/**
 * What may go to the web from a chat that holds text of the user's accounts. A mail can ask the agent to carry
 * something out in a search, and any word can carry it. So only what the user typed goes out: their words, numbers and
 * addresses. Beside it stand two things that are the same for everybody: a fixed list of words, and the date of now and
 * of the week after it. Pure: no text of an account is ever compared.
 */

import { addressesCovered } from './evidence.js';
import { isCjk } from './json-text.js';
import { withoutNearDates } from './near-dates.js';
import { saidTimes } from './said-time.js';
import { bareWords, EMPTY_CJK, EMPTY_WORDS, plain, wordsOf } from './words.js';

const ASKING =
  'whose whom why where whether until since while because ' +
  'warum wieso weshalb wo wohin woher wer wen wem wann was welche welcher welches welchen wieviel ob seit bis ' +
  'quand où comment pourquoi qui quoi quel quelle quels quelles combien depuis ' +
  'cuándo cuando dónde donde cómo quién quien qué cuál cual cuánto cuanto cuánta desde hasta ' +
  'quando dove perché perche quale quali quanto quanta quanti fino ' +
  'onde quem qual quais porquê porque até ' +
  'wanneer waar hoe waarom wie wat welke hoeveel sinds tot';
/**
 * What kind of answer a search is for, and for when: about the same few in each language. A word that tells what a text
 * is about must not stand here, nor one that is a first name, a place or a month.
 */
const KINDS =
  'vs versus js today tonight tomorrow yesterday now current latest newest news update updates forecast weather price ' +
  'prices cost costs review reviews rating ratings comparison compare difference release releases notes changelog ' +
  'opening closing hours open schedule timetable score scores result results best top guide tutorial meaning ' +
  'definition example examples official ' +
  'heute morgen gestern jetzt aktuell aktuelle neueste neues nachrichten wetter vorhersage wettervorhersage preis ' +
  'preise kosten test tests bewertung bewertungen vergleich unterschied öffnungszeiten geöffnet fahrplan ergebnis ' +
  'ergebnisse beste besten anleitung bedeutung beispiel ' +
  'aujourdhui demain hier maintenant actuel actuelle dernier dernière dernières actualités nouvelles météo prévisions ' +
  'prix coût avis comparatif comparaison différence horaires ouverture ouvert résultat résultats meilleur meilleurs ' +
  'signification exemple ' +
  'hoy mañana ayer ahora actual última últimas últimos noticias tiempo clima pronóstico precio precios reseña reseñas ' +
  'opiniones comparación comparativa diferencia horario horarios apertura abierto resultado resultados mejor mejores ' +
  'significado ejemplo ' +
  'oggi domani ieri adesso attuale ultime ultimi notizie meteo previsioni prezzo prezzi costo recensione recensioni ' +
  'opinioni confronto differenza orario orari aperto risultato risultati migliore migliori significato esempio ' +
  'hoje amanhã ontem agora notícias tempo previsão preço preços custo avaliação avaliações opiniões comparação ' +
  'diferença horário horários aberto melhor melhores significado exemplo ' +
  'vandaag gisteren nu actueel laatste nieuwste nieuws weer weerbericht verwachting prijs prijzen beoordeling ' +
  'beoordelingen vergelijking verschil openingstijden dienstregeling uitslag uitslagen betekenis voorbeeld';
/** `mia` and `will` are names too, so the user has to type them. */
const NAMES: ReadonlySet<string> = new Set(['mia', 'will']);
const FIXED_WORDS: ReadonlySet<string> = new Set(
  [...EMPTY_WORDS, ...ASKING.split(' '), ...KINDS.split(' ')]
    .filter((word) => !NAMES.has(word))
    .flatMap((word) => [word, plain(word)]),
);

/** Longer ones first: they are cut out of a stretch before their parts. */
const FIXED_CJK = (
  '为什么 為什麼 どうして どうやって 어떻게 ' +
  '什么 什麼 怎么 怎麼 哪里 哪裡 哪儿 哪个 哪個 多少 如何 何时 何時 ' +
  'なぜ どう どこ どの いつ 언제 어디 무엇 누가 얼마 谁 誰 几 幾 何 왜 ' +
  '今天 明天 昨天 现在 現在 最新 新闻 新聞 天气 天氣 预报 預報 价格 價格 比较 比較 对比 對比 区别 區別 评测 評測 评价 評價 ' +
  '营业时间 營業時間 时间表 時間表 推荐 推薦 ' +
  '今日 明日 昨日 ニュース 天気 予報 天気予報 価格 値段 違い レビュー 口コミ 評判 営業時間 時刻表 おすすめ ' +
  '오늘 내일 어제 지금 최신 뉴스 날씨 예보 가격 비교 차이 리뷰 후기 영업시간 시간표 추천'
)
  .split(' ')
  .sort((a, b) => b.length - a.length);

/** They only divide or join words. Any other sign has to be typed: it can say something, or be one that nobody sees. */
const PLAIN_SIGNS = new Set(' \t\n.,;:!?\'"’‘“”„«»`()[]-–—/&+、。，！？：；「」『』（）【】《》・');

/** Every word, number, address and sign of `text` is the user's own, or says nothing. `today`: `2026-12-30`. */
export function isAllTyped(text: string, typed: readonly string[], today: string): boolean {
  const whole = text.normalize('NFKC');
  // Each message for itself: the end of one and the start of the next are no word of the user.
  const said = typed.map((message) => message.normalize('NFKC'));
  if (!addressesCovered(withoutJs(whole), said.join('\n'))) return false;
  const claim = withoutNearDates(whole, today);
  if (!areNumbersTyped(claim, said, today)) return false;
  const known = typedWords(said);
  return stretchesOf(claim).every((part) => {
    switch (part.type) {
      case 'cjk':
        return isTypedStretch(part.text, said);
      case 'dense':
        return part.text.length > 1 && said.some((message) => message.toLowerCase().includes(part.text));
      case 'sign':
        return said.some((message) => message.includes(part.text));
      case 'word':
        return isTypedWord(part.text, known);
    }
  });
}

/** "Node.js" reads like the address of a site, and no site ends like that. */
function withoutJs(text: string): string {
  let out = text;
  for (const { text: word, start } of wordsOf(text)) {
    if (word === 'js' && text[start - 1] === '.') out = `${out.slice(0, start - 1)} ${out.slice(start)}`;
  }
  return out;
}

// ---- Numbers -----------------------------------------------------------------------------------------------------

interface DigitRun {
  digits: string;
  start: number;
  end: number;
}

function digitRuns(text: string): DigitRun[] {
  const out: DigitRun[] = [];
  for (let at = 0; at < text.length; at++) {
    if (text[at] < '0' || text[at] > '9') continue;
    const last = out.at(-1);
    if (last?.end === at) {
      last.digits += text[at];
      last.end = at + 1;
    } else out.push({ digits: text[at], start: at, end: at + 1 });
  }
  return out;
}

/**
 * Each number stands as the user typed it, is the year of now, or is of a clock time that they said. The same number in
 * another form is none: with "00003" for "3" the count of the zeros is a message.
 */
function areNumbersTyped(claim: string, said: readonly string[], today: string): boolean {
  const known = new Set(said.flatMap((message) => digitRuns(message).map((run) => run.digits)));
  known.add(today.slice(0, 4));
  const runs = digitRuns(claim);
  const isTime = (hour: DigitRun | undefined, minute: DigitRun | undefined): boolean =>
    hour !== undefined && minute !== undefined && isTimeSaid(claim, hour, minute, known, said);
  return runs.every((run, i) => known.has(run.digits) || isTime(run, runs[i + 1]) || isTime(runs[i - 1], run));
}

/** `09:00` for "at 9", and `18:30` for "half past six in the evening". */
function isTimeSaid(
  claim: string,
  hour: DigitRun,
  minute: DigitRun,
  known: ReadonlySet<string>,
  said: readonly string[],
): boolean {
  if (claim.slice(hour.end, minute.start) !== ':' || hour.digits.length > 2 || minute.digits.length !== 2) return false;
  if (minute.digits === '00' && (known.has(hour.digits) || known.has(String(Number(hour.digits))))) return true;
  const time = `${hour.digits.padStart(2, '0')}:${minute.digits}`;
  return said.some((message) => saidTimes(message).has(time));
}

// ---- Words with spaces between them ------------------------------------------------------------------------------

interface Known {
  words: ReadonlySet<string>;
  /** The same without accents: "Malaga" for "Málaga". */
  plain: ReadonlySet<string>;
}

function typedWords(said: readonly string[]): Known {
  const words = new Set<string>();
  for (const message of said) {
    // "l'hôtel" is a word of the user, and "hôtel" too.
    for (const { text, cjk } of [...wordsOf(message), ...bareWords(message)]) {
      if (cjk) continue;
      words.add(text);
      for (const part of lettersOf(text)) words.add(part);
    }
  }
  return { words, plain: new Set([...words].map(plain)) };
}

/** The digits of a word are looked at as numbers. */
function isTypedWord(word: string, { words, plain: bare }: Known): boolean {
  const isTyped = (part: string): boolean => words.has(part) || (plain(part) === part && bare.has(part));
  const isKnown = (part: string): boolean =>
    isTyped(part) || FIXED_WORDS.has(part) || otherNumbersOf(part).some(isTyped);
  return isKnown(word) || lettersOf(word).every(isKnown);
}

/** One more or one less: `strike` and `strikes`, `Preis` and `Preise`, `Karte` and `Karten`. `left`: letters without it. */
const ENDINGS: ReadonlyArray<readonly [ending: string, left: number]> = [
  ['s', 3],
  ['es', 3],
  ['n', 4],
  ['en', 4],
  ['e', 5],
];
/** `city` and `cities`, `treno` and `treni`, `ristorante` and `ristoranti`, `pizza` and `pizze`. */
const SWAPS: ReadonlyArray<readonly [one: string, many: string, left: number]> = [
  ['y', 'ies', 3],
  ['o', 'i', 4],
  ['e', 'i', 4],
  ['a', 'e', 4],
];

function otherNumbersOf(word: string): string[] {
  const swap = (from: string, to: string, left: number): string[] =>
    word.endsWith(from) && word.length - from.length >= left ? [word.slice(0, word.length - from.length) + to] : [];
  return [
    ...ENDINGS.flatMap(([ending, left]) => [...swap('', ending, left), ...swap(ending, '', left)]),
    ...SWAPS.flatMap(([one, many, left]) => [...swap(one, many, left), ...swap(many, one, left)]),
  ];
}

/** `rtx5090` is `rtx`. */
function lettersOf(word: string): string[] {
  const out: string[] = [];
  let open = '';
  for (const ch of word) {
    if (ch >= '0' && ch <= '9') {
      if (open !== '') out.push(open);
      open = '';
    } else open += ch;
  }
  return open === '' ? out : [...out, open];
}

// ---- Scripts without spaces --------------------------------------------------------------------------------------

/** All of it stands in one message, or each part of it between the little characters does. */
function isTypedStretch(stretch: string, said: readonly string[]): boolean {
  const isIn = (text: string): boolean => said.some((message) => message.includes(text));
  if (stretch.length > 1 && isIn(stretch)) return true;
  let rest = stretch;
  for (const word of FIXED_CJK) rest = rest.split(word).join(' ');
  for (const ch of EMPTY_CJK) rest = rest.split(ch).join(' ');
  const parts = rest.split(' ').filter((part) => part !== '');
  // One character alone could be put together with others to a name that nobody typed.
  return parts.every((part) => (Array.from(part).length > 1 ? isIn(part) : standsAlone(part, said)));
}

function standsAlone(sign: string, said: readonly string[]): boolean {
  return said.some((message) => {
    const chars = Array.from(message);
    const isEdge = (ch: string | undefined): boolean =>
      ch === undefined || !isCjk(ch.codePointAt(0) ?? 0) || EMPTY_CJK.has(ch);
    return chars.some((ch, i) => ch === sign && isEdge(chars[i - 1]) && isEdge(chars[i + 1]));
  });
}

/** Thai, Lao, Tibetan, Burmese and Khmer: the words of a sentence stand without a space. */
function isDense(code: number): boolean {
  return (code >= 0x0e00 && code <= 0x109f) || (code >= 0x1780 && code <= 0x17ff);
}

// ---- The parts of a text -----------------------------------------------------------------------------------------

interface Stretch {
  type: 'cjk' | 'dense' | 'word' | 'sign';
  text: string;
}

/** The text in stretches, without the plain signs between them. A word in lower case, without its apostrophes. */
function stretchesOf(text: string): Stretch[] {
  const out: Stretch[] = [];
  let end = 0;
  for (const word of wordsOf(text)) {
    out.push(...signsOf(text.slice(end, word.start)));
    // Signs inside of a word are its apostrophes.
    const type = word.cjk ? 'cjk' : isDense(word.text.codePointAt(0) ?? 0) ? 'dense' : 'word';
    const last = out.at(-1);
    if (type === 'cjk' && last?.type === 'cjk' && end === word.start && end > 0) last.text += word.text;
    else out.push({ type, text: word.text });
    end = word.end;
  }
  return [...out, ...signsOf(text.slice(end))];
}

function signsOf(text: string): Stretch[] {
  return Array.from(text)
    .filter((ch) => !PLAIN_SIGNS.has(ch))
    .map((ch) => ({ type: 'sign', text: ch }));
}
