/**
 * The small numbers, clock times and days that the words of a user say, in the languages of `intent-words.ts`: "two
 * kids", "half past six", "übermorgen", "下周三". The day words of the tools are in `day-words.ts`. A word that means
 * something else too ("once", "may") counts as the number, so only what is small may rest on one.
 */

import { DAY_TIME, type DayClock, EVENING_TIME, monthsAway } from './day-words.js';
import { plain, type Word, wordsOf } from './words.js';
import { addDays, dateIn, partsOf, weekdayOf } from './zone-time.js';

/** Words without accents. */
function split(words: string): Set<string> {
  return new Set(words.split(' ').map(plain));
}

/** The words of each row count up from its number. */
function counted(rows: ReadonlyArray<readonly [from: number, words: string]>): Map<string, number> {
  return new Map(rows.flatMap(([from, words]) => words.split(' ').map((word, i) => [plain(word), from + i] as const)));
}

// ---- Numbers -----------------------------------------------------------------------------------------------------

/** The days of a month are the most: a phone number or an amount stays strict. */
const SMALL = 31;

const GERMAN_TENS =
  'zwanzig einundzwanzig zweiundzwanzig dreiundzwanzig vierundzwanzig fünfundzwanzig sechsundzwanzig ' +
  'siebenundzwanzig achtundzwanzig neunundzwanzig dreißig einunddreißig';
const GERMAN_FIRST =
  'erst zweit dritt viert fünft sechst siebt acht neunt zehnt elft zwölft dreizehnt vierzehnt fünfzehnt sechzehnt ' +
  'siebzehnt achtzehnt neunzehnt';
const withEnd = (words: string, end: string): string => words.replaceAll(' ', `${end} `) + end;

const NUMBERS = counted([
  [0, 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen'],
  [17, 'seventeen eighteen nineteen twenty'],
  [30, 'thirty'],
  [1, 'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth'],
  [15, 'fifteenth sixteenth seventeenth eighteenth nineteenth twentieth'],
  [30, 'thirtieth'],
  [0, 'null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn'],
  [17, 'siebzehn achtzehn neunzehn'],
  [20, GERMAN_TENS],
  ...['e', 'en', 'er', 'es', 'em'].map((end) => [1, withEnd(GERMAN_FIRST, end)] as const),
  ...['ste', 'sten', 'ster'].map((end) => [20, withEnd(GERMAN_TENS, end)] as const),
  [0, 'zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize'],
  [20, 'vingt'],
  [30, 'trente'],
  [1, 'premier deuxième troisième quatrième cinquième sixième septième huitième neuvième dixième'],
  [1, 'première seconde'],
  [0, 'cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince dieciséis diecisiete'],
  [18, 'dieciocho diecinueve veinte veintiuno veintidós veintitrés veinticuatro veinticinco veintiséis veintisiete'],
  [28, 'veintiocho veintinueve treinta'],
  [1, 'primero segundo tercero cuarto quinto sexto séptimo octavo noveno décimo'],
  [0, 'zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici sedici'],
  [17, 'diciassette diciotto diciannove venti ventuno ventidue ventitré ventiquattro venticinque ventisei ventisette'],
  [28, 'ventotto ventinove trenta trentuno'],
  [1, 'primo secondo terzo'],
  [1, 'um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis dezessete dezoito'],
  [16, 'dezasseis dezassete dezoito dezenove vinte'],
  [2, 'duas'],
  [19, 'dezanove'],
  [30, 'trinta'],
  [0, 'nul een twee drie vier vijf zes zeven acht negen tien elf twaalf dertien veertien vijftien zestien zeventien'],
  [18, 'achttien negentien twintig eenentwintig tweeëntwintig drieëntwintig vierentwintig vijfentwintig'],
  [26, 'zesentwintig zevenentwintig achtentwintig negenentwintig dertig eenendertig'],
  [1, 'eerste tweede derde vierde vijfde zesde zevende achtste negende tiende elfde twaalfde'],
]);
const JOINS = split('et y e');
/** Alone they are "a", and the German "um" is "at". */
const ARTICLES = split('un um een');
/** Behind a small number they make a large one. */
const LARGE = split(
  'hundred thousand million billion hundert tausend millionen cent cents mille millions cien ciento cientos mil millones ' +
    'cento milioni milhões honderd duizend miljoen',
);
/** Without accents. */
export const MONTHS: ReadonlyMap<string, number> = counted(
  [
    'january february march april may june july august september october november december',
    'januar februar märz april mai juni juli august september oktober november dezember',
    'janvier février mars avril mai juin juillet août septembre octobre novembre décembre',
    'enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre',
    'gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre',
    'janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro',
    'januari februari maart april mei juni juli augustus september oktober november december',
    'jan feb mar apr may jun jul aug sept oct nov dec',
  ].map((words) => [1, words] as const),
);

/** The word at a place without its accents; '' where none is. */
function wordAt(words: readonly Word[], at: number): string {
  return plain(words[at]?.text ?? '');
}

/** The number that begins at a word, and the place after it. A null value: too large to be read. */
interface Found {
  value: number | null;
  next: number;
}

function numberAt(words: readonly Word[], at: number): Found | null {
  const first = NUMBERS.get(wordAt(words, at));
  if (first === undefined) return null;
  let value = first;
  let next = at + 1;
  const isTens = first === 20 || first === 30;
  const behind = isTens && JOINS.has(wordAt(words, next)) ? next + 1 : next;
  const more = NUMBERS.get(wordAt(words, behind)) ?? 0;
  // "Twenty-one", "vingt et un", and French has "dix-sept" too.
  if (more > (first === 10 ? 6 : 0) && more < 10 && (isTens || first === 10)) {
    value += more;
    next = behind + 1;
  }
  return { value: value > SMALL || LARGE.has(wordAt(words, next)) ? null : value, next };
}

const DIGITS_CJK = '零一二三四五六七八九';
const NUMERALS_CJK = `${DIGITS_CJK}〇两兩十百千万萬亿億`;

interface Numeral {
  value: number | null;
  start: number;
  end: number;
}

/** Each row of Chinese and Japanese numerals, and of plain digits. */
function numeralsIn(text: string): Numeral[] {
  const out: Numeral[] = [];
  for (let start = 0; start < text.length;) {
    const signs = [NUMERALS_CJK, '0123456789'].find((all) => all.includes(text[start]));
    let end = start + 1;
    if (signs !== undefined) {
      while (end < text.length && signs.includes(text[end])) end++;
      const row = text.slice(start, end);
      const value = signs === NUMERALS_CJK ? valueCjk(row) : Number(row);
      out.push({ value: value !== null && value <= SMALL ? value : null, start, end });
    }
    start = end;
  }
  return out;
}

/** `三`, `十`, `十二`, `二十三`; null for anything else. */
function valueCjk(row: string): number | null {
  const digit = (sign: string): number => ('两兩'.includes(sign) ? 2 : sign === '〇' ? 0 : DIGITS_CJK.indexOf(sign));
  const [tens, ones, ...rest] = row.split('十');
  if (rest.length > 0 || tens.length > 1 || (ones?.length ?? 0) > 1) return null;
  if (ones === undefined) return digit(tens) === -1 ? null : digit(tens);
  return (tens === '' ? 1 : digit(tens)) * 10 + (ones === '' ? 0 : digit(ones));
}

/** The numbers up to {@link SMALL} that the text says in words, as digits: "two kids", "half past six", "八岁", "May". */
export function saidNumbers(text: string): string[] {
  const words = wordsOf(text);
  const found: Array<number | []> = numeralsIn(text.normalize('NFKC')).map(({ value }) => value ?? []);
  for (let at = 0; at < words.length;) {
    const word = wordAt(words, at);
    const { value, next } = numberAt(words, at) ?? { value: null, next: at + 1 };
    if (value !== null && !(value === 1 && ARTICLES.has(word))) found.push(value);
    found.push(MONTHS.get(word) ?? []);
    at = next;
  }
  for (const { hour, minute } of clocksIn(text)) {
    found.push(hour, hour < 12 ? hour + 12 : hour, minute === 0 ? [] : minute);
  }
  return [...new Set(found.flat())].map(String);
}

// ---- Clock times -------------------------------------------------------------------------------------------------

/** As it was said: "six" can be both of them. */
interface Clock {
  hour: number;
  minute: number;
  /** "Not at six". */
  isNo: boolean;
}

const CLOCK_BEFORE = new Set('at um à las alle às om'.split(' '));
const CLOCK_AFTER = split('oclock uhr uur heures heure');
const HALVES = split('demie demi media mezza mezzo meia');
const DAY_UNITS = split('day days tag tage tagen jour jours día días dia dias giorno giorni dag dagen');
const WEEK_UNITS = split('week weeks woche wochen semaine semaines semana semanas settimana settimane weken');
const MONTH_UNITS = split('month months monat monate monaten mois mes meses mese mesi mês maand maanden');
const SHORT_UNITS = split(
  'hour hours minute minutes stunde stunden minuten hora horas minuto minutos ora ore minuti uren minuut',
);

function clocksIn(text: string): Clock[] {
  const words = wordsOf(text);
  const has = (at: number, forms: ReadonlySet<string>): boolean => forms.has(wordAt(words, at));
  const found = words.flatMap((_word, at): Clock[] => {
    const hour = hourAt(words, at);
    if (hour === null) return [];
    const { value, next } = hour;
    const before = value === 1 ? 12 : value - 1;
    const lead = wordAt(words, at - 1);
    const isNo = (from: number): boolean => isRefused(text, words, from);
    if (lead === 'past' && wordAt(words, at - 2) === 'half') return [{ hour: value, minute: 30, isNo: isNo(at - 2) }];
    if (lead === 'halb') return [{ hour: before, minute: 30, isNo: isNo(at - 1) }];
    // "Half six" is 6:30, and Dutch "half zeven" is too.
    if (lead === 'half') return [before, value].map((one) => ({ hour: one, minute: 30, isNo: isNo(at - 1) }));
    const isClock = has(next, CLOCK_AFTER);
    const end = isClock ? next + 1 : next;
    if (has(end, JOINS) && has(end + 1, HALVES)) return [{ hour: value, minute: 30, isNo: isNo(at) }];
    const isUnit = [DAY_UNITS, WEEK_UNITS, SHORT_UNITS].some((units) => has(next, units));
    if (!isClock && (isUnit || !CLOCK_BEFORE.has(words[at - 1]?.text))) return [];
    const isLonger = text[words[next - 1].end] === ':' && words[next]?.start === words[next - 1].end + 1;
    return [{ hour: value, minute: isLonger ? Number(words[next].text) : 0, isNo: isNo(at) }];
  });
  return [...found, ...clocksCjk(text.normalize('NFKC'))].filter(({ minute }) => minute < 60);
}

/** The hour of `6` or "six". */
function hourAt(words: readonly Word[], at: number): { value: number; next: number } | null {
  const { text } = words[at];
  const read = text.length <= 2 && Number(text) > 0 ? { value: Number(text), next: at + 1 } : numberAt(words, at);
  const value = read?.value ?? 0;
  return read === null || value < 1 || value > 24 ? null : { value, next: read.next };
}

/** `六点半`, `18時`, `3点`. */
function clocksCjk(text: string): Clock[] {
  return numeralsIn(text).flatMap(({ value, start, end }) => {
    const after = text.slice(end).trimStart();
    const isNo = !isMeantCjk(text, start, end + 1);
    if (value === null || value > 24 || !['点', '點', '時', '时'].some((sign) => after.startsWith(sign))) return [];
    if (after[1] === '半') return [{ hour: value, minute: 30, isNo }];
    // "3時間" is three hours long, and "早一点" is "a bit earlier".
    const isNone = after[1] === '間' || after[1] === '间' || (value === 1 && !['钟', '鐘', '整'].includes(after[1]));
    return isNone ? [] : [{ hour: value, minute: 0, isNo }];
  });
}

/** What the app itself takes for these words: a day has its {@link DAY_TIME}, an evening its {@link EVENING_TIME}. */
const NAMED_TIMES: ReadonlyArray<{ time: string; words: ReadonlySet<string>; cjk: readonly string[] }> = [
  {
    time: '12:00',
    words: split('noon midday mittag mittags midi mediodía mezzogiorno'),
    cjk: ['中午', '正午', 'お昼', '정오'],
  },
  {
    time: '00:00',
    words: split('midnight mitternacht minuit medianoche mezzanotte middernacht'),
    cjk: ['午夜', '零点', '真夜中', '자정'],
  },
  {
    time: EVENING_TIME,
    words: split('evening tonight abend abends soir noche sera stasera noite avond vanavond'),
    cjk: ['晚上', '今晚', '明晚', '傍晚', '今夜', '夕方', '저녁'],
  },
  {
    time: DAY_TIME,
    words: split('morning morgens vormittag matin mattina manhã ochtend'),
    cjk: ['早上', '早晨', '明早', '上午', '朝', '아침'],
  },
];

/** The clock times that the text says, as `HH:MM`: "at six" is 06:00 and 18:00, "noon" is 12:00. */
export function saidTimes(text: string): Set<string> {
  return timesIn(text).said;
}

/** The ones that it says no to: "not at noon, in the evening". */
export function refusedTimes(text: string): Set<string> {
  const { said, refused } = timesIn(text);
  return new Set([...refused].filter((time) => !said.has(time)));
}

function timesIn(text: string): { said: Set<string>; refused: Set<string> } {
  const [said, refused] = [new Set<string>(), new Set<string>()];
  const words = wordsOf(text);
  const add = (time: string, isNo: boolean): void => void (isNo ? refused : said).add(time);
  for (const { time, words: names, cjk } of NAMED_TIMES) {
    for (const [at, word] of words.entries()) if (names.has(plain(word.text))) add(time, isRefused(text, words, at));
    for (const part of cjk) for (const at of placesOf(text, part)) add(time, !isMeantCjk(text, at, at + part.length));
  }
  for (const [at, { text: word }] of words.entries()) {
    if (word.endsWith('abend') && word !== 'sonnabend') add(EVENING_TIME, isRefused(text, words, at));
    if (isMorning(words, at)) add(DAY_TIME, isRefused(text, words, at));
  }
  const clock = (hour: number, minute: number): string =>
    `${String(hour % 24).padStart(2, '0')}:${String(minute).padStart(2, '0')}`;
  for (const { hour, minute, isNo } of clocksIn(text)) {
    add(clock(hour, minute), isNo);
    if (hour <= 12) add(clock(hour + 12, minute), isNo);
  }
  return { said, refused };
}

// ---- Days --------------------------------------------------------------------------------------------------------

const TODAY = split('today tonight heute aujourdhui hoy oggi stasera hoje vandaag vanavond');
const TOMORROW = split('tomorrow tmrw morgen demain mañana domani amanhã');
const DAY_AFTER = split('übermorgen dopodomani overmorgen');
/** Before "tomorrow": "the day after tomorrow", "après-demain". */
const AFTER = split('after après pasado depois');
const NEXT = split(
  'next nächste nächsten nächster nächstes kommende kommenden kommender prochain prochaine próximo próxima prossimo ' +
    'prossima volgende',
);
/** Without accents. Monday is 0. */
export const WEEKDAYS: ReadonlyMap<string, number> = counted(
  [
    'monday tuesday wednesday thursday friday saturday sunday',
    'montag dienstag mittwoch donnerstag freitag samstag sonntag',
    'lundi mardi mercredi jeudi vendredi samedi dimanche',
    'lunes martes miércoles jueves viernes sábado domingo',
    'lunedì martedì mercoledì giovedì venerdì sabato domenica',
    'maandag dinsdag woensdag donderdag vrijdag zaterdag zondag',
  ].map((words) => [0, words] as const),
);
/** They mean something else too, so they need a word before them: "on sat", "para quarta". */
const SHORT_WEEKDAYS = new Map([
  ...counted([
    [0, 'mon tue wed thu fri sat sun'],
    [0, 'segunda terça quarta quinta sexta'],
  ]),
  ['tues', 1],
  ['weds', 2],
  ['thurs', 3],
  ['sonnabend', 5],
]);
const DAY_BEFORE = split('on next this to till until for by am na para até próxima');
/** A longer name begins compounds: "Freitagabend", "mondays". */
const COMPOUND = 6;

function weekdayAt(words: readonly Word[], at: number): number | null {
  const name = wordAt(words, at);
  const isAfter = DAY_BEFORE.has(wordAt(words, at - 1)) || wordAt(words, at + 1) === 'feira';
  const known = WEEKDAYS.get(name) ?? (isAfter ? SHORT_WEEKDAYS.get(name) : undefined);
  if (known !== undefined) return known;
  return [...WEEKDAYS].find(([day]) => day.length >= COMPOUND && name.startsWith(day))?.[1] ?? null;
}

/** "Heute Morgen" and "por la mañana" are no tomorrow. */
function isMorning(words: readonly Word[], at: number): boolean {
  const [before, word] = [wordAt(words, at - 1), wordAt(words, at)];
  if (word === 'morgen') return ['heute', 'am', 'guten', 'jeden', 'diesen', 'goede', 'elke'].includes(before);
  return word === 'manana' && ['la', 'esta', 'cada'].includes(before);
}

function isNext(words: readonly Word[], at: number): boolean {
  if (NEXT.has(wordAt(words, at - 1)) || NEXT.has(wordAt(words, at + 1))) return true;
  return wordAt(words, at + 1) === 'que' && ['viene', 'vem'].includes(wordAt(words, at + 2));
}

const NOT = split('not nicht pas niet non não');
const SMALL_WORDS = split('on am the le el il op na a para auf den to until at um las alle om in');

/** "Not tomorrow", "nicht am Freitag". After a comma the "not" is about something else. */
function isRefused(text: string, words: readonly Word[], at: number): boolean {
  let before = at - 1;
  while (SMALL_WORDS.has(wordAt(words, before))) before -= 1;
  const no = words[before];
  if (no === undefined || !NOT.has(plain(no.text))) return false;
  const between = text.slice(no.end, words[at].start);
  return ![',', '.', ';', ':', '!', '?'].some((mark) => between.includes(mark));
}

const NOT_AHEAD_CJK = ['不是', '不要', '别', '別', '不'];
const NOT_BEHIND_CJK = ['じゃな', 'ではな', '말고', '아니'];

/** The words from `start` to `end` stand without a "not" beside them. */
function isMeantCjk(text: string, start: number, end: number): boolean {
  const [before, after] = [text.slice(0, start).trimEnd(), text.slice(end)];
  return !NOT_AHEAD_CJK.some((no) => before.endsWith(no)) && !NOT_BEHIND_CJK.some((no) => after.startsWith(no));
}

const DAYS_CJK: ReadonlyArray<readonly [days: number, words: readonly string[]]> = [
  [0, ['今天', '今日', '今晚', '今夜', '오늘']],
  [1, ['明天', '明日', '明晚', '明早', 'あした', '내일']],
  [2, ['后天', '後天', '明後日', 'あさって', '모레']],
];
const WEEKS_CJK = ['星期', '礼拜', '禮拜', '周', '週'];
const NEXT_WEEKS_CJK = [
  '下周',
  '下週',
  '下星期',
  '下个星期',
  '下個星期',
  '下礼拜',
  '下禮拜',
  '来週',
  '다음 주',
  '다음주',
];
const LATER_DAYS_CJK = [
  '天后',
  '天後',
  '天之后',
  '天之後',
  '天以后',
  '天以後',
  '日後',
  '日后',
  '日间后',
  '日間後',
  '일 뒤',
  '일 후',
];
const LATER_MONTHS_CJK = ['个月后', '個月後', 'か月後', 'ヶ月後', 'カ月後', '개월 뒤', '개월 후'];
const LATER_WEEKS_CJK = ['周后', '週後', '周後', '個星期後', '个星期后', '週間後', '주 뒤', '주 후'];

function placesOf(text: string, part: string): number[] {
  const places: number[] = [];
  for (let at = text.indexOf(part); at !== -1; at = text.indexOf(part, at + 1)) places.push(at);
  return places;
}

/** Each weekday of the text, and its place: `周六`, `土曜`, `토요일`. */
function weekdaysCjk(text: string): Array<{ day: number; start: number; end: number }> {
  const chinese = WEEKS_CJK.flatMap((week) =>
    placesOf(text, week).map((start) => ({ sign: text[start + week.length], start, end: start + week.length + 1 })),
  ).map(({ sign, ...place }) => ({ ...place, day: sign === '天' ? 6 : '一二三四五六日'.indexOf(sign ?? '-') }));
  const others = [
    { names: '月火水木金土日', end: '曜' },
    { names: '월화수목금토일', end: '요일' },
  ].flatMap(({ names, end }) =>
    placesOf(text, end).map((at) => ({
      day: names.indexOf(text[at - 1] ?? '-'),
      start: at - 1,
      end: at + end.length,
    })),
  );
  return [...chinese, ...others].filter(({ day }) => day !== -1);
}

const AGO = split('ago earlier geleden fa atrás');
const SINCE = split('vor seit since hace desde há depuis sinds');

/** "Two months ago", "vor zwei Monaten", "il y a deux mois": the number at `at` counts back. */
function isPast(words: readonly Word[], at: number): boolean {
  const count = hourAt(words, at);
  if (count === null) return false;
  const before = wordAt(words, at - 1);
  return (
    AGO.has(wordAt(words, count.next + 1)) || SINCE.has(before) || (before === 'a' && wordAt(words, at - 2) === 'y')
  );
}

const LATEST = 366;

/** The dates that the text can mean by its day words, counted from `clock`. "Not tomorrow" means none. */
export function saidDays(text: string, clock: DayClock): Set<string> {
  const today = dateIn(clock.now, clock.zone);
  const own = weekdayOf(today);
  const out = new Set<string>();
  const add = (days: number): void => void (days <= LATEST && out.add(addDays(today, days)));
  // "Next Friday" is this one or the one after it; on a Friday so is "Friday".
  const addWeekday = (day: number, next: boolean): void => {
    const ahead = (day - own + 7) % 7;
    add(ahead);
    if (next || ahead === 0) add(ahead + 7);
  };
  const addNextWeek = (): void => [7, 7 - own].forEach(add);
  const addMonths = (months: number): void => {
    const date = months > 12 ? null : monthsAway(today, months);
    if (date !== null) out.add(date);
  };
  const words = wordsOf(text);
  for (const [at, word] of words.entries()) {
    if (word.cjk || isRefused(text, words, at)) continue;
    const name = plain(word.text);
    const day = weekdayAt(words, at);
    if (day !== null) addWeekday(day, isNext(words, at));
    else if (TODAY.has(name)) add(0);
    else if (DAY_AFTER.has(name)) add(2);
    else if (TOMORROW.has(name) && !isMorning(words, at)) {
      add(AFTER.has(wordAt(words, at - (name === 'amanha' ? 2 : 1))) ? 2 : 1);
    } else if (WEEK_UNITS.has(name) && isNext(words, at)) addNextWeek();
    const count = isPast(words, at) ? null : hourAt(words, at);
    const unit = wordAt(words, count?.next ?? -1);
    if (count !== null && DAY_UNITS.has(unit)) add(count.value);
    if (count !== null && WEEK_UNITS.has(unit)) add(count.value * 7);
    if (count !== null && MONTH_UNITS.has(unit)) addMonths(count.value);
  }
  const flat = text.normalize('NFKC');
  const isMeant = (start: number, end: number): boolean => isMeantCjk(flat, start, end);
  for (const [days, names] of DAYS_CJK) {
    const isSaid = names.some((name) => placesOf(flat, name).some((at) => isMeant(at, at + name.length)));
    if (isSaid) add(days);
  }
  const weekdays = weekdaysCjk(flat);
  for (const { day, start, end } of weekdays) {
    const before = flat.slice(0, start).trimEnd();
    const next = ['下', '下个', '下個', '来週の', '来週', '다음 주', '다음주'].some((part) => before.endsWith(part));
    if (isMeant(start, end)) addWeekday(day, next);
  }
  if (weekdays.length === 0 && NEXT_WEEKS_CJK.some((name) => flat.includes(name))) addNextWeek();
  for (const { value, end } of numeralsIn(flat)) {
    const after = flat.slice(end).trimStart();
    if (value !== null && LATER_DAYS_CJK.some((part) => after.startsWith(part))) add(value);
    if (value !== null && LATER_WEEKS_CJK.some((part) => after.startsWith(part))) add(value * 7);
    if (value !== null && LATER_MONTHS_CJK.some((part) => after.startsWith(part))) addMonths(value);
  }
  return out;
}

/** The text has a day word that means another day tomorrow: "tomorrow", "in two weeks", "下周三". "On Friday" does not. */
export function hasRelativeDay(text: string): boolean {
  const words = wordsOf(text);
  const isRelative = words.some((word, at) => {
    const name = plain(word.text);
    if (TODAY.has(name) || DAY_AFTER.has(name) || (TOMORROW.has(name) && !isMorning(words, at))) return true;
    if (NEXT.has(name)) return true;
    const count = hourAt(words, at);
    const unit = wordAt(words, count?.next ?? -1);
    return DAY_UNITS.has(unit) || WEEK_UNITS.has(unit);
  });
  const parts = [...DAYS_CJK.flatMap(([, names]) => names), ...NEXT_WEEKS_CJK, ...LATER_DAYS_CJK, ...LATER_WEEKS_CJK];
  return isRelative || parts.some((part) => text.includes(part));
}

// ---- Words of time -----------------------------------------------------------------------------------------------

const OTHER_TIMES = split(
  'half past quarter halb viertel later earlier später früher früh am pm morning afternoon nachmittag night nacht week ' +
    'weekend wochenende month monat spät plus tard tôt tarde temprano tardi presto cedo later eerder',
);

/** The word says when: a day, a clock time or a number. */
export function isTimeWord(word: string): boolean {
  const name = plain(word);
  const sets = [TODAY, TOMORROW, DAY_AFTER, NEXT, DAY_UNITS, WEEK_UNITS, SHORT_UNITS, CLOCK_AFTER, HALVES, OTHER_TIMES];
  if (sets.some((set) => set.has(name)) || [NUMBERS, WEEKDAYS, SHORT_WEEKDAYS, MONTHS].some((map) => map.has(name))) {
    return true;
  }
  if (NAMED_TIMES.some(({ words }) => words.has(name))) return true;
  return [...WEEKDAYS.keys()].some((day) => day.length >= COMPOUND && name.startsWith(day)) || Number(name) >= 0;
}

const EVERY = split(
  'every each jeden jede jedes jeder chaque tous toutes cada todos todas todo toda ogni tutti elke iedere',
);
const REPEATS = split(
  'daily weekly monthly hourly täglich wöchentlich monatlich stündlich quotidiennement diariamente dagelijks ' +
    'wekelijks maandelijks',
);
const REPEAT_UNITS = split(
  'morning evening night weekday month year hour minute morgen abend monat jahr stunde matin soir mois heure noche mes ' +
    'hora mattina sera mese ora manhã noite mês ochtend avond maand uur hours minutes stunden minuten uren',
);
const REPEATS_CJK = [
  '每天',
  '每日',
  '每周',
  '每週',
  '每星期',
  '每个星期',
  '每月',
  '每个月',
  '每小时',
  '每早',
  '每晚',
  '毎',
];
const REPEATS_KO = ['매일', '매주', '매월', '매달', '매시간'];

/** "Every Friday", "jeden Tag", "每周五": again and again at a time. "Every time" has no time. */
export function saysRepeat(text: string): boolean {
  const words = wordsOf(text);
  const isUnit = (at: number): boolean => {
    if ([DAY_UNITS, WEEK_UNITS, REPEAT_UNITS].some((units) => units.has(wordAt(words, at)))) return true;
    return at < words.length && weekdayAt(words, at) !== null;
  };
  // Between them there can be one word: "every other week", "tous les jours".
  const repeats = words.some(
    (word, at) => REPEATS.has(plain(word.text)) || (EVERY.has(plain(word.text)) && (isUnit(at + 1) || isUnit(at + 2))),
  );
  return repeats || [...REPEATS_CJK, ...REPEATS_KO].some((part) => text.includes(part));
}

// ---- A date in a note --------------------------------------------------------------------------------------------

/** The months that a text names. A small "may" is a verb: "I may come". */
function monthsIn(text: string): number[] {
  return wordsOf(text).flatMap(({ text: word, start, end }) =>
    text.slice(start, end) === 'may' ? [] : (MONTHS.get(plain(word)) ?? []),
  );
}

/**
 * The numbers of `date` that `text` may have: what a note may say of a day that the app worked out itself. For 3 May
 * "May 5" and "March 5" are other days.
 */
export function dateNumbers(date: string, text: string): string[] {
  const { year, month, day } = partsOf(date);
  const found = wordsOf(text).map((word) => Number(word.text));
  const at = found.indexOf(year) + 1;
  // 2027-03-05 and 2027-05-05 have no other numbers.
  const isWhole = at > 0 && found[at] > 0 && found[at + 1] > 0;
  if (isWhole && (found[at] !== month || found[at + 1] !== day)) return [];
  if (!found.includes(day)) return [String(year)];
  const named = monthsIn(text);
  if (named.length === 0) return [year, month, day].map(String);
  return named.every((one) => one === month) ? [year, day].map(String) : [];
}

/** The text without the names and numbers of this date. The places of its other words stay. */
export function withoutDate(text: string, date: string): string {
  const numbers = new Set(dateNumbers(date, text).map(Number));
  const { month } = partsOf(date);
  const isOfDate = (word: Word): boolean => {
    const name = plain(word.text);
    return WEEKDAYS.get(name) === weekdayOf(date) || MONTHS.get(name) === month || numbers.has(Number(name));
  };
  let out = text;
  for (const { start, end } of wordsOf(text).filter((word) => !word.cjk && isOfDate(word))) {
    out = out.slice(0, start) + ' '.repeat(end - start) + out.slice(end);
  }
  return out;
}
