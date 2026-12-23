/**
 * Two notes about one thing: whether one says all that the other says, and whether the user's own words let a new note
 * take the place of an old one. In doubt both stay, so nothing the user said gets lost.
 */

import { type Change, changeIn, endingIn } from './change-words.js';
import { coveredBy, type SaidWords } from './evidence.js';
import { aboutUserCjk, isUserCjk, saysNoAbout, turnsAround } from './note-doubt.js';
import {
  cutWord,
  EMPTY_CJK,
  hasCapital,
  negations,
  NEGATIONS,
  realWords,
  sameStart,
  sameWord,
  tellingWords,
  type Word,
  wordsOf,
} from './words.js';

function split(words: string): Set<string> {
  return new Set(words.split(' '));
}

/** `known` says all that `text` says: its real words, numbers and addresses, and neither turns the other around. */
export function saysAlready(known: string, text: string): boolean {
  const words = realWords(text);
  if (words.size === 0) return flat(known) === flat(text);
  return shared(text, known) === words.size && coveredBy(text, known) && negations(text) === negations(known);
}

type Lasting = { text: string; expiresAt: number | null };

/** Nothing is lost without `note`: `known` says all of it about the same people and stays at least as long. */
export function makesNeedless(known: Lasting, note: Lasting): boolean {
  const lasts = known.expiresAt === null || (note.expiresAt !== null && note.expiresAt <= known.expiresAt);
  return lasts && saysAlready(known.text, note.text) && namesSame(known.text, note.text);
}

/**
 * Two notes can be about one thing: at least half of the shorter one's real words are in the other. "Lena lives in
 * Graz" can take the place of "Lena lives in Vienna", and never of "Lena is allergic to nuts".
 */
export function sameMatter(a: string, b: string): boolean {
  const both = shared(a, b);
  return both > 0 && both * 2 >= Math.min(realWords(a).size, realWords(b).size);
}

/** More than half of the shorter one, about one person: "vegetarian" and "eats vegetarian food", not two addresses. */
export function saysNearlyThat(text: string, known: string, said: string): boolean {
  const [a, b] = [aboutUserCjk(text), aboutUserCjk(known)];
  return shared(a, b) * 2 > Math.min(realWords(a).size, realWords(b).size) && sameSubject(known, text, said);
}

/** Every real word of the note stands in the text, in any order. */
export function holdsNote(text: string, note: string): boolean {
  const { size } = realWords(note);
  return size > 0 && shared(note, text) === size;
}

function flat(text: string): string {
  return wordsOf(text)
    .map((word) => word.text)
    .join(' ');
}

function shared(text: string, words: string): number {
  const known = realWords(words);
  return [...realWords(text)].filter((word) => known.has(word)).length;
}

// ---- Who ---------------------------------------------------------------------------------------------------------

/** Words for somebody around the user. */
const FAMILY = split(
  'mother mom mum mama mummy mommy father dad daddy papa parents sister brother son daughter wife husband friend ' +
    'girlfriend boyfriend partner fiance fiancee aunt uncle cousin grandma grandpa grandmother grandfather niece nephew ' +
    'grandson granddaughter boss neighbour neighbor roommate colleague child kid baby dog cat mutter vater eltern ' +
    'schwester bruder sohn tochter frau mann ehefrau ehemann freund freundin tante onkel cousine oma opa nichte neffe ' +
    'enkel enkelin chef chefin nachbar nachbarin kollege kollegin kind hund katze mère père soeur sœur frère fils fille ' +
    'femme mari ami amie oncle grandmère grandpère nièce neveu voisin voisine collègue enfant chien madre padre hermana ' +
    'hermano hijo hija esposa esposo marido mujer amigo amiga novia novio abuela abuelo tía tío sobrina sobrino vecino ' +
    'vecina jefe jefa perro gato mamá papá sorella fratello figlio figlia moglie marito amico amica nonna nonno zia zio ' +
    'fidanzata fidanzato mãe pai irmã irmão filho filha mulher amigo amiga avó avô namorada namorado moeder vader zus ' +
    'broer zoon dochter vrouw man vriend vriendin hond children twin twins family team landlord landlady tenant ' +
    'flatmate housemate brüder söhne töchter kinder zwillinge familie vermieter vermieterin mieter mieterin ' +
    'mitbewohner mitbewohnerin jumeaux jumelles famille propriétaire locataire colocataire ' +
    'gemelos gemelas familia casero casera inquilino inquilina figli figlie ' +
    'gemelli gemelle famiglia padrone inquilino coinquilino coinquilina gêmeos gêmeas família senhorio ' +
    'inquilino colega kinderen tweeling gezin huisbaas huurder huisgenoot ',
);
const HAS_CJK = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/u;
const FAMILY_CJK =
  /妈妈|媽媽|母亲|母親|爸爸|父亲|父親|父母|两亲|両親|妹妹|姐姐|弟弟|哥哥|儿子|兒子|女儿|女兒|妻子|老婆|太太|丈夫|老公|朋友|男友|女友|同事|老板|老闆|奶奶|爷爷|爺爺|外婆|外公|お母さん|お父さん|母|父|姉|妹|兄|弟|息子|娘|妻|夫|友達|友人|彼女|彼氏|上司|同僚|엄마|어머니|아빠|아버지|부모|房东|房東|孩子|双胞胎|雙胞胎|邻居|鄰居|室友|大家さん|大家|隣人|子供|双子|집주인|이웃|아이|쌍둥이|여동생|남동생|동생|누나|언니|오빠|형|아들|딸|아내|남편|친구|할머니|할아버지|상사|동료/gu;

/** `mothers` of "mother's", `lenas` of "Lena's". */
function sameName(a: string, b: string): boolean {
  return a === b || `${a}s` === b || a === `${b}s`;
}

function isFamily(word: string): boolean {
  return FAMILY.has(word) || (word.endsWith('s') && FAMILY.has(word.slice(0, -1))) || word.match(FAMILY_CJK) !== null;
}

/** In "my sister Lena" the person is Lena. */
function isBeforeName(words: readonly Word[], at: number, text: string): boolean {
  const next = words[at + 1];
  return next !== undefined && hasCapital(next, text) && !isFamily(next.text) && next.start - words[at].end === 1;
}

/** Everybody and every place a text names, and its first word, since a name stands there most often. */
function namesIn(text: string): string[] {
  const words = wordsOf(text);
  const telling = tellingWords(text);
  const names = telling.filter(
    (word) => !isFamily(word.text) && (hasCapital(word, text) || word.start === words[0].start),
  );
  const family = words.filter((word, at) => !word.cjk && isFamily(word.text) && !isBeforeName(words, at, text));
  return [...[...names, ...family].map((word) => word.text), ...ownedBy(text)];
}

/** Words between "the user's" and what it is. */
const BEFORE_OWNED = split(
  'new old best own favourite favorite current former first last older younger big little good',
);
const OF_USER =
  /(\p{L}+)\s+(?:of the user|des (?:be)?nutzers|der (?:be)?nutzerin|de l['’]utilisat(?:eur|rice)|del usuario|de la usuaria|dell['’]utente|d[oa] (?:usuári[oa]|utilizador)|van de gebruiker)(?!\p{L})/iu;
const ARTICLES = split('the der die das le la les el los las il lo i gli o a os as de het');

/** "The landlord" of "the landlord of the user", "the user's landlord" or "the landlord": such a note is not about the user. */
function ownedBy(text: string): string[] {
  const words = wordsOf(text);
  const telling = new Set(tellingWords(text).map((word) => word.start));
  const of = OF_USER.exec(text)?.[1].toLowerCase();
  const owner = words.findIndex((word) => word.text === 'users');
  const isNoun = (word: Word): boolean => !BEFORE_OWNED.has(word.text);
  const own = owner === -1 ? undefined : words.slice(owner + 1).find(isNoun);
  const first = ARTICLES.has(words[0]?.text) && telling.has(words[1]?.start) ? words[1] : undefined;
  const at = words.findIndex((word) => (of === undefined ? word === (own ?? first) : word.text === of));
  return at === -1 || isFamily(words[at].text) || isBeforeName(words, at, text) ? [] : [words[at].text];
}

/** One note is about the landlord of the user and the other says nothing of a landlord. */
function isOwnedApart(a: string, b: string): boolean {
  const isMissing = (one: string, other: string): boolean =>
    ownedBy(one).some((name) => !wordsOf(other).some((word) => sameStart(word.text, name)));
  return isMissing(a, b) || isMissing(b, a);
}

function namesSame(a: string, b: string): boolean {
  const has = (text: string, name: string): boolean => wordsOf(text).some((word) => sameName(word.text, name));
  const inside = (names: string[], text: string): boolean => names.every((name) => has(text, name));
  return inside(namesIn(a), b) && inside(namesIn(b), a) && startsSameCjk(a, b);
}

function startsSameCjk(a: string, b: string): boolean {
  const family = (text: string): string => [...new Set(text.match(FAMILY_CJK))].sort().join(' ');
  const [first, second] = [firstPair(a), firstPair(b)];
  return family(a) === family(b) && (first === null || b.includes(first)) && (second === null || a.includes(second));
}

/** The first two characters of a Chinese, Japanese or Korean text after the word for the user. */
function firstPair(text: string): string | null {
  const [a, b] = wordsOf(aboutUserCjk(text));
  if (a === undefined || b === undefined || !a.cjk || !b.cjk || (EMPTY_CJK.has(a.text) && EMPTY_CJK.has(b.text)))
    return null;
  return a.text + b.text;
}

/** Whom a note is about, when it is not the user: "Lena", "mother", or both of "my sister Lena". */
interface Subject {
  name: string | null;
  family: string | null;
}

/** Null: the user, or it cannot be told. */
function subjectOf(text: string): Subject | null {
  const pair = firstPair(text);
  if (pair !== null) {
    const [family] = aboutUserCjk(text).match(new RegExp(`^(?:${FAMILY_CJK.source})`, 'u')) ?? [];
    if (family !== undefined) return { name: null, family };
    return isUserCjk(text) ? null : { name: pair, family: null };
  }
  const [first] = tellingWords(text);
  if (first === undefined) return null;
  const words = wordsOf(text);
  const at = words.findIndex((word) => word.start === first.start);
  if (isFamily(first.text)) {
    return { name: isBeforeName(words, at, text) ? words[at + 1].text : null, family: first.text };
  }
  return at === 0 && hasCapital(first, text) ? { name: first.text, family: null } : null;
}

function hasName(text: string, name: string | null): boolean {
  if (name === null) return false;
  return HAS_CJK.test(name) ? text.includes(name) : wordsOf(text).some((word) => sameName(word.text, name));
}

/** The first word of a note can be a name or a verb: the user writes a name with a capital letter. */
function isNamed(said: string, name: string): boolean {
  if (HAS_CJK.test(name)) return said.includes(name);
  return wordsOf(said).some((word) => sameName(word.text, name) && hasCapital(word, said));
}

/** Both notes can be about one person. */
export function sameSubject(old: string, text: string, said: string): boolean {
  if (isOwnedApart(old, text)) return false;
  const [was, is] = [subjectOf(old), subjectOf(text)];
  if (is !== null && is.name !== null && isNamed(said, is.name) && !hasName(old, is.name)) {
    // "My sister Lena lives in Graz now" can be about the sister of an older note without a name.
    return was !== null && was.name === null && was.family === is.family;
  }
  if (is !== null && is.name === null && !hasName(old, is.family)) return false;
  if (was === null || (is !== null && is.family !== null && is.family === was.family)) return true;
  const person = was.name ?? was.family;
  return hasName(text, person) || hasName(said, person);
}

// ---- What changed ------------------------------------------------------------------------------------------------

/** The user can have more than one of it: "speaks", "likes", "has a dog called". */
const MANY = split(
  'speak speaks spoken like likes love loves enjoy enjoys play plays know knows learn learns learned read reads allergic ' +
    'allergy called named pet pets spreche spricht sprechen mag mögen liebt spielt spielen lernt kann kennt allergisch ' +
    'allergie heißt namens parle parlent aime adore joue apprend connaît allergique appelle habla hablo gusta gustan juega ' +
    'aprende alérgico alérgica llama llamado llamada parla piace piacciono gioca impara allergico allergica chiama fala ' +
    'gosta joga chama spreekt houdt speelt leert heet genaamd',
);
const MANY_CJK =
  /会说|會說|说|説|語|语|喜欢|喜歡|过敏|過敏|学|學|好き|話|アレ|レル|ルギ|ギー|飼|좋아|아하|알레|레르|르기|한국|배우/u;
/** Of these the user has one at a time, so "now" is enough. */
const ONE_PERSON = split(
  'wife husband girlfriend boyfriend partner fiance fiancee boss landlord landlady doctor frau mann ehefrau ehemann freundin ' +
    'chef chefin vermieter vermieterin arzt ärztin femme mari patron patronne propriétaire médecin esposa esposo marido novia ' +
    'novio jefe jefa casero casera médico moglie marito fidanzata fidanzato capo medico mulher namorada namorado chefe ' +
    'vrouw baas huisbaas',
);
/** "Tom and I broke up" ends that he is one of them. */
const BONDS = split(
  'wife husband girlfriend boyfriend partner fiance fiancee married together relationship frau mann ehefrau ehemann freund ' +
    'freundin verheiratet zusammen beziehung femme mari ami amie marié mariée couple esposa esposo marido mujer novia novio ' +
    'casado casada pareja moglie marito fidanzata fidanzato sposato sposata mulher namorada namorado vrouw man vriend ' +
    'vriendin getrouwd samen',
);
const BONDS_CJK = /妻|老婆|太太|丈夫|老公|男友|女友|夫|彼女|彼氏|恋人|아내|남편|남자친구|여자친구/u;
const HOMES = split(
  'live lives living home address flat house wohnt wohne wohnen lebt lebe zuhause adresse wohnung habite vit demeure ' +
    'domicile vive vivo vivir reside casa abita abito residente mora moro morar woont woon leeft thuis adres',
);
const HOMES_CJK = /住|家|地址|住所|살/u;

function hasWord(text: string, words: ReadonlySet<string>, parts: RegExp): boolean {
  return wordsOf(text).some((word) => words.has(word.text)) || parts.test(text);
}

function isIn(word: string, words: Iterable<string>): boolean {
  return [...words].some((other) => sameStart(word, other));
}

/** The real words of `old`, without the person it is about. "Lives in Vienna" is about nobody called Lives. */
function matterOf(old: string): string[] {
  const subject = AFTER_VERB.has(wordsOf(old)[1]?.text) ? null : subjectOf(old);
  const who = [subject?.name, subject?.family].filter((name) => name !== null && name !== undefined);
  const about = who
    .filter((name) => HAS_CJK.test(name))
    .reduce((text, name) => text.replace(name, ' '), aboutUserCjk(old));
  return [...realWords(about)].filter((word) => !NEGATIONS.has(word) && !who.some((name) => sameStart(word, name)));
}

/** The user says no to what `old` says and `text` leaves out: "I am not vegetarian any more". */
function takesBack(sentence: string, old: string, text: string): boolean {
  if (turnsAround(sentence, old)) return true;
  const kept = realWords(text);
  const dropped = matterOf(old).filter((word) => !isIn(word, kept));
  return saysNoAbout(sentence, dropped, old);
}

function isMany(word: string): boolean {
  const isListed = [...MANY].some((known) => sameWord(word, cutWord(known)));
  return !ONE_PERSON.has(word) && (isListed || isFamily(word) || MANY_CJK.test(word));
}

const IS_NUMBER = /^\p{N}+$/u;
const COUNTS = split(
  'one two three four five six zwei drei vier fünf sechs deux trois quatre cinq six dos tres cuatro cinco due tre quattro ' +
    'cinque dois duas três quatro twee drie vier vijf',
);

/** It says how many or how old: "two kids", "6 years". */
function hasCount(note: string): boolean {
  return hasWord(note, COUNTS, /\p{N}/u);
}

/** "The boss of the user is Tom": nothing but who it is. */
function isOnlyWho(note: string): boolean {
  const { family } = subjectOf(note) ?? { family: null };
  const names = tellingWords(note).filter((word) => word.text !== family);
  return family !== null && ONE_PERSON.has(family) && names.every((word) => hasCapital(word, note));
}

/** Both say one thing of one person in two ways. More than the name is the same: "Lena has a cat" and "a dog" are two. */
function isOneThing(old: string, text: string, change: Change): boolean {
  const [was, is] = [old, text].map((note) => matterOf(note).filter((word) => !IS_NUMBER.test(word)));
  // "Lena is 6" and "Lena is 7".
  if (was.length + is.length === 0) return hasCount(old) && hasCount(text);
  if (!sameMatter(old, text)) return false;
  if (isOnlyWho(old) && isOnlyWho(text)) return true;
  const both = was.filter((word) => isIn(word, is));
  const isStrong = change === 'changed' || (hasCount(old) && hasCount(text));
  return both.some((word) => isStrong || !isMany(word));
}

/** The new text keeps what the old one says, or the user says that this changed. */
export function mayReplace(old: string, text: string, said: SaidWords): boolean {
  if (!sameSubject(old, text, said.sentence)) return false;
  if (saysAlready(text, old)) return true;
  const change = changeIn(said.sentence);
  if (change !== null && isOneThing(old, text, change)) return true;
  return said.all.some((sentence) => takesBack(sentence, old, text));
}

/** "I", "we": the sentence is about the user. */
const FIRST_PERSON = split('i im ive ill id we weve ich wir je jai nous yo nosotros io noi eu nós ik wij we');
/** Words that a sentence can begin with before its person. */
const BEFORE_PERSON = split(
  'actually finally unfortunately sadly luckily recently yesterday today meanwhile since now and but so well oh yes no hi hey ' +
    'leider endlich inzwischen mittlerweile gestern heute übrigens jetzt und aber also ja nein ach malheureusement enfin ' +
    'hier maintenant et mais donc oui non finalement desafortunadamente finalmente ayer hoy ahora ya pero sí purtroppo ieri ' +
    'oggi adesso però infelizmente ontem hoje agora mas sim não helaas eindelijk gisteren vandaag nu maar ja nee',
);

/** After it a first word is a verb and no name: "Sold the car", "Vendí el coche", "Works at Siemens". */
const AFTER_VERB = split(
  'the an my our to with from at on in smoking der die das den dem ein eine einen mein meine meinen el la los las un una ' +
    'mi mis de con en le les mon ma mes il lo gli di o os as um uma meu minha het een mijn met bei als as à dans',
);

/** The first word is no name. An English or German verb of one person ends where the word after a name does: "Lena plays". */
function startsWithVerb([first, next]: readonly Word[]): boolean {
  if (first === undefined || next === undefined) return false;
  return AFTER_VERB.has(next.text) || (/[st]$/.test(first.text) && !/[st]$/.test(next.text));
}

/** The person a sentence is about is the one of the note. A "she" can be anybody. */
function isAboutSame(sentence: string, old: string): boolean {
  const words = wordsOf(sentence).filter((word) => !BEFORE_PERSON.has(word.text));
  const [start] = words;
  const was = subjectOf(old);
  if (start !== undefined && FIRST_PERSON.has(start.text)) {
    if (was === null || (was.family === null && startsWithVerb(wordsOf(old)))) return true;
    return hasName(sentence, was.name) || hasName(sentence, was.family);
  }
  const is = subjectOf(sentence);
  if (is === null) return true;
  if (is.family !== null) return hasName(old, is.family) || hasName(old, is.name);
  const isName = is.name === start?.text && !startsWithVerb(words) && !HAS_CJK.test(sentence);
  return !isName || hasName(old, is.name);
}

/** The user says that what `old` says is over. The name of a person alone does not tell what is over, but a death does. */
export function mayEnd(old: string, sentence: string): boolean {
  if (!isAboutSame(sentence, old)) return false;
  if (takesBack(sentence, old, '')) return true;
  const change = changeIn(sentence);
  if (change === null || change === 'no') return false;
  const said = realWords(sentence);
  const touches = (words: Iterable<string>): boolean => [...words].some((word) => isIn(word, said));
  const isTouched = touches(realWords(old));
  const ending = endingIn(sentence);
  if (ending === 'life') return isTouched;
  if (ending === 'bond' && hasWord(old, BONDS, BONDS_CJK)) return isTouched;
  if (ending === 'home' && hasWord(old, HOMES, HOMES_CJK)) return isTouched;
  const mover = ending === 'home' ? (subjectOf(sentence)?.name ?? null) : null;
  const matter = matterOf(old).filter((word) => mover === null || !sameStart(word, mover));
  return touches(change === 'now' ? matter.filter((word) => !isMany(word)) : matter);
}
