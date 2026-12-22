/**
 * How a sentence of the user says that something changed, ended or comes on top, by small word lists in the languages of
 * `intent-words.ts`. A language that is not listed counts as no change, so nothing is lost.
 */

import { negations, wordsOf } from './words.js';

function split(words: string): Set<string> {
  return new Set(words.split(' '));
}

function hasOne(text: string, words: ReadonlySet<string>, parts?: RegExp): boolean {
  return wordsOf(text).some((word) => words.has(word.text)) || parts?.test(text) === true;
}

// ---- Something ended ---------------------------------------------------------------------------------------------

/** What ended: a life, a home, two people together, or another thing. */
export type Ending = 'life' | 'home' | 'bond' | 'thing';

const ENDINGS: ReadonlyArray<{ kind: Ending; words: ReadonlySet<string>; parts: RegExp }> = [
  {
    kind: 'life',
    words: split(
      'died dead gestorben verstorben tot mort morte décédé décédée murió muerto muerta falleció morto morta morreu faleceu ' +
        'overleden dood gestorven',
    ),
    parts: /passed away|去世|过世|過世|亡くな|돌아가/iu,
  },
  {
    kind: 'bond',
    words: split(
      'separated divorced getrennt geschieden séparés divorcé divorcée separado divorciado divorziato gescheiden',
    ),
    parts: /(?:broke|broken|split) up|schluss gemacht|分手|离婚|離婚|別れ|헤어/iu,
  },
  {
    kind: 'home',
    words: split(
      'umgezogen gezogen ausgezogen weggezogen déménagé mudé mudó trasferito trasferita verhuisd mudou mudei',
    ),
    // "She moved to Graz", not "she moved the sofa".
    parts:
      /(?<!\p{L})moved(?=\s+(?:to|out|away|back|in|into|from|house|home|flat|here|there|abroad|again|last|this|yesterday|today)(?!\p{L})|[^\p{L}\p{N}]*$|\s*[,.;!])|搬到|搬家|搬走|引っ越|이사/iu,
  },
  {
    kind: 'thing',
    words: split(
      'moved sold left anymore ended cancelled canceled gone gave retired stopped quit switched verkauft gekündigt beendet ' +
        'abgesagt aufgehört gewechselt vendu quitté arrêté fini annulé vendí vendido dejé terminado cancelado venduto lasciato ' +
        'finito verkocht gestopt vendi parei',
    ),
    parts: /不再|卖了|賣了|辞职|離職|売っ|辞め|팔았|그만/u,
  },
];

export function endingIn(text: string): Ending | null {
  return ENDINGS.find(({ words, parts }) => hasOne(text, words, parts))?.kind ?? null;
}

// ---- Something changed -------------------------------------------------------------------------------------------

const CHANGES = split(
  'instead changed change became turned actually again wrong correct correction fix update stattdessen nunmehr wieder ändere ' +
    'ändern geändert geworden korrigiere falsch changé change corrige correction cambié cambió cambia corrige nuevamente ' +
    'cambiato cambia correggi muda corrija veranderd verander wijzig weer',
);
const CHANGES_CJK =
  /改成|改为|改為|改一下|更正|修改|换了|換了|换工作|換工作|跳槽|変わ|変更|訂正|転職|바뀌|바꿔|수정|이직/u;
/** They say that it is so today. What was before can still be so. */
const NOW = split('now jetzt inzwischen maintenant désormais ahora adesso ormai agora nu voortaan');
const NOW_CJK = /现在|現在|今は|今では|もう|이제|지금은/u;
/** "No, I live in Graz." */
const NO_FIRST =
  /^\s*(?:no|nope|nein|nee|non|não|nao|不对|不對|不是|不|いいえ|いや|아니요|아니오|아니)\s*[,，、]\s*\S/iu;

const NEW = 'new|neue[rsnm]?|nouvel(?:le)?|nouveau|nuev[oa]|nuov[oa]|nov[oa]|nieuwe?';
/** What one has only one of, so a new one takes the place of the old one. */
const ONE =
  'number|address|job|boss|phone|mail|email|name|surname|home|flat|apartment|house|school|company|employer|doctor|dentist|' +
  'girlfriend|boyfriend|partner|landlord|password|nummer|telefonnummer|handynummer|adresse|stelle|arbeit|chef|chefin|wohnung|' +
  'haus|schule|firma|arbeitgeber|arzt|ärztin|zahnarzt|freundin|vermieter|passwort|numéro|travail|poste|patron|patronne|' +
  'appartement|maison|école|entreprise|médecin|dentiste|número|dirección|trabajo|jefe|jefa|piso|casa|escuela|empresa|médico|' +
  'novia|novio|numero|indirizzo|lavoro|capo|scuola|azienda|medico|telefono|endereço|trabalho|emprego|chefe|escola|adres|baan|' +
  'werk|baas|huis|woning|school|bedrijf|dokter|telefoonnummer';
/** "My new address", "un trabajo nuevo". */
const NEW_ONE = new RegExp(
  String.raw`(?<!\p{L})(?:(?:${NEW})\s+(?:\p{L}+\s+)?(?:${ONE})|(?:${ONE})\s+(?:${NEW}))(?!\p{L})`,
  'iu',
);
const NEW_ONE_CJK =
  /新的?(?:号码|號碼|地址|工作|老板|老闆|电话|電話|家|公司)|新しい(?:番号|住所|仕事|上司|電話|家|会社)|새\s?(?:번호|주소|직장|상사|전화|집|회사)/u;

/** "Not … any more": only with a word that says no. */
const MORE = split('longer more mehr plus más più mais meer');

/** Words that say that something comes on top. */
const ADDS = split(
  'also too additionally another second third auch zusätzlich noch zweite zweiten zweiter zweites dritte dritten aussi ' +
    'également deuxième segundo segunda secondo seconda tweede también además anche pure também ook',
);
const ADDS_CJK = /也|还|還|另外|第二|も|도 /u;

/** "Lena is also allergic to eggs". */
export function saysMore(text: string): boolean {
  return hasOne(text, ADDS, ADDS_CJK) && !text.includes('もう');
}

/**
 * `now`: the user only says that it is so today. `no`: they say "no" before it. Another thing of its kind can be so too
 * with both of them.
 */
export type Change = 'changed' | 'now' | 'no';

/**
 * How the user says that something changed: "I moved to Graz". "Lena is allergic to eggs" does not say it, and neither
 * does "Lena is now also allergic to eggs".
 */
export function changeIn(text: string): Change | null {
  if (saysMore(text)) return null;
  const isChanged =
    endingIn(text) !== null ||
    hasOne(text, CHANGES, CHANGES_CJK) ||
    NEW_ONE.test(text) ||
    NEW_ONE_CJK.test(text) ||
    (hasOne(text, MORE) && negations(text) > 0);
  if (isChanged) return 'changed';
  if (hasOne(text, NOW, NOW_CJK)) return 'now';
  return NO_FIRST.test(text) ? 'no' : null;
}
