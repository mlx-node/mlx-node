// Adapted from Voxt internal/compose/translate.go (Apache-2.0, see ../../NOTICE).
import { fold, isCjk, isLetter, share } from './characters.js';
import { canonicalLanguage, languageScript } from './language.js';

const HAN = /\p{Script=Han}/u;
const LATIN = /\p{Script=Latin}/u;
const SCRIPTS: Record<string, RegExp> = {
  Hans: HAN,
  Hant: HAN,
  Jpan: /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u,
  Kore: /[\p{Script=Hangul}\p{Script=Han}]/u,
  Latn: LATIN,
  Cyrl: /\p{Script=Cyrillic}/u,
  Arab: /\p{Script=Arabic}/u,
  Hebr: /\p{Script=Hebrew}/u,
  Deva: /\p{Script=Devanagari}/u,
  Thai: /\p{Script=Thai}/u,
  Grek: /\p{Script=Greek}/u,
  Beng: /\p{Script=Bengali}/u,
  Taml: /\p{Script=Tamil}/u,
  Telu: /\p{Script=Telugu}/u,
  Gujr: /\p{Script=Gujarati}/u,
  Guru: /\p{Script=Gurmukhi}/u,
  Knda: /\p{Script=Kannada}/u,
  Mlym: /\p{Script=Malayalam}/u,
  Khmr: /\p{Script=Khmer}/u,
  Laoo: /\p{Script=Lao}/u,
  Mymr: /\p{Script=Myanmar}/u,
  Geor: /\p{Script=Georgian}/u,
  Armn: /\p{Script=Armenian}/u,
  Ethi: /\p{Script=Ethiopic}/u,
  Sinh: /\p{Script=Sinhala}/u,
};

/** The letters that a Japanese or Korean sentence has beside Han characters. */
const KANA_OR_HANGUL: Record<string, RegExp> = {
  Jpan: /[\p{Script=Hiragana}\p{Script=Katakana}]/u,
  Kore: /\p{Script=Hangul}/u,
};
/** Letters that show that a text is not in this language or script, though the script looks the same. */
const NOT_IN: Record<string, string> = {
  uk: 'ыэъё',
  ru: 'іїєґ',
  Hans: '這們個說時會對來為國請還問樣過電話開關見讓給認謝點確議間現應經長動發東車書買賣錢飯氣兩從進邊門聽寫讀學實業產萬種無當網線號單該誰覺歡愛兒媽嗎歲總頭張難處報變結級約視規',
  Hant: '这们个说时会对来为国请还问样过电话开关见让给认谢点确议间现应经长动发东车书买卖钱饭气两从进边门听写读学实业产万种无当网线号单该谁觉欢爱儿妈吗岁总头张难处报变结级约视规',
};
/** A shorter text may be a noun, such as 会議室. */
const HAN_SENTENCE = 5;

// Function words and greetings that tell Latin languages apart. Shared words score for every language that has them.
const COMMON_WORDS = Object.entries({
  en: 'the a an and or but if then else when where why how what who which is are am was were be been do does did have has had will would can could should may might must to of in on at by from with without this that these those i me my we us our you your he she it its they them their good morning goodbye hello hi night evening day week month year time work life world friends people person man woman new old big small long short high low early late right left next last first second best better worse worst nice happy sad easy hard free full sure real great little own same different thank thanks please yes no son comment con non est english',
  fr: 'le la les des de du et ou est sont à au aux ce cette ces bonjour salut bonsoir bonne journée comment ça va merci je tu il elle une un nous vous ils elles pas oui non on a son français jour nuit semaine mois année temps travail vie monde gens homme femme bon nouveau vieux grand petit long court haut bas tôt tard premier dernier meilleur pire beau facile difficile libre plein sûr vrai super même autre',
  es: 'el la los las de del y o es son en con por para una un hola adiós gracias cómo como qué que sí no buenos buenas días noches señor señora yo tú usted nosotros ellos ellas a español día noche semana mes año tiempo trabajo vida mundo gente hombre mujer bueno nuevo viejo grande pequeño largo corto alto bajo temprano tarde primero último mejor peor bonito fácil difícil libre lleno seguro real genial mismo otro',
  de: 'guten tag hallo danke ich du ist nicht und der die das ein eine zu den mit für auf kein keine ja nein bitte morgen abend nacht heute gestern woche monat jahr zeit arbeit leben welt menschen gut neu alt groß klein lang kurz hoch früh spät erste letzte beste besser schlechter schön einfach schwer frei voll sicher echt super gleich anders deutsch',
  it: 'ciao buongiorno come stai il lo la gli le di a da in con su per non sono sei è grazie buon giorno sera notte oggi ieri domani settimana mese anno tempo vita mondo persone buono nuovo vecchio grande piccolo lungo corto alto basso presto tardi primo ultimo meglio peggio bello facile difficile libero pieno sicuro vero stesso diverso italiano',
  pt: 'olá oi obrigado obrigada como você está bom dia de do da em um uma não é para com boa tarde noite hoje ontem amanhã semana mês ano tempo vida mundo pessoas novo velho grande pequeno longo curto alto baixo cedo primeiro último melhor pior bonito fácil difícil livre cheio certo real ótimo mesmo diferente português',
  nl: 'hallo goedemorgen dank je jij de het een van voor met niet is zijn en goed morgen avond nacht vandaag gisteren week maand jaar tijd werk leven wereld mensen nieuw oud groot klein lang kort hoog laag vroeg laat eerste laatste beste beter slechter mooi makkelijk moeilijk vrij vol zeker echt geweldig zelfde anders nederlands',
  tr: 'merhaba günaydın teşekkür nasılsın bir ve bu için de mi mı yok var ben sen gün gece bugün dün yarın hafta ay yıl zaman iş hayat dünya insanlar iyi yeni eski büyük küçük uzun kısa yüksek alçak erken geç sağ sol ilk son en daha kötü güzel kolay zor özgür dolu emin gerçek harika aynı farklı türkçe',
  pl: 'cześć dzień dobry dziękuję jak się jest nie tak do na to za że wieczór noc dziś wczoraj jutro tydzień miesiąc rok czas praca życie świat ludzie nowy stary duży mały długi krótki wysoki niski wcześnie późno pierwszy ostatni najlepszy lepszy gorszy ładny łatwy trudny wolny pełny pewny prawdziwy świetny samy inny polski',
  vi: 'xin chào cảm ơn bạn khỏe không có của cho và là tôi buổi sáng chiều tối ngày hôm qua mai tuần tháng năm thời gian công việc cuộc sống thế giới người tốt mới cũ lớn nhỏ dài ngắn cao thấp sớm muộn đầu cuối nhất xấu đẹp dễ khó tự đầy chắc thật tuyệt cùng khác tiếng việt',
  id: 'halo selamat pagi terima kasih apa kabar saya kamu di dan yang untuk dengan tidak itu ini siang malam hari kemarin besok minggu bulan tahun waktu kerja hidup dunia orang baik baru lama besar kecil panjang pendek tinggi rendah awal akhir pertama terakhir terbaik lebih buruk bagus mudah sulit bebas penuh pasti benar hebat sama berbeda indonesia',
  ms: 'halo selamat pagi terima kasih apa kabar saya kamu di dan yang untuk dengan tidak itu ini siang malam hari kemarin besok minggu bulan tahun waktu kerja hidup dunia orang baik baru lama besar kecil panjang pendek tinggi rendah awal akhir pertama terakhir terbaik lebih buruk bagus mudah sulit bebas penuh pasti benar hebat sama berbeda melayu',
}).map(([code, words]) => ({ code, words: new Set(words.split(' ')) }));

const MAX_NAME_WORDS = 4;

function targetScript(target: string) {
  const script = languageScript(target) ?? '';
  const pattern = SCRIPTS[script];
  return { latin: script === 'Latn', has: pattern && ((ch: string) => pattern.test(ch)), own: KANA_OR_HANGUL[script] };
}

/** Runs of letters, also cut where Latin meets another script. */
function letterTokens(text: string): string[] {
  const tokens: string[] = [];
  let token = '';
  let latin = false;
  for (const ch of text) {
    const letter = isLetter(ch);
    const isLatin = letter && LATIN.test(ch);
    if (token && (!letter || isLatin !== latin)) {
      tokens.push(token.toLowerCase());
      token = '';
    }
    if (letter) token += ch;
    latin = isLatin;
  }
  if (token) tokens.push(token.toLowerCase());
  return tokens;
}

/** The source as whole words in the result: "it" is not in "petit". */
function containsWholeSource(source: string, result: string): boolean {
  const from = letterTokens(source);
  const to = letterTokens(result);
  if (!from.length) return false;
  for (let start = 0; start + from.length <= to.length; start++) {
    if (from.every((token, i) => to[start + i] === token)) return true;
  }
  return false;
}

/** A translation that keeps the original name beside it, such as Doubao (豆包). */
function keptAsGloss(source: string, result: string): boolean {
  return result.includes('(' + source + ')') || result.includes('（' + source + '）');
}

function hasOtherScript(text: string, has: (ch: string) => boolean): boolean {
  for (const ch of text) if (isLetter(ch) && !has(ch)) return true;
  return false;
}

/** A letter that is neither Latin nor of the target's script. */
function hasThirdScript(text: string, has: (ch: string) => boolean): boolean {
  return hasOtherScript(text, (ch) => has(ch) || LATIN.test(ch));
}

/** Whether a translation looks like it was not made, and is worth asking again with the strict rules. */
export function untranslated(source: string, result: string, target: string): boolean {
  const from = fold(source);
  const to = fold(result);
  if (!from || !to) return false;
  const { latin, has, own } = targetScript(target);
  if (!has) return from === to;
  const before = share(source, has);
  const after = share(result, has);
  // Han characters are shared: kana shows that a source is not Chinese, and a sentence without them is not Japanese.
  if (from === to && hasThirdScript(source, has)) return true;
  const wrong = NOT_IN[canonicalLanguage(target) ?? ''] ?? NOT_IN[languageScript(target) ?? ''] ?? '';
  if (from === to && Array.from(from).some((ch) => wrong.includes(ch))) return true;
  if (from === to && own && before.words > HAN_SENTENCE && !Array.from(source).some((ch) => own.test(ch))) return true;
  if (!latin && before.part >= 0.5) return false;
  const foreign = latin || hasOtherScript(source, has);
  if (from === to) return foreign;
  const echo = containsWholeSource(source, result) && !keptAsGloss(source, result);
  if (echo && foreign) return true;
  if (after.words && after.part >= 0.25 && !echo) return false;
  return after.words > 0 && after.part < 0.5 && before.part < 0.5;
}

/** The text without links and mail addresses, which stay as written in every language. */
function withoutLinks(text: string): string {
  let kept = '';
  let run = '';
  const flush = () => {
    if (!run.includes('://') && !run.includes('@')) kept += run;
    run = '';
  };
  for (const ch of text) {
    // Chinese puts no space around a link, so any character outside printable ASCII ends it.
    if (ch > ' ' && ch <= '~') run += ch;
    else {
      flush();
      kept += ch;
    }
  }
  flush();
  return kept;
}

/** Whether a word is common in a Latin language: "Hello" is not a name. */
const isCommon = (token: string) => COMMON_WORDS.some(({ words }) => words.has(token));

const areNames = (tokens: string[]) =>
  tokens.length > 0 &&
  tokens.length <= MAX_NAME_WORDS &&
  tokens.every((token) => LATIN.test(token) && !isCommon(token));

/** Whether more words in a row than a name has are in another script. */
function hasForeignRun(text: string, has: (ch: string) => boolean): boolean {
  let run = 0;
  let inWord = false;
  for (const ch of text) {
    const letter = isLetter(ch);
    if (letter && has(ch)) run = 0;
    else if (letter && (isCjk(ch) || !inWord) && ++run > MAX_NAME_WORDS) return true;
    inWord = letter;
  }
  return false;
}

/** One capitalized name, which stays the same in every language. */
function isLoneName(source: string, tokens: string[]): boolean {
  if (tokens.length !== 1 || isCommon(tokens[0])) return false;
  const first = Array.from(source).find(isLetter) ?? '';
  return LATIN.test(first) && first !== first.toLowerCase();
}

/** Whether the common words of a Latin text fit the language better than any other. */
function readsAs(language: string | undefined, tokens: string[]): boolean {
  const scores = COMMON_WORDS.map(({ code, words }) => ({ code, score: tokens.filter((t) => words.has(t)).length }));
  const own = scores.find(({ code }) => code === language)?.score ?? 0;
  return own > 0 && scores.every(({ code, score }) => code === language || score < own);
}

/**
 * What to make of an answer that still looks untranslated after the strict retry. Only a clear failure loses
 * the answer: nothing in the target's script, or the whole source again.
 */
export function judgeUntranslated(source: string, result: string, target: string): 'fine' | 'doubtful' | 'failed' {
  const tokens = letterTokens(source);
  if (!tokens.length || isLoneName(source, tokens)) return 'fine';
  if (!untranslated(withoutLinks(source), withoutLinks(result), target)) return 'fine';
  const { latin, has } = targetScript(target);
  // A text with foreign names may already be in the target language.
  const own = has ? share(source, has).part : 0;
  if (has && hasOtherScript(source, has) && (latin ? own < 0.5 : own === 0)) {
    // "Visual Studio Code" and "npm install" may be right as they are.
    if (!latin && areNames(tokens)) return 'doubtful';
    // So may "YouTube" for 유튜브, but "Okay" is no name for a sentence.
    const written = areNames(letterTokens(result)) && fold(source).length <= 2 * fold(result).length;
    if (!latin && written) return 'doubtful';
    return share(result, has).part > 0 && !containsWholeSource(source, result) ? 'doubtful' : 'failed';
  }
  if (!latin || !has || hasForeignRun(result, has)) return 'doubtful';
  return readsAs(canonicalLanguage(target), tokens) ? 'fine' : 'doubtful';
}
