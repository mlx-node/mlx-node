/** The app's own sample text and answers (LegatoKit/PreviewWritingEngine.swift). No model runs on the site. */
export interface Change {
  was: string;
  now: string;
}

export type Piece = string | Change;

/** The text with its mistakes, as Check shows it. */
export const PIECES: Piece[] = [
  'Hi Sam, I ',
  { was: 'have went', now: 'went' },
  ' to the store yesterday but they ',
  { was: 'was', now: 'were' },
  ' closed. Can you send me ',
  { was: 'there', now: 'their' },
  ' address so I can try again ',
  { was: 'tomorow', now: 'tomorrow' },
  '? Thanks for ',
  { was: "you're", now: 'your' },
  ' help!',
];

export const REASONS = [
  '“Yesterday” needs the simple past. “They” takes “were”.',
  '“Their” says whose address it is. “Tomorrow” has two r.',
  '“Your” says whose help it is.',
];

export const TEXT = PIECES.map((piece) => (typeof piece === 'string' ? piece : piece.was)).join('');
export const FIXED = PIECES.map((piece) => (typeof piece === 'string' ? piece : piece.now)).join('');

export const SHORT = "Hi Sam, the store was closed yesterday. Can you send me the address? I'll try tomorrow.";
export const SOUNDS = 'Friendly and a little rushed. The question is clear, and the thanks at the end sounds warm.';
export const EXPLAINED =
  'Somebody went to a store and found it closed. They ask Sam for its address, because they want to go again tomorrow. “There” is a slip for “their”: the address of the store.';

export interface Translation {
  language: string;
  tag: string;
  text: string;
}

export const TRANSLATIONS: Translation[] = [
  {
    language: 'Japanese',
    tag: 'ja',
    text: 'こんにちは、Samさん。昨日お店に行ったのですが、閉まっていました。明日また行きたいので、住所を送ってもらえますか。よろしくお願いします。',
  },
  {
    language: 'Chinese (Simplified)',
    tag: 'zh-Hans',
    text: '你好 Sam，我昨天去了那家店，可是已经关门了。你能把他们的地址发给我吗？我明天再去一次。谢谢你的帮助！',
  },
  {
    language: 'French',
    tag: 'fr',
    text: "Salut Sam, je suis allé au magasin hier, mais il était fermé. Tu peux m'envoyer l'adresse pour que je réessaie demain ? Merci pour ton aide !",
  },
  {
    language: 'German',
    tag: 'de',
    text: 'Hallo Sam, ich war gestern beim Laden, aber er war geschlossen. Kannst du mir die Adresse schicken, damit ich es morgen noch einmal versuchen kann? Danke für deine Hilfe!',
  },
  {
    language: 'Spanish',
    tag: 'es',
    text: 'Hola, Sam: ayer fui a la tienda, pero estaba cerrada. ¿Me puedes mandar la dirección para volver a intentarlo mañana? ¡Gracias por tu ayuda!',
  },
  {
    language: 'Korean',
    tag: 'ko',
    text: '안녕하세요 Sam, 어제 가게에 갔는데 문이 닫혀 있었어요. 내일 다시 가 보려고 하는데 주소를 보내 주실 수 있나요? 도와주셔서 감사합니다!',
  },
  {
    language: 'Arabic',
    tag: 'ar',
    text: 'مرحبًا سام، ذهبت إلى المتجر أمس لكنه كان مغلقًا. هل يمكنك إرسال العنوان لأحاول مرة أخرى غدًا؟ شكرًا على مساعدتك!',
  },
  {
    language: 'Hindi',
    tag: 'hi',
    text: 'नमस्ते Sam, मैं कल दुकान गया था, लेकिन वह बंद थी। क्या आप मुझे पता भेज सकते हैं ताकि मैं कल फिर कोशिश कर सकूँ? मदद के लिए धन्यवाद!',
  },
];

export const LOCAL = 'Qwen4-35B-A3B, this Mac';
