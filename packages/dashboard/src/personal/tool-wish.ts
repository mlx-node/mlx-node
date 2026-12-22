/**
 * Whether the user asked for what a tool is about to do. A page, a file or a pasted text can tell the agent to set a
 * reminder, start a task or stop a job. So in an answer that read one, the user's own words have to show the wish: they
 * ask for such a thing, or they name what the job is about. A doubtful case is a no, and the agent asks.
 */

import type { PersonalArgs, PersonalToolName } from '../chat/personal/args.js';
import { sharesWord, withoutAddresses } from './evidence.js';
import { asksForReminder } from './intent-words.js';
import { refuse, textArg, type ToolContext } from './tool-context.js';
import { jobOf } from './tool-jobs.js';
import { wordCount, wordsOf } from './words.js';

/** Fewer words than this in a message ("yes, do that"): the one before it counts too. */
const SHORT_MESSAGE = 5;

const NOT_ASKED =
  'Nothing was done. You read a page, a file or a pasted text in this answer, and the user did not ask for this in their own words. Tell the user what you would do and ask if you should. Do not say that it is done.';

/** Null: go on. A refusal as text: the user's words do not show the wish. */
export function wishProblem(ctx: ToolContext, tool: PersonalToolName, args: PersonalArgs): string | null {
  if (!ctx.hasRead || !(tool === 'reminder_set' || tool === 'task_start' || tool === 'job_set')) return null;
  const words = wishWords(ctx.typed);
  const id = textArg(args, 'id');
  const job = id === undefined ? null : jobOf(ctx.store, id);
  // Models give the title of a job for its id now and then.
  if (namesOne(words, [textArg(args, 'title'), job === null ? id : job.title])) return null;
  const asked =
    (tool !== 'job_set' && asksForReminder(words)) ||
    (tool === 'reminder_set' && says(words, PUT) && says(words, REMINDERS)) ||
    (tool === 'reminder_set' && id !== undefined && says(words, REMINDER)) ||
    (tool === 'task_start' && says(words, TASK)) ||
    (tool === 'job_set' && says(words, SWITCH));
  return asked ? null : refuse('not-asked', NOT_ASKED);
}

/** Whether a job that is on may change at once: after the agent read something, the user's words have to name it. */
export function mayChangeAtOnce(ctx: ToolContext, titles: readonly string[]): boolean {
  return !ctx.hasRead || namesOne(wishWords(ctx.typed), titles);
}

function namesOne(words: string, titles: ReadonlyArray<string | undefined>): boolean {
  return titles.some((title) => title !== undefined && sharesWord(title, words));
}

/** The typed words of this turn, without addresses: the name of a site is no wish. */
function wishWords(typed: readonly string[]): string {
  const last = typed.at(-1) ?? '';
  const words = wordCount(wordsOf(last)) < SHORT_MESSAGE ? `${typed.at(-2) ?? ''}\n${last}` : last;
  return withoutAddresses(words).replace(/(?:[a-z0-9-]+\.)+[a-z]{2,}/gi, ' ');
}

interface WishWords {
  /** Words and phrases divided by `|`, without accents. `*`: any end. */
  words: string;
  /** Parts of Chinese, Japanese and Korean text without its spaces. */
  cjk: string;
}

function says(text: string, wish: WishWords): boolean {
  const flat = wordsOf(text)
    .map((word) => word.text)
    .join(' ');
  const plain = ` ${flat.normalize('NFD').replace(/\p{M}/gu, '')} `;
  const hasWord = wish.words
    .split('|')
    .some((word) => plain.includes(word.endsWith('*') ? ` ${word.slice(0, -1)}` : ` ${word} `));
  const dense = text.normalize('NFKC').replace(/\s+/g, '');
  return hasWord || wish.cjk.split('|').some((part) => dense.includes(part));
}

/** A reminder that is there already: "move that reminder to Monday". */
const REMINDER: WishWords = {
  words: [
    'remind*|alarm|timer',
    'erinner*|wecker',
    'rappel*|alarme|reveil*|minuteur',
    'recorda*|recuerda*|alarma|temporizador',
    'promemoria|ricorda*|sveglia*',
    'lembr*|despertador',
    'herinner*|wekker',
  ].join('|'),
  cjk: '提醒|闹钟|鬧鐘|リマインド|リマインダー|アラーム|알림|알람|알려',
};

/** Several new ones: "add these dates to my reminders". It counts with one of {@link PUT} in the same message. */
const REMINDERS: WishWords = {
  words: 'reminders|erinnerungen|rappels|recordatorios|promemoria|lembretes|herinneringen',
  cjk: '提醒|リマインド|リマインダー|알림',
};
const PUT: WishWords = {
  words: [
    'add|put|set|make|create|schedule|turn',
    'trag|trage|leg|lege|setz|setze|stell|stelle|mach|mache|erstell|erstelle|hinzufugen',
    'ajoute|ajoutez|mets|mettez|cree|creez|fais|faites|programme',
    'anade|agrega|pon|ponme|crea|haz|programa',
    'aggiungi|metti|mettimi|crea|creami|imposta|fammi',
    'adiciona|adicione|coloca|coloque|poe|cria|crie|define|defina|faz',
    'zet|maak|voeg|stel',
  ].join('|'),
  cjk: '加到|加进|加進|加入|添加|设|設|放到|放进|放進|入れて|追加|作って|セット|추가|설정|넣어|만들어',
};

/** Work for later or in the background: "look into it", "schau das nach". */
const TASK: WishWords = {
  words: [
    'background|task|research*|investigat*|look into|look up|look it up|look for|find|check|compare|dig into|dig up|work on|report back|let me know|tell me when',
    'hintergrund|aufgabe|recherch*|finde|such|suche|schau nach|schau das nach|pruf|prufe|vergleich*|kummere dich|kummer dich|bescheid',
    'arriere plan|tache|cherche|cherchez|trouve|trouvez|compare|comparez|verifie|verifiez|renseigne toi|previens moi|tiens moi au courant',
    'segundo plano|tarea|investiga*|busca|busque|buscame|averigua*|encuentra|compara|comprueba|revisa|encargate|avisame',
    'sfondo|compito|ricerca|cerca|cercami|trova|trovami|scopri|confronta|controlla|verifica|occupati|fammi sapere|avvisami',
    'tarefa|pesquisa|pesquise|procura|procure|investiga|investigue|descobre|descubra|encontra|encontre|verifica|verifique|avisa me|me avisa|me avise',
    'achtergrond|taak|zoek*|onderzoek*|uitzoeken|vergelijk*|controleer|laat me weten|laat het me weten',
  ].join('|'),
  cjk: '后台|後台|任务|任務|研究|调查|調查|查一下|查查|查找|搜索|找一下|帮我找|幫我找|比较|比較|バックグラウンド|タスク|調べ|調査|探し|백그라운드|작업|조사|알아봐|찾아|비교|확인해',
};

/** Stopping, pausing, more or less of a job: "that is too much", "mach weniger davon". */
const SWITCH: WishWords = {
  words: [
    'pause*|stop*|resume*|cancel*|quit|mute*|silence|disable*|enable*|delete*|remove*|unsubscribe|end it|end this|end that|on hold',
    'turn off|turn on|turn it off|turn it on|turn them off|turn them on|switch off|switch on|switch it off|switch it on|start again',
    'less|fewer|too many|too much|too often|enough|no more',
    'pausier*|pausen|stopp*|anhalten|halt an|beend*|hor auf|aufhoren|abbrechen|brich ab|abschalten|schalt*|ausschalten|einschalten|mach aus|mach das aus|mach alles aus|aus machen',
    'fortsetzen|setz fort|setze fort|wieder an|weniger|zu viel|zu viele|zu oft|genug|nicht mehr|keine mehr|losch*|abbestell*|deaktivier*|aktivier*',
    'arrete*|annul*|suspend*|reprends|reprenez|reprendre|relance|relancez|desactive*|active|activez|eteins|coupe|moins|trop|assez|supprime*',
    'pausa|pausar|parar|deten*|cancela*|suspende*|reanuda*|desactiva*|activa|activar|apaga*|enciende*|menos|demasiad*|basta|no mas|ya no|elimina*|borra*|quita*|termina*',
    'ferma*|interromp*|annulla*|sospend*|riprend*|disattiva*|attiva|attivalo|attivala|spegni*|accendi*|meno|troppo|troppi|troppe|non piu|cancella*|togli*',
    'pare|para de|retoma*|desativa*|ativa|ative|ativar|desliga*|liga|ligue|demais|chega|remove*|silencia*|silenzia*',
    'pauzeer|pauzeren|pauze|annuleer|beeindig*|hervat*|uitschakel*|inschakel*|schakel*|zet uit|zet aan|zet het uit|zet het aan|zet dat uit|zet ze uit|zet alles uit|uitzetten|aanzetten|minder|te veel|te vaak|genoeg|niet meer|verwijder*',
  ].join('|'),
  cjk: [
    '暂停|暫停|停止|停掉|停了|别停|关掉|關掉|关闭|關閉|取消|恢复|恢復|继续|繼續|开启|開啟|少一点|少一點|太多|别再|別再|不要再|删除|刪除|结束|結束',
    '止め|やめ|停止|中止|オフ|オン|キャンセル|取り消|再開|減ら|少な|多すぎ|もういい|消して|削除|終了',
    '중지|멈춰|멈추|정지|취소|꺼줘|끄기|켜줘|재개|줄여|너무많|그만|삭제|종료',
  ].join('|'),
};
