/**
 * Whether a typed message asks to remember or to forget something or asks for a job, by small word lists. The answers
 * are for two rows of the app ("Nothing was set"), one switch (Learn from what I type, off) and a few guards, so
 * a doubtful sentence is a no: talk about remembering, a question about a reminder and a "do not remind me" are none.
 * Languages: English, German, French, Spanish, Italian, Portuguese, Dutch, Chinese, Japanese and Korean.
 */

import { isCjk } from './json-text.js';
import { saysRepeat } from './said-time.js';
import { NEGATIONS, plain, sentencesOf, wordsOf } from './words.js';

/** The user asks to keep something in mind: "remember that I am vegetarian", "ab jetzt immer auf Deutsch". */
export function asksToRemember(text: string): boolean {
  return asks(text, REMEMBER, REMEMBER_CJK, { strict: true });
}

/** The user asks not to keep what they tell: "don't save this", "merk dir das nicht". */
export function asksNotToRemember(text: string): boolean {
  return asks(text, KEEP_OUT, KEEP_OUT_CJK, { strict: true, open: true });
}

/** The user asks to be told something at a time: "remind me at 5", "stell mir eine Erinnerung für morgen". */
export function asksForReminder(text: string): boolean {
  return asks(text, REMIND, REMIND_CJK, {});
}

/** The user asks for work that goes on without them: "read these pages in the background". */
export function asksForTask(text: string): boolean {
  return asks(text, TASK, TASK_CJK, { open: true });
}

/**
 * The user asks for something that the app does as a job: a reminder, a task, "every Friday send me the news" or "tell
 * me when it changes".
 */
export function asksForJob(text: string): boolean {
  if (asksForReminder(text) || asksForTask(text) || asks(text, WATCH, WATCH_CJK, { open: true })) return true;
  return sentencesOf(text).some((part) => saysRepeat(part.text) && asks(part.text, SEND, SEND_CJK, { open: true }));
}

/** The user asks to forget something: "forget that I live in Graz", "lösch die Notiz". */
export function asksToForget(text: string): boolean {
  return asks(text, FORGET, FORGET_CJK, { strict: true, open: true });
}

/** The user asks to forget more than one thing at once: "delete all my notes", "vergiss alles über Lena". */
export function asksToForgetAll(text: string): boolean {
  const sentences = sentencesOf(text).map((sentence) => sentence.text);
  return sentences.some((sentence, i) => {
    if (!asksToForget(sentence)) return false;
    if (saysAll(sentence)) return true;
    // "Delete my notes. All of them." But not "Forget the car. Tell me all about Rome."
    const next = sentences[i + 1] ?? '';
    return ALL_WORDS.has(wordsOf(next)[0]?.text) && !/[?？]\s*$/.test(next);
  });
}

/** "Everything", "alle", "全部". */
export function saysAll(sentence: string): boolean {
  return wordsOf(sentence).some((word) => ALL_WORDS.has(word.text)) || ALL_CJK.test(sentence);
}

interface Phrases {
  /**
   * Phrases divided by `|`. `^`: it starts its clause. `$`: it ends it. `…`: any words between. No accents and no
   * apostrophes, as {@link plain} writes the message.
   */
  say: string;
  /** A word right before the phrase that makes it talk and no request: "I remember that". */
  notAfter?: string;
  /** A word right after it that does: "tell me when you are not sure" is how the user wants it done. */
  notBefore?: string;
}

const REMEMBER: Phrases[] = [
  // English
  {
    say:
      '^remember that|^remember this|^remember it|^remember i|^remember im|^remember ill|^remember my|^remember our|^remember to|^remember$|' +
      '^remember not|^remember never|^remember … is|^remember … has|^remember … hates|^remember … likes|^remember … loves|' +
      '^remember … lives|^remember … works|^remember … needs|^remember … wants|^remember … cant|^remember … doesnt|' +
      '^always remember|you remember that|you remember this|you remember my|you remember i|you remember im|from now on',
    notAfter: 'do did if when',
  },
  {
    say:
      'keep in mind|keep this in mind|keep that in mind|bear in mind|make a note|take a note|make a mental note|save a note|' +
      'add a note|^note that|note this down|note it down|note it$|write this down|write that down|write it down|^write down that|memorize|memorise|^save this|^save that|' +
      'you save that i|you save that my|you note that|dont forget that|^dont forget$|dont forget i|dont forget im|' +
      'dont forget my',
    notAfter: 'ill i will we you they to',
  },
  // German
  {
    say:
      'merk dir|merke dir|merken sie sich|merkst du dir|du dir … merken|sie sich … merken|du dir … merkst|' +
      'vergiss nicht dass|^vergiss nicht$|vergiss bitte nicht dass|^vergiss bitte nicht$|notier dir|notiere dir|schreib dir auf|schreib dir das auf|speicher dir|' +
      'speichere dir|^speicher dass|^speicher$|^speichere dass|^speichere$|^speichern sie dass|denk dran|denk daran|denke daran|' +
      'denken sie daran dass|^merken$|bitte merken$|behalte im kopf|behalte das im kopf|ab jetzt|ab sofort|von jetzt an|von nun an|bitte in zukunft',
    notAfter: 'ich wir',
  },
  // French
  {
    say:
      'retiens que|retenez que|retiens bien|souviens toi que|souvenez vous que|souviens toi de mon|souviens toi de ma|' +
      'noublie pas que|noubliez pas que|^retiens$|^retenez$|note que|notez que|^note bien|^memorise|enregistre que|garde en tete|gardez en tete|' +
      'garde a lesprit|gardez a lesprit|tu retenir|vous retenir|tu te souvenir que|tu noter que|vous noter que|' +
      'a partir de maintenant|desormais',
    notAfter: 'je on il elle',
  },
  // Spanish
  {
    say:
      'recuerda que|recuerde que|^recuerda$|^recuerde$|acuerdate de que|acuerdate que|no olvides que|no te olvides de que|no te olvides que|apunta que|' +
      'anota que|^apunta|^anota|guarda que|ten en cuenta que|tenga en cuenta que|ten presente que|^memoriza|puedes recordar que|' +
      'podrias recordar que|puedes apuntar|puedes anotar|de ahora en adelante|a partir de ahora|desde ahora',
    notAfter: 'me se el ella nos te',
  },
  // Italian
  {
    say:
      'ricorda che|ricordati che|ricordati di|ricordati$|non dimenticare che|tieni a mente|tieni presente|^annota|annotati|segnati|' +
      '^segna che|^memorizza|puoi ricordare che|puoi ricordarti|puoi annotare|dora in poi|da ora in poi|da adesso in poi',
    notAfter: 'mi si lei lui ti',
  },
  // Portuguese
  {
    say:
      'lembra te que|lembra te de que|lembre se que|lembre se de que|^lembra que|^lembre que|nao esquecas que|nao esqueca que|' +
      'nao te esquecas que|nao se esqueca de que|nao se esqueca que|^anota|^anote|guarda que|^memoriza|^memorize|tenha em mente|' +
      'tem em mente|pode anotar|podes anotar|de agora em diante|a partir de agora|daqui em diante',
    notAfter: 'me ele ela isso',
  },
  // Dutch
  {
    say:
      '^onthoud|onthoud dat|je onthouden|jij onthouden|u onthouden|vergeet niet dat|^vergeet niet$|^noteer|noteer dat|hou er rekening mee dat|' +
      'houd er rekening mee dat|vanaf nu|voortaan',
    notAfter: 'ik wij we hij zij',
  },
];

const REMEMBER_CJK: CjkPhrases = {
  say:
    '记住|記住|请记得|請記得|记得我|記得我|记下|記下|记一下|記一下|别忘了我|別忘了我|帮我记|幫我記|以后请|以後請|以后都|以後都|从现在起|從現在起|从现在开始|從現在開始|' +
    '覚えておいて|覚えといて|覚えてください|覚えて下さい|覚えてね|メモして|メモっといて|忘れないで|記憶して|今後は|これからは|' +
    '기억해줘|기억해주세요|기억해둬|기억해두세요|기억해놔|메모해|적어둬|적어놔|잊지마|앞으로는|이제부터',
  not:
    '还记得|還記得|不记得|不記得|记得我吗|記得我嗎|记住了吗|記住了嗎|记住了没|我记住|我記住|会记住|會記住|怎么记|怎麼記|如何记|如何記|记不住|記不住|谁记|' +
    '覚えていま|覚えている|覚えてる|覚えてます|覚えていな|覚えてない|覚えておいてくれた|方法|どうやって|기억해줘서|방법|어떻게',
};

/** What is said right before it, or in the sentence before, is not to be kept. Each ends its clause. */
const KEEP_OUT: Phrases[] = [
  {
    say:
      'dont remember this$|dont remember that$|dont remember it$|dont remember any of this$|dont save this$|dont save that$|' +
      'dont save it$|dont save any of this$|dont keep this$|dont keep that$|dont store this$|dont store that$|dont note this$|' +
      'dont note that$|dont make a note$|dont make a note of this$|dont make a note of that$|dont write this down$|' +
      'dont write that down$|never save this$|never save that$|rather you didnt save this$|rather you didnt save that$|' +
      'rather you didnt remember this$|off the record$|this is off the record',
    notAfter: 'i we you they',
  },
  { say: 'please not save this$|please not save that$|please not remember this$|please not remember that$' },
  {
    say:
      'merk dir das nicht$|merk dir das bitte nicht$|merk dir das lieber nicht$|merk dir bitte nicht$|merk dir das hier nicht$|' +
      'speicher das nicht$|speicher das bitte nicht$|speichere das nicht$|speichere das bitte nicht$|notier das nicht$|' +
      'notiere das nicht$|notier dir das nicht$|notiere dir das nicht$|schreib das nicht auf$|schreib das bitte nicht auf$|' +
      'schreib dir das nicht auf$|schreib dir das bitte nicht auf$|bitte nicht merken$|^das nicht merken$|nicht merken bitte$|' +
      'bitte nicht speichern$|^das nicht speichern$|nicht speichern bitte$|bitte nicht aufschreiben$',
  },
  {
    say:
      'ne retiens pas ca$|ne retiens pas cela$|ne retenez pas ca$|ne retenez pas cela$|ne le retiens pas$|ne note pas ca$|' +
      'ne note pas cela$|ne notez pas ca$|ne notez pas cela$|ne le note pas$|ne garde pas ca$|ne garde pas cela$|' +
      'nenregistre pas ca$|nenregistre pas cela$|ne memorise pas ca$|ne memorise pas cela$',
  },
  {
    say:
      'no recuerdes esto$|no recuerdes eso$|no lo recuerdes$|no guardes esto$|no guardes eso$|no lo guardes$|no anotes esto$|' +
      'no anotes eso$|no lo anotes$|no apuntes esto$|no apuntes eso$|no lo apuntes$',
  },
  {
    say:
      'non ricordare questo$|non ricordarlo$|non salvare questo$|non salvarlo$|non annotare questo$|non annotarlo$|' +
      'nao guardes isto$|nao guardes isso$|nao guarde isto$|nao guarde isso$|nao anotes isto$|nao anotes isso$|' +
      'nao anote isto$|nao anote isso$|nao salve isso$|nao memorize isso$',
  },
  {
    say:
      'onthoud dit niet$|onthoud dat niet$|onthoud dit alsjeblieft niet$|sla dit niet op$|sla dat niet op$|' +
      'schrijf dit niet op$|schrijf dat niet op$|noteer dit niet$|noteer dat niet$|bewaar dit niet$|bewaar dat niet$',
  },
];

const KEEP_OUT_CJK: CjkPhrases = {
  say:
    '别记住这|別記住這|不要记住这|不要記住這|别记下|別記下|不要记下|不要記下|别记这|別記這|不要记这|不要記這|不用记这|不用記這|' +
    '别把这…记|別把這…記|不要把这…记|不要把這…記|覚えないで|メモしないで|記録しないで|記憶しないで|保存しないで|覚えなくていい|' +
    '기억하지마|기억하지말|메모하지마|메모하지말|저장하지마|저장하지말|적지마|적지말',
  not: '忘',
};

const FORGET: Phrases[] = [
  // English
  {
    say:
      'forget|delete|remove|erase|clear my notes|clear all|wipe|get rid of|stop remembering|dont remember … any more|' +
      'dont remember … anymore',
    notAfter: 'i ill we you they he she always often sometimes to',
  },
  {
    say:
      'you to forget|you to delete|you to remove|you can forget|you can delete|you can remove|can you forget|can you delete|' +
      'can you remove|could you forget|could you delete|could you remove',
  },
  // German
  {
    say:
      'vergiss|vergessen sie|losch|losche|loschen sie|entferne|entfernen sie|streich|streiche|' +
      'streichen sie|kannst du … vergessen|kannst du … loschen|du kannst … vergessen|du kannst … loschen|' +
      'konntest du … vergessen|konntest du … loschen|konnen sie … vergessen|konnen sie … loschen',
    notAfter: 'ich wir er',
  },
  // French
  {
    say:
      'oublie|oubliez|efface|effacez|supprime|supprimez|peux tu … oublier|peux tu … supprimer|peux tu … effacer|' +
      'tu peux … oublier|tu peux … supprimer|tu peux … effacer|pouvez vous … oublier|pouvez vous … supprimer|' +
      'pouvez vous … effacer|vous pouvez … oublier|vous pouvez … supprimer|vous pouvez … effacer',
    notAfter: 'je on il elle',
  },
  // Spanish
  {
    say:
      'olvida|olvide|olvidate|borra|borre|elimina|elimine|puedes … olvidar|puedes … borrar|puedes … eliminar|' +
      'podrias … olvidar|podrias … borrar|podrias … eliminar|puede … olvidar|puede … borrar|puede … eliminar',
    notAfter: 'se me el ella',
  },
  // Italian
  {
    say:
      'dimentica|dimenticati|scorda|scordati|cancella|elimina|puoi … dimenticare|puoi … cancellare|puoi … eliminare|' +
      'potresti … dimenticare|potresti … cancellare|potresti … eliminare|puo … dimenticare|puo … cancellare',
    notAfter: 'si mi lui lei',
  },
  // Portuguese
  {
    say:
      'esquece|esqueca|apaga|apague|exclui|exclua|remove|remova|podes … esquecer|podes … apagar|podes … remover|' +
      'pode … esquecer|pode … apagar|pode … excluir|pode … remover',
    notAfter: 'me se ele ela',
  },
  // Dutch
  {
    say:
      'vergeet|verwijder|wis|kun je … vergeten|kun je … verwijderen|kun je … wissen|je kunt … vergeten|' +
      'je kunt … verwijderen|je mag … vergeten|je mag … verwijderen',
    notAfter: 'ik wij we hij zij',
  },
];

const FORGET_CJK: CjkPhrases = {
  say:
    '请忘|請忘|忘掉|忘记这|忘記這|忘记那|忘記那|忘记我|忘記我|忘记关于|忘記關於|忘了这|忘了那|忘了我|删除|刪除|删掉|刪掉|删了|刪了|清除|' +
    '请把…忘了|請把…忘了|不要再记|不要再記|别再记|別再記|' +
    '忘れて|消して|削除|잊어|지워|삭제',
  not: '我忘|会忘|會忘|差点忘|差點忘|怎么|怎麼|如何|忘れていま|忘れていた|忘れてた|忘れてしま|忘れてる|忘れている|忘れてない|方法|どうやって|잊어버렸|지워졌|방법|어떻게',
};

const ALL_WORDS = split(
  'all everything every alles alle alle sämtliche tout toutes tous todo todos toda todas tutto tutti tutte tudo elke',
);
/** Korean "다" is also how most sentences end, so it counts only as a word by itself. */
const ALL_CJK = /全部|所有|一切|全て|すべて|ぜんぶ|모두|모든|전부|(?:^|\s)다\s/u;

const REMIND: Phrases[] = [
  // English
  {
    say: 'remind me',
    notAfter: 'you it this that he she they who which to always',
  },
  {
    say:
      'can you remind me|could you remind me|will you remind me|would you remind me|can you please remind me|' +
      'could you please remind me|you to remind me|dont forget to remind me|dont let me forget|wake me|ping me at|ping me in|nudge me',
    notAfter: 'to',
  },
  {
    say:
      'set a reminder|set me a reminder|set up a reminder|set another reminder|set reminder|create a reminder|make a reminder|' +
      'add a reminder|give me a reminder|need a reminder|want a reminder|^reminder|a reminder for|a reminder at|a reminder to|' +
      'set an alarm|set me an alarm|set the alarm|set a timer|set me a timer|start a timer',
    notAfter: 'i ive we weve he she they you youve had have got was is cancel delete remove missed sent already forgot',
  },
  // German
  {
    say:
      'erinnere mich|erinner mich|erinnern sie mich|erinnerst du mich|du mich … erinnern|sie mich … erinnern|' +
      'dass du mich … erinnerst|du musst mich … erinnern|du sollst mich … erinnern|du kannst mich … erinnern|weck mich|wecke mich|' +
      'stell … erinnerung|stelle … erinnerung|erstell … erinnerung|erstelle … erinnerung|setz … erinnerung|setze … erinnerung|' +
      'mach … erinnerung|leg … erinnerung an|eine erinnerung fur|eine erinnerung um|^erinnerung$|^erinnerung um|^erinnerung fur|' +
      '^erinnerung morgen|^erinnerung heute|stell … wecker|stelle … wecker|stell … timer|stelle … timer',
    notAfter: 'ich wir er habe hast ist war',
  },
  // French
  {
    say:
      'rappelle moi|rappelez moi|tu … me rappeler|vous … me rappeler|mets … rappel|mettez … rappel|cree … rappel|programme … rappel|' +
      'ajoute … rappel|fais moi un rappel|un rappel pour|un rappel a|un rappel demain|^rappel$|reveille moi|reveillez moi|' +
      'mets … alarme|mets … reveil|mets … minuteur|lance … minuteur',
    notAfter: 'je il elle ca on jai as avais cest',
  },
  // Spanish
  {
    say:
      'recuerdame|recuerdeme|recordame|puedes recordarme|podrias recordarme|puede recordarme|podria recordarme|me puedes recordar|' +
      'me podrias recordar|que me recuerdes|pon … recordatorio|ponme … recordatorio|crea … recordatorio|creame … recordatorio|' +
      'anade … recordatorio|programa … recordatorio|un recordatorio para|un recordatorio a|^recordatorio|despiertame|pon … alarma|' +
      'ponme … alarma|pon … temporizador|avisame a las|avisame en',
    notAfter: 'es fue tengo era habia',
  },
  // Italian
  {
    say:
      'ricordami|mi ricordi di|puoi ricordarmi|potresti ricordarmi|mi puoi ricordare|mi potresti ricordare|che mi ricordi|' +
      'metti … promemoria|mettimi … promemoria|imposta … promemoria|crea … promemoria|creami … promemoria|fammi … promemoria|' +
      'un promemoria per|un promemoria alle|^promemoria|svegliami|metti … sveglia|imposta … sveglia|metti … timer|imposta … timer',
    notAfter: 'e era ho avevo cera',
  },
  // Portuguese
  {
    say:
      'lembra me|lembre me|me lembra|me lembre|pode me lembrar|podes me lembrar|podes lembrar me|pode lembrar me|poderia me lembrar|' +
      'podia me lembrar|podias lembrar me|cria … lembrete|crie … lembrete|coloca … lembrete|coloque … lembrete|define … lembrete|' +
      'defina … lembrete|adiciona … lembrete|adicione … lembrete|poe … lembrete|um lembrete para|^lembrete|me acorda|me acorde|' +
      'acorda me|acorde me',
    notAfter: 'isso isto ele ela que eu e foi tenho tinha',
  },
  // Dutch
  {
    say:
      'herinner me|herinner mij|je me … herinneren|je mij … herinneren|jij me … herinneren|jij mij … herinneren|u me … herinneren|' +
      'u mij … herinneren|dat je me … herinnert|zet … herinnering|maak … herinnering|stel … herinnering|een herinnering voor|' +
      'een herinnering om|^herinnering$|^herinnering om|^herinnering voor|maak me wakker|wek me|zet … wekker|zet … timer',
    notAfter: 'ik wij we dit dat heb had is was',
  },
];

const REMIND_CJK: CjkPhrases = {
  say:
    '提醒我|提醒一下我|设个提醒|设置提醒|设一个提醒|设定提醒|設個提醒|設置提醒|設一個提醒|設定提醒|加个提醒|加個提醒|定个闹钟|定個鬧鐘|设闹钟|設鬧鐘|设个闹钟|設個鬧鐘|' +
    '叫我起床|叫醒我|' +
    'リマインドして|リマインドをお願い|リマインドお願い|リマインダーを設定|リマインダー設定|リマインダーをセット|リマインダーを作|リマインダーを追加|リマインダーを入れ|' +
    '思い出させて|アラームをセット|アラームを設定|アラームをかけ|タイマーをセット|タイマーを設定|タイマーをかけ|#時に起こして|明日起こして|朝起こして|#時に教えて|#時に知らせて|#分に教えて|#分に知らせて|' +
    '分後に教えて|分後に知らせて|時間後に教えて|時間後に知らせて|' +
    '리마인드해|상기시켜|알림설정해|알림을설정해|알림맞춰|알림을맞춰|알람맞춰|알람을맞춰|알람설정해|알람을설정해|타이머맞춰|타이머를맞춰|타이머설정해|깨워줘|깨워주세요|' +
    '#시에알려|#분에알려|분뒤에알려|분후에알려|시간뒤에알려|시간후에알려|잊지않게|까먹지않게',
  not:
    '谢谢你提醒|謝謝你提醒|谢谢提醒|怎么|怎麼|如何|为什么|為什麼|提醒我了|会提醒我吗|會提醒我嗎|' +
    'しないで|起こさないで|設定しない|方法|やり方|どうやって|何時に|몇시에|하지마|지마|방법|어떻게|말아줘',
};

const TASK: Phrases[] = [
  {
    say:
      'in the background|background task|im hintergrund|hintergrundaufgabe|en arriere plan|en tache de fond|en segundo plano|' +
      'in background|in sottofondo|in secondo piano|em segundo plano|op de achtergrond|in de achtergrond',
  },
];
const TASK_CJK: CjkPhrases = {
  say: '在后台|在後台|放到后台|后台任务|後台任務|バックグラウンドで|裏で|백그라운드에서|백그라운드로',
  not: '什么|什麼|吗|嗎|怎么|怎麼|方法|방법',
};

/** To be sent or told something. With "every Friday" in the sentence it is a routine. */
const SEND: Phrases[] = [
  {
    say:
      'send me|give me|tell me|show me|write me|bring me|find me|let me know|sum up|summarize|summarise|check|look up|' +
      'schick mir|schicke mir|sag mir|sage mir|gib mir|zeig mir|zeige mir|such mir|suche mir|schreib mir|fass mir|fasse mir|' +
      'informier mich|informiere mich|envoie moi|envoyez moi|dis moi|dites moi|donne moi|montre moi|fais moi|informe moi|' +
      'enviame|mandame|dime|dame|muestrame|avisame|informame|inviami|mandami|dimmi|dammi|mostrami|avvisami|informami|fammi|' +
      'envia me|envie me|me envia|me envie|manda me|me manda|me mande|diz me|me diz|me diga|me avisa|me avise|me mostra|' +
      'stuur me|stuur mij|zeg me|geef me|geef mij|toon me|vertel me|laat me weten|laat me zien',
    notAfter: 'i ill we you they he she it to and always ich je yo io eu ik',
  },
];
const SEND_CJK: CjkPhrases = {
  say:
    '发给我|發給我|发我|發我|给我发|給我發|告诉我|告訴我|通知我|给我看|給我看|帮我查|幫我查|帮我看|幫我看|帮我总结|幫我總結|' +
    '送って|教えて|知らせて|見せて|まとめて|보내줘|보내주세요|알려줘|알려주세요|보여줘|정리해줘',
  not: '怎么|怎麼|如何|どうやって|방법|어떻게',
};

const WATCH: Phrases[] = [
  {
    say:
      'tell me when|tell me as soon as|let me know when|let me know if|let me know as soon as|notify me when|notify me if|' +
      'notify me as soon as|alert me when|alert me if|warn me when|keep an eye on|keep watching|^watch|^monitor',
    notAfter: 'i we you they',
    notBefore: 'you your youre i im my we our something anything',
  },
  {
    say:
      'sag mir bescheid|gib mir bescheid|gib bescheid|benachrichtige mich|beobachte|uberwache|behalte … im auge|' +
      'behalt … im auge|previens moi|avertis moi|alerte moi|surveille|avisame cuando|avisame si|vigila|avvisami quando|' +
      'avvisami se|tieni docchio|me avise quando|me avisa quando|avisa me quando|fica de olho|fique de olho|' +
      'laat me weten wanneer|laat me weten als|waarschuw me|houd … in de gaten|hou … in de gaten',
    notAfter: 'ich wir je on yo io eu ik',
    notBefore: 'du ich tu je tu yo io eu ik je',
  },
];
const WATCH_CJK: CjkPhrases = {
  say:
    '盯着|盯著|帮我留意|幫我留意|的时候告诉我|的時候告訴我|时告诉我|時告訴我|就告诉我|就告訴我|时通知我|時通知我|就通知我|' +
    '監視して|たら教えて|たら知らせて|면알려줘|면알려주세요|지켜봐줘',
  not: '怎么|怎麼|如何|どうやって|방법|어떻게',
};

/** Words that make what follows them a question: "remind me what I said", "tell me how to set a reminder". */
export const QUESTION_WORDS = split(
  'what whats why who whom whose how which where wheres when whens was wer wen wie wo warum wieso weshalb wann welche welcher ' +
    'welches woran comment quand pourquoi qui quoi quel quelle quels quelles combien où qué quién quien quiénes cómo cuál cual ' +
    'dónde donde cuándo cosa chi come quale quali dove perché perche quando quem qual quais onde como wat hoe waar waarom welke ' +
    'wanneer waaraan',
);
const QUESTION_PAIRS = split(
  'ce,que ce,qui ce,quil ce,quon ce,quelle o,que por,que por,qué che,cosa che,ora di,cosa de,que',
);
/** At the start of a clause: a question about something that is or was. */
const QUESTION_STARTS = split(
  'did do does is are were have has had hast hat habe ist sind gibt as avez ai has tienes tengo hay hai cè tens tenho tem heb ' +
    'hebt heeft zijn worden',
);
/** "Can I set a reminder?" asks what the app can do. */
const ABILITY_STARTS = split(
  'can,i could,i may,i kann,ich könnte,ich darf,ich puis,je puedo,yo posso,io kan,ik mag,ik',
);
/** The first words of a request that has a question mark. */
export const REQUEST_WORDS = split(
  'can could will would please kannst könntest würdest willst magst können könnten würden bitte peux pourrais pouvez pourriez veux ' +
    'puedes podrías podrias puede podría podria puoi potresti può pode podes poderia podia podias kun kunt kan wil zou',
);
/** Words before the first real word of a clause. */
export const FILLERS = split(
  'and or so ok okay hey hi hello also then now please just but well oh yes und oder also dann jetzt bitte hallo ja aber et ou alors ' +
    'puis bonjour salut oui mais y o entonces hola sí por favor e allora ciao sì per favore olá oi sim en dus dan nu hoi alsjeblieft',
);
/** Between the phrase and a question word: "remind me again what". */
const AGAIN = split('again please bitte nochmal noch mal daran encore otra vez di nuovo de novo nog eens eraan');

/** German, Dutch and French can say no after the verb: "Merk dir das nicht". */
const NO_BEHIND = split(
  'merk merke merken notier notiere schreib speicher speichere behalte vergiss onthoud noteer vergeet erinnere erinner ' +
    'erinnern herinner weck wecke rappelle rappelez oublie oubliez',
);
const NOS = split('nicht nie niemals nichts niet nooit niets pas jamais');
/** Here begins what is to be remembered, and a "not" in it belongs to it: "Merk dir, dass ich nicht rauche". */
const NESTED = split(
  'dass dat que ob ich wir ik wij mag ist hat kann will darf isst trinkt wohnt arbeitet heisst mochte braucht hasst liebt ' +
    'is heeft kan wil houdt lust eet drinkt woont werkt heet',
);
/** "Auf keinen Fall", "in geen geval". */
const NEVER = split('keinen,fall geen,geval aucun,cas');
/** Between the verb and its "not", or behind it at the end. */
const LITTLE = split(
  'das dies dieses es bitte doch mir auf jetzt dit deze dat het er ca cela mehr meer an aan daran eraan alsjeblieft ' +
    'asjeblieft svp',
);
/** "Nicht zu spät", "pas plus tard", "nicht nur": the "not" is about this word. */
const OWN_NO = split('zu te trop nur alleen seulement plus vor voor avant spater later');
/** What the user wants noted is that nothing is noted. */
const NO_NOTES =
  'veux pas que tu gardes ca|veux pas que tu gardes cela|veux pas que tu le gardes|veux pas que tu notes|veux pas que tu retiennes|veux pas que tu enregistres|' +
  'veux pas que tu memorises|dont want you to remember|dont want you to save|dont want you to keep this|' +
  'dont want you to keep that|dont want you to keep it|dont want you to keep any|dont want you to note|' +
  'no quiero que recuerdes|no quiero que guardes|no quiero que anotes';

function split(words: string): Set<string> {
  return new Set(words.split(' '));
}

interface Clause {
  /** As typed, in lower case. */
  words: string[];
  /** Without accents. */
  plain: string[];
}

function clausesOf(sentence: string): Clause[] {
  return sentence.split(/[,;:()\n–—¿¡…]+/).flatMap((part) => {
    const words = joinDont(
      wordsOf(part)
        .filter((word) => !word.cjk)
        .map((word) => word.text),
    );
    return words.length === 0 ? [] : [{ words, plain: words.map(plain) }];
  });
}

/** "Do not" is "don't". */
function joinDont(words: readonly string[]): string[] {
  return words.flatMap((word, i) => {
    if (word === 'not' && words[i - 1] === 'do') return [];
    return [word === 'do' && words[i + 1] === 'not' ? 'dont' : word];
  });
}

interface Rules {
  /** A question asks for it only with a word like "can" or "please". */
  strict?: boolean;
  /** What follows may begin like a question: "forget where Lena lives". */
  open?: boolean;
}

function asks(text: string, lists: readonly Phrases[], cjk: CjkPhrases, rules: Rules): boolean {
  return sentencesOf(text).some((sentence) => {
    if (hasCjk(sentence.text) && asksCjk(sentence.text, cjk)) return true;
    const isQuestion = /[?？]\s*$/.test(sentence.text);
    const clauses = clausesOf(sentence.text);
    return clauses.some((clause, i) => {
      // "Remember that film?" asks; "Can you remember that I hate nuts?" is a request.
      if (rules.strict && isQuestion && !clause.words.some((word) => REQUEST_WORDS.has(word))) return false;
      return clauseAsks(clause, clauses[i + 1], lists, rules);
    });
  });
}

function clauseAsks(clause: Clause, next: Clause | undefined, lists: readonly Phrases[], rules: Rules): boolean {
  const from = firstWord(clause);
  const { words } = clause;
  if (QUESTION_STARTS.has(words[from]) || ABILITY_STARTS.has(`${words[from]},${words[from + 1]}`)) return false;
  return lists.some(({ say, notAfter, notBefore }) => {
    const talk = new Set(notAfter?.split(' ') ?? []);
    const other = new Set(notBefore?.split(' ') ?? []);
    return say.split('|').some((phrase) => {
      const found = findPhrase(clause.plain, phrase, from);
      if (found === null || talk.has(clause.plain[found.start - 1]) || other.has(clause.plain[found.end])) return false;
      // "Oublié" and "olvidé" tell what was.
      if (words[found.start].endsWith('é')) return false;
      const before = words.slice(from, found.start);
      if (before.some((word) => QUESTION_WORDS.has(word))) return false;
      if (before.slice(-3).some((word) => NEGATIONS.has(word))) return false;
      if (found.gaps.some((at) => NEGATIONS.has(words[at]) || QUESTION_WORDS.has(words[at]))) return false;
      if (saysNoBehind(clause.plain, found, next?.plain[0])) return false;
      return rules.open || !startsQuestion([...words.slice(found.end), ...(next?.words ?? [])]);
    });
  });
}

/** "Merk dir das nicht", "Erinnere mich nicht mehr an die Tabletten". `next`: how the clause after it begins. */
function saysNoBehind(words: readonly string[], found: { start: number; end: number }, next?: string): boolean {
  if (NO_NOTES.split('|').some((phrase) => findPhrase(words, phrase, found.end) !== null)) return true;
  if (!NO_BEHIND.has(words[found.start])) return false;
  const isLittle = (word: string): boolean => LITTLE.has(word);
  // In "Onthoud dat niet" the "dat" is what is not to be remembered.
  const isThis = (at: number): boolean =>
    words[at] === 'dat' && NOS.has(words[at + 1]) && words.slice(at + 2).every(isLittle);
  const nested = words.findIndex((word, at) => at > found.start && NESTED.has(word) && !isThis(at));
  const clause = nested === -1 ? words : words.slice(0, nested);
  // "Erinnere mich nicht heute, sondern morgen" is a wish.
  if (next === 'sondern' || words.includes('sondern', found.end)) return false;
  const never = clause.findIndex((word, at) => at >= found.end && NEVER.has(`${word},${clause[at + 1]}`));
  if (never !== -1 && clause.slice(never + 2).every(isLittle)) return true;
  const no = clause.findIndex((word, at) => at >= found.end && NOS.has(word));
  if (no === -1 || OWN_NO.has(clause[no + 1])) return false;
  const [before, after] = [clause.slice(found.end, no), clause.slice(no + 1)];
  return before.every(isLittle) || after.every(isLittle) || isLittle(after[0]);
}

/** The index of the first word that is no filler; "est-ce que tu peux" is a request like "tu peux". */
function firstWord(clause: Clause): number {
  let at = 0;
  while (at < clause.words.length - 1 && FILLERS.has(clause.words[at])) at++;
  const [a, b, c] = clause.words.slice(at);
  return a === 'est' && b === 'ce' && c === 'que' ? at + 3 : at;
}

function startsQuestion(after: readonly string[]): boolean {
  let at = 0;
  while (at < after.length && AGAIN.has(after[at])) at++;
  return QUESTION_WORDS.has(after[at]) || QUESTION_PAIRS.has(`${after[at]},${after[at + 1]}`);
}

/** The most words a `…` stands for. */
const GAP = 12;

/** The first place of a phrase in the words, and the places its `…` stands for. */
function findPhrase(
  words: readonly string[],
  phrase: string,
  from: number,
): { start: number; end: number; gaps: number[] } | null {
  const isFirst = phrase.startsWith('^');
  const isLast = phrase.endsWith('$');
  const parts = phrase
    .slice(isFirst ? 1 : 0, isLast ? -1 : undefined)
    .split(' … ')
    .map((part) => part.split(' '));
  for (let start = from; start < words.length; start++) {
    if (isFirst && start > from) return null;
    let end = start;
    const gaps: number[] = [];
    const fits = parts.every((part, i) => {
      let at = end;
      const last = i === 0 ? at : Math.min(words.length, end + GAP);
      while (at <= last && !part.every((word, k) => words[at + k] === word)) at++;
      if (at > last) return false;
      for (let gap = end; gap < at; gap++) gaps.push(gap);
      end = at + part.length;
      return true;
    });
    if (fits && (!isLast || end === words.length)) return { start, end, gaps };
  }
  return null;
}

// ---- Chinese, Japanese and Korean --------------------------------------------------------------------------------

/**
 * Parts of a sentence without its spaces, divided by `|`. `#`: a number stands before it, so "tell me at 5" is a time
 * and "tell me when you need it" is none. `…`: any words between. A sentence with one of `not` asks for nothing.
 */
interface CjkPhrases {
  say: string;
  not: string;
}

function hasCjk(text: string): boolean {
  for (const ch of text) if (isCjk(ch.codePointAt(0) ?? 0)) return true;
  return false;
}

/** "Do not" right before the verb, or with its object between them: "不要把密码记下来". */
const NO_AHEAD_CJK =
  /(?:不要|(?<![特分个個区區类類])[别別]|不用|不必|不需要你?|[没沒]有?必要|不[许許准该該]|不[应應][该該]|(?<!可)不可以|(?<!能)不能|不想(?:让|讓|要)?你|不希望你|无需|無需|[请請]?勿)(?:再|帮我|幫我|给我|給我|替我|每[天日周週晚早年月]|[明今][天晚]|早上|晚上|下午|上午|中午|以后|以後|[总總]是|老是|一直|[0-9一二三四五六七八九十半两兩]+[点點分时時](?:半|钟|鐘)?)*(?:[把将將][^,，。;；:：]*)?$/u;
const NO_BEHIND_CJK =
  /^(?:(?:ほし|欲し|もらいた)(?:く(?:ない|ありません)|いわけ[では]*(?:ない|じゃ))|[줄둘놓을]*필요[는가도]?없|は(?:いけ|だめ|ダメ|駄目)|くれなくて|しないで|(?:두|놓|주|버리|하)지[마말않])/u;

function asksCjk(sentence: string, phrases: CjkPhrases): boolean {
  const flat = sentence.normalize('NFKC').split(/\s+/).join('');
  if (phrases.not.split('|').some((part) => flat.includes(part))) return false;
  return phrases.say.split('|').some((part) => {
    if (part.startsWith('#')) return followsNumber(flat, part.slice(1));
    const [first, second] = part.split('…');
    if (second !== undefined) return flat.includes(first) && flat.indexOf(second, flat.indexOf(first)) !== -1;
    return placesOf(flat, part).some(
      (at) => !NO_AHEAD_CJK.test(flat.slice(0, at)) && !NO_BEHIND_CJK.test(flat.slice(at + part.length)),
    );
  });
}

function placesOf(text: string, part: string): number[] {
  const places: number[] = [];
  for (let at = text.indexOf(part); at !== -1; at = text.indexOf(part, at + 1)) places.push(at);
  return places;
}

/** Digits, Chinese numerals, half past, and the ends of the Korean words for one to twelve. */
const NUMERALS = '0123456789一二三四五六七八九十半한두세네섯곱덟홉열';

function followsNumber(text: string, part: string): boolean {
  return placesOf(text, part).some((at) => at > 0 && NUMERALS.includes(text[at - 1]));
}
