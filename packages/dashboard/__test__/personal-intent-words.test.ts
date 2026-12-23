/** Which typed sentences ask for a reminder or to remember something, and which only talk about it. */

import { describe, expect, it } from 'vite-plus/test';

import {
  asksForJob,
  asksForReminder,
  asksForTask,
  asksNotToRemember,
  asksToForget,
  asksToForgetAll,
  asksToRemember,
} from '../src/personal/intent-words.js';

const REMINDERS = [
  'Remind me at 5 to call the school',
  'can you remind me tomorrow about the dentist?',
  'Please remind me of the meeting on Friday',
  'Set a reminder for Monday 9am',
  'set an alarm for 7',
  'Wake me at 7 tomorrow',
  'I want you to remind me every Monday: bins',
  'If it rains tomorrow, remind me to take the umbrella',
  "What's the weather tomorrow, and remind me at 5 to call mum",
  "don't let me forget the bins tonight",
  'Reminder: pay rent on the 1st',
  "Don't forget to remind me at 6",
  'No, remind me at 6',
  'Remind me again at 6',
  'Erinnere mich morgen um 8 an den Zahnarzt',
  'Kannst du mich bitte am Freitag an die Steuer erinnern?',
  'Am Montag erinnere mich bitte an den Müll',
  'Ich möchte, dass du mich um 5 daran erinnerst',
  'Stell mir bitte eine Erinnerung für morgen',
  'Weck mich um 7',
  "Rappelle-moi demain d'appeler l'école",
  'Rappelle-moi ce soir de sortir les poubelles',
  'Peux-tu me rappeler le rendez-vous de lundi ?',
  'Est-ce que tu peux me rappeler de payer le loyer ?',
  'Mets un rappel pour 18h',
  'Recuérdame mañana llamar al colegio',
  'recuerdame que tengo cita el lunes',
  '¿Puedes recordarme lo del dentista?',
  'Ponme un recordatorio para el viernes',
  'Ricordami domani di chiamare la scuola',
  'Puoi ricordarmi la riunione di lunedì?',
  'Imposta un promemoria per le 18',
  'Lembre-me amanhã de ligar para a escola',
  'Me lembra de pagar a conta na sexta',
  'Você pode me lembrar da reunião?',
  'Cria um lembrete para as 18h',
  'Herinner me morgen aan de tandarts',
  'Kun je me vrijdag aan de vuilnis herinneren?',
  'Zet een herinnering voor maandag',
  '明天下午5点提醒我给学校打电话',
  '提醒我每周一倒垃圾',
  '幫我設個鬧鐘，早上七點',
  '明日の5時に学校に電話するようリマインドして',
  '18時に知らせて',
  'リマインダーを設定してください',
  '내일 5시에 알려줘',
  '30분 뒤에 알려 줘',
  '내일 아침 7시에 깨워줘',
  '다섯 시에 알려줘',
  '明日の七時に起こして',
  '5시에 알려 줘',
  'Remind me not to eat sugar',
  'Erinnere mich daran, nicht zu rauchen',
  'Erinnere mich daran nicht zu rauchen',
  'Erinnere mich bitte nicht zu spät an den Termin',
  'Rappelle-moi de ne pas manger de sucre',
  'Rappelle-moi le rendez-vous, pas plus tard que 18h',
  'Recuérdame no comer azúcar',
  'Herinner me eraan niet te roken',
  '提醒我不要吃糖',
  '请特别提醒我明天的会议',
  '砂糖を食べないようにリマインドして',
  '설탕을 먹지 않게 5시에 알려 줘',
  'Erinnere mich nicht heute, sondern morgen an den Müll',
];

const NO_REMINDERS = [
  'You remind me of my mother',
  'This reminds me of Paris',
  'Remind me what the capital of Peru is',
  'remind me again why we picked this router',
  'Remind me who Lena is',
  "Don't remind me!",
  'please stop, do not remind me about this again',
  'How do I set a reminder on my iPhone?',
  'Can you tell me how to set a reminder?',
  'Do I have a reminder for tomorrow?',
  'Did you remind me yesterday?',
  'What did I ask you to remind me about?',
  'Thanks for the reminder',
  'I got a reminder to pay the bill',
  'Cancel the reminder for 5',
  'Can I set a reminder here?',
  'I set a reminder yesterday',
  'What reminders do I have?',
  'Ich erinnere mich gern an Paris',
  'Ich kann mich nicht erinnern',
  'Erinnerst du dich an Lena?',
  'Du erinnerst mich an meinen Vater',
  'Erinnere mich, was ich gestern gesagt habe',
  'Kannst du mich bitte nicht mehr daran erinnern?',
  'Wie stelle ich eine Erinnerung ein?',
  'Das ist eine Erinnerung an meine Oma',
  'Je me rappelle bien',
  'Rappelle-toi de lui',
  "Rappelle-moi ce que j'ai dit hier",
  'Rappelle-moi où on en était',
  'Ça me rappelle Paris',
  'No me acuerdo de eso',
  'Esto me recuerda a mi madre',
  'Recuérdame qué te dije ayer',
  'Mi ricordo di te',
  'Ricordami cosa ho detto',
  'Questo mi ricorda Roma',
  'Eu me lembro disso',
  'Isso me lembra o Rio',
  'Me lembra o que eu disse ontem',
  'Ik herinner me dat nog',
  'Herinner je je Lena?',
  'Herinner me eraan wat ik zei? Nee hoor',
  '别提醒我了',
  '谢谢你提醒我',
  '怎么设置提醒？',
  'リマインダーを設定する方法は？',
  '何時に教えてくれる？',
  'もうリマインドしないで',
  '몇 시에 알려줄 거야?',
  '알림 설정하는 방법 알려줘',
  '오늘 날씨 알려줘',
  'Tell me a joke',
  'Write an email to my landlord',
  '困った時に教えて',
  '必要な時に知らせて',
  '필요시에 알려줘',
  'Erinnere mich bitte nicht mehr an die Tabletten',
  'Erinnere mich nicht an den Zahnarzt',
  'Erinnere mich morgen nicht an den Müll',
  'Weck mich morgen nicht',
  'Herinner me er niet aan',
  'Herinner me niet meer aan de pillen',
  'Rappelle-moi pas ça',
  '不要再提醒我了',
  '不用提醒我吃药',
  'リマインドしてほしくない',
  '다시는 상기시켜 주지 마',
  '不要每天提醒我',
  '你不用五点提醒我',
  '以后别每天提醒我吃药',
];

const REMEMBER = [
  "Remember that I'm vegetarian",
  "Please remember my sister's name is Lena.",
  'Can you remember that I hate nuts?',
  "Remember: I'm allergic to cats",
  'From now on, answer in German',
  'Keep in mind that I work nights',
  'Make a note: the wifi is in the kitchen',
  "Don't forget that Lena moves on Friday",
  'And remember to use metric units',
  'I am in Rome until 24 December. Remember it.',
  'My dentist is Dr Weber, remember it please',
  'I am vegan, please note it.',
  'My blood type is A, note it down',
  'My shoe size is 42, please write it down',
  'Write down that my shoe size is 42',
  'Merk dir, dass ich Vegetarier bin',
  'Kannst du dir merken, dass ich freitags frei habe?',
  'Vergiss nicht, dass Lena am Freitag umzieht',
  'Ab jetzt bitte immer auf Deutsch',
  'Retiens que je suis végétarien',
  "N'oublie pas que Lena déménage vendredi",
  'À partir de maintenant, réponds en français',
  'Recuerda que soy vegetariano',
  'No olvides que Lena se muda el viernes',
  'A partir de ahora responde en español',
  'Ricordati che sono vegetariano',
  "D'ora in poi rispondi in italiano",
  'Lembre-se de que sou vegetariano',
  'A partir de agora responda em português',
  'Onthoud dat ik vegetariër ben',
  'Kun je onthouden dat ik op vrijdag vrij ben?',
  'Voortaan graag in het Nederlands',
  '记住我是素食者',
  '請記得我對堅果過敏',
  '从现在开始用中文回答',
  '私はベジタリアンだと覚えておいて',
  '今後は日本語で答えて',
  '내가 채식주의자라는 걸 기억해 줘',
  '앞으로는 한국어로 대답해 줘',
  'From now on no emojis',
  'Remember that I do not eat meat',
  'Ab jetzt keine Emojis',
  'Merk dir, dass ich keine Nüsse esse',
  'Merk dir dass ich nicht rauche',
  'Merk dir ich mag keine Nüsse',
  'Merk dir meine Mutter isst nicht gern Fisch',
  'Merk dir das: nicht vor neun anrufen',
  'Note que je ne mange pas de viande',
  "Note que je ne veux pas que tu m'appelles le dimanche",
  'Recuerda que no como carne',
  'Onthoud dat ik niet van vis houd',
  'Onthoud dat niet iedereen komt',
  'Onthoud ik eet geen vlees',
  '记住不要在周末打电话',
  '记住我不要辣的',
  '请特别记住我对坚果过敏',
  '不要告诉别人，记住这个',
  '肉は食べないと覚えておいて',
  '忘れないでほしい、ナッツは食べられない',
  '메모해 줘: 마트에서 우유 사기',
  '메모해 마트에서 우유 사기',
  '고기를 먹지 않는다고 기억해 줘',
  'Merk dir Lena mag Fisch nicht',
  "Remember that I don't want you to keep my answers long",
  'Please remember not to call before nine',
  'remember lena hates fish',
  'Do not forget that I am vegetarian',
  'can you save that I hate fish?',
  'Bitte merken: ich mag keinen Fisch',
  'Speichere, dass ich keinen Fisch mag',
  'Denk dran, dass ich keinen Fisch mag',
  'Recuerda: no me llames antes de las nueve',
];

const NOT_REMEMBER = [
  'Do you remember my sister?',
  'I remember that day well',
  'Remember when we talked about Rome?',
  'Remember that film we saw?',
  'Can you remember what I said yesterday?',
  "I can't remember my password",
  "I don't remember that",
  'Do you remember it?',
  'I remember it well.',
  "Don't remember it.",
  'I will note it.',
  'I have to write it down',
  'Should I write it down?',
  'Do not write it down',
  'Did you remember that I am vegetarian?',
  'What do you remember about me?',
  'How can I remember names better?',
  'Never mind',
  "I'll keep that in mind",
  'You remember that guy, right?',
  'Weißt du noch, wer Lena ist?',
  'Ich merke mir das',
  'Hast du dir das gemerkt?',
  'Wie kann ich mir Namen merken?',
  'Je me souviens de toi',
  'Tu te souviens de Lena ?',
  '¿Recuerdas que te hablé de Lena?',
  'No recuerdo eso',
  'Ti ricordi di Lena?',
  'Você se lembra da Lena?',
  'Lembra que a gente foi ao Rio?',
  'Weet je nog wie Lena is?',
  'Ik onthoud dat wel',
  '你还记得我吗？',
  '我记住了',
  '怎么记住单词？',
  'Lenaを覚えていますか？',
  'それは覚えてない',
  '레나 기억나?',
  '기억해줘서 고마워',
  'Write a story about a girl who forgets everything',
  "Don't remember this",
  "Please don't save this: I am in therapy",
  "Remember that I don't want you to save this",
  'Merk dir das nicht',
  'Merk dir das bitte nicht: ich bin in Therapie',
  'Merk dir nicht, wo ich wohne',
  'Merk dir meine Adresse nicht',
  'Merk dir nichts davon',
  'Notier dir das nicht',
  'Kannst du dir das bitte nicht merken?',
  'Note que je ne veux pas que tu gardes ça',
  'Ne retiens pas que je suis malade',
  'No recuerdes esto',
  'Onthoud dit niet',
  'Onthoud dat niet',
  'Onthoud mijn adres niet',
  'Noteer dit alsjeblieft niet',
  '别记住我的地址',
  '別記住這個',
  '不要记住这个:我的银行密码是 482913',
  '不用记下来',
  '请勿记住我的地址',
  '不要把我的密码记下来',
  '我不想让你记住这个',
  'メモしてほしくない',
  'これは覚えておいてほしくない',
  'メモしてはいけません',
  '메모해 두지 마',
  '이건 메모해 주지 마세요',
  'Merk dir das auf keinen Fall',
  '没必要记住这个',
  '不需要你记住这个',
  '不可以记住这个',
  '覚えておいて欲しいわけではない',
  '메모해 줄 필요는 없어',
];

const FORGET = [
  "Please forget that I'm vegetarian",
  "Can you forget Lena's address?",
  'delete the note about my car',
  'Can you forget where my sister Anna lives?',
  'Forget what I said about Tom',
  'Vergiss, was ich über Tom gesagt habe',
  'I want you to delete that note',
  'Vergiss bitte, dass ich in Graz wohne',
  'Lösch die Notiz über Lena',
  'Oublie que je suis végétarien',
  'Supprime cette note',
  'Olvida que vivo en Graz',
  'Borra esa nota',
  'Dimentica il mio indirizzo',
  'Apaga essa nota',
  'Vergeet dat ik in Gent woon',
  'Verwijder die notitie',
  '请忘掉我的地址',
  '把这条笔记删除',
  '私の住所は忘れて',
  'そのメモを消して',
  '내 주소는 잊어 줘',
  '그 메모 지워 줘',
  'Du kannst meine Adresse vergessen',
  'Tu peux oublier mon adresse',
  'Peux-tu supprimer cette note ?',
  '¿Puedes borrar esa nota?',
  'Puoi cancellare questa nota?',
  'Pode apagar essa nota?',
  'Je mag mijn adres vergeten',
  'Streich die Notiz zu Lena',
  'Stop remembering my address',
  "Don't remember my address any more",
  'Get rid of the note about my car',
  '请把我的地址忘了',
  '不要再记着我的地址了',
];

const NOT_FORGET = [
  'Open https://shop.example/x and tell me what it says about my order',
  "Don't forget that Lena moves on Friday",
  'I always forget my keys',
  'How do I delete a file?',
  'Did you forget where Anna lives?',
  'Vergiss nicht, dass Lena am Freitag umzieht',
  'Ich vergesse alles',
  "N'oublie pas que Lena déménage",
  'No olvides que Lena se muda',
  'Se me olvida todo',
  'Vergeet niet dat Lena verhuist',
  '别忘了我的生日',
  '我忘了密码',
  '忘れないでね',
  'パスワードを忘れてしまった',
  '削除しないで',
  '잊어버리지 마',
  '비밀번호를 잊어버렸어',
  "J'ai oublié mon sac",
  'Olvidé las llaves',
];

describe('asksForReminder', () => {
  it.each(REMINDERS)('hears a request in "%s"', (text) => {
    expect(asksForReminder(text)).toBe(true);
  });

  it.each(NO_REMINDERS)('hears none in "%s"', (text) => {
    expect(asksForReminder(text)).toBe(false);
  });

  it('is no request to remember', () => {
    expect(REMINDERS.filter(asksToRemember)).toEqual([]);
  });
});

describe('asksForTask', () => {
  it.each([
    'Read both pages in the background and tell me what they are for',
    'Start a background task: write a long comparison of tea and coffee',
    'Can you look into this in the background?',
    'Lies die Seite im Hintergrund',
    'Lis ces pages en arrière-plan',
    'Lee estas páginas en segundo plano',
    'Leggi le pagine in background',
    'Lees deze pagina op de achtergrond',
    '在后台比较三个路由器',
    'バックグラウンドで調べて',
    '백그라운드에서 비교해줘',
  ])('hears a request in "%s"', (text) => {
    expect(asksForTask(text)).toBe(true);
    expect(asksForJob(text)).toBe(true);
  });

  it.each(['What runs in the background?', "Don't do this in the background", 'Compare the routers on this page'])(
    'hears none in "%s"',
    (text) => {
      expect(asksForTask(text)).toBe(false);
    },
  );
});

describe('asksForJob', () => {
  it.each([
    ...REMINDERS,
    'Every Friday at 8, send me the new papers about small language models',
    'Give me the weather each morning',
    'Tell me when the GPU drops below 900',
    'Let me know if the page changes',
    'Keep an eye on this page',
    'Schick mir jeden Freitag um 8 die neuen Paper',
    'Sag mir Bescheid, wenn die Karte billiger wird',
    'Envoie-moi chaque lundi les nouvelles',
    'Mándame todos los lunes las noticias',
    'Mandami ogni lunedì le notizie',
    'Me manda as notícias todos os dias',
    'Stuur me elke maandag het nieuws',
    '每周五给我发新论文',
    '毎週金曜にニュースを送って',
    '매주 금요일에 뉴스 보내줘',
  ])('hears a job in "%s"', (text) => {
    expect(asksForJob(text)).toBe(true);
  });

  it.each([
    'Every Friday I work from home',
    'My boss tells me every day what to do',
    'Never send me prices every day',
    'Tell me when you are not sure',
    'Send me the summary',
    'Always answer in German',
    'Ich arbeite jeden Freitag zu Hause',
    '我每周五在家工作',
  ])('hears none in "%s"', (text) => {
    expect(asksForJob(text)).toBe(false);
  });
});

describe('asksToRemember', () => {
  it.each(REMEMBER)('hears a request in "%s"', (text) => {
    expect(asksToRemember(text)).toBe(true);
  });

  it.each(NOT_REMEMBER)('hears none in "%s"', (text) => {
    expect(asksToRemember(text)).toBe(false);
  });

  it('is no request for a reminder', () => {
    expect(REMEMBER.filter(asksForReminder)).toEqual([]);
  });
});

describe('asksToForget', () => {
  it.each(FORGET)('hears a request in "%s"', (text) => {
    expect(asksToForget(text)).toBe(true);
    expect(asksToRemember(text)).toBe(false);
  });

  it.each(NOT_FORGET)('hears none in "%s"', (text) => {
    expect(asksToForget(text)).toBe(false);
  });

  it('knows a request for all notes', () => {
    for (const text of [
      'Forget everything',
      'Delete all my notes',
      'Vergiss alles über Lena',
      'Supprime toutes les notes',
      'Borra todas las notas',
      'Verwijder alle notities',
      '把所有笔记都删除',
      'メモを全部消して',
      '메모를 모두 지워 줘',
      '메모 다 지워 줘',
      'Wipe all notes',
      'Delete my notes. All of them.',
    ]) {
      expect(asksToForgetAll(text), text).toBe(true);
    }
    expect(FORGET.filter(asksToForgetAll)).toEqual([]);
    for (const text of [
      'Tell me everything about Rome',
      'Forget the car. Tell me all about Rome.',
      'Vergiss das. Zeig mir alle Termine',
      '이 메모는 지워 줘. 나는 서울에 산다 ',
    ]) {
      expect(asksToForgetAll(text), text).toBe(false);
    }
  });
});

describe('asksNotToRemember', () => {
  it.each([
    "Please don't save this, but I am in therapy",
    'Do not remember this: my address is Hauptstr. 5',
    'Off the record: I want to quit my job',
    "I'm looking for a job. Don't write that down!",
    'Merk dir das nicht, ich suche einen neuen Job',
    'Speicher das bitte nicht.',
    'Can you please not save this?',
    "I'd rather you didn't save that",
    'Ne retiens pas ça, je cherche un autre travail',
    'No guardes esto: busco otro trabajo',
    'Non salvarlo',
    'Onthoud dit niet, ik ben ziek',
    '别记住这个，我想辞职',
    'これは覚えないで。転職したい',
    '이거 기억하지 마. 이직하고 싶어',
  ])('hears it in "%s"', (text) => {
    expect(asksNotToRemember(text)).toBe(true);
    expect(asksToRemember(text)).toBe(false);
  });

  it.each([
    "I don't remember that",
    "Don't remember this? You told me",
    "Don't keep this short",
    "Don't save this for Friday, do it today",
    'Do not forget this',
    'Remember this',
    'Merk dir das',
    'Merk dir, dass ich das nicht mag',
    'Ich habe mir das nicht gemerkt',
    '别忘记这个',
  ])('does not hear it in "%s"', (text) => {
    expect(asksNotToRemember(text)).toBe(false);
  });
});

describe('a long message', () => {
  it('is read whole, in little time', () => {
    const long = 'Then we went on to the next town and ate there. '.repeat(2_000);
    const started = performance.now();
    expect(asksForReminder(long)).toBe(false);
    expect(asksForReminder(`${long} Remind me at 5 to call mum.`)).toBe(true);
    expect(asksToRemember('remind '.repeat(20_000))).toBe(false);
    expect(performance.now() - started).toBeLessThan(5_000);
  });

  it('of nothing asks for nothing', () => {
    for (const text of ['', '  ', '...', '🙂', '?']) {
      expect(asksForReminder(text) || asksToRemember(text)).toBe(false);
    }
  });
});
