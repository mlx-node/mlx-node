/** Which typed sentences ask for a reminder or to remember something, and which only talk about it. */

import { describe, expect, it } from 'vite-plus/test';

import { asksForReminder, asksToRemember } from '../src/personal/intent-words.js';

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
];

const NOT_REMEMBER = [
  'Do you remember my sister?',
  'I remember that day well',
  'Remember when we talked about Rome?',
  'Remember that film we saw?',
  'Can you remember what I said yesterday?',
  "I can't remember my password",
  "I don't remember that",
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
