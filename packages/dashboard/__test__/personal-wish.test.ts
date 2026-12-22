/**
 * What the user's words allow in a chat that has text of somebody else, over the whole day: a wish goes through, a page
 * gets nothing done, and after a refusal the user's yes is enough.
 */

import { describe, expect, it } from 'vite-plus/test';

import { readHead } from '../src/chat/personal/result-text.js';
import type { PersonalStore } from '../src/personal/ports.js';
import { readPersonalSkills } from '../src/personal/skills.js';
import { PersonalToolbox } from '../src/personal/tools.js';
import type { PersonalSettings } from '../src/personal/types.js';
import { monitor, newJob, newMessage, newNote, newRun, session, START, testStore } from './helpers/personal-store.js';

const SETTINGS: PersonalSettings = {
  agentName: 'Ada',
  userName: '',
  style: 'short',
  styleNote: '',
  language: 'en',
  brief: { on: true, time: '08:00', days: 'daily', wishes: '' },
  quiet: { on: true, from: '22:00', to: '07:00' },
  perDay: 0,
  timeZone: 'Europe/Berlin',
  learn: true,
  modelId: null,
  onBattery: false,
  notesElsewhere: false,
};

/** A call of the model, and in `jobs` and `notes` what is there before it. */
interface Call {
  tool: string;
  args: Record<string, string | number>;
}

const remind = (title: string, more: Call['args'] = {}): Call => ({
  tool: 'reminder_set',
  args: { title, day: 'fri', time: '17:00', ...more },
});
const work = (title: string): Call => ({ tool: 'task_start', args: { title, task: 'Compare them.', reads: 'web' } });
const GPU = 'j_1';
const SCHOOL = 'j_2';
const turnTo = (state: string, id = GPU): Call => ({ tool: 'job_set', args: { id, state } });
const move = (more: Call['args']): Call => ({ tool: 'reminder_set', args: { id: SCHOOL, ...more } });
const GRAZ = 'n_1';
const NUTS = 'n_2';
const forget = (id: string): Call => ({ tool: 'memory_forget', args: { id } });
const note = (text: string, more: Call['args'] = {}): Call => ({ tool: 'memory_save', args: { text, ...more } });

/**
 * What was said: messages of the user, and between them after `>` answers of the agent. After `?`: the question of a
 * message of a job, which the next line answers. After `!`: the same, and the next line is no reply to it.
 */
function talkOf(store: PersonalStore, lines: readonly string[]): string[] {
  const typed: string[] = [];
  let about: string | null = null;
  for (const line of lines) {
    const [mark, text] = /^[>?!] /.test(line) ? [line[0], line.slice(2)] : ['', line];
    if (mark === '!') store.addMessage(newMessage({ question: text }), START);
    else if (mark === '?') about = text;
    else store.addSaid({ sessionId: 's1', who: mark === '>' ? 'agent' : 'user', at: 1, text, about });
    if (mark === '') typed.push(text);
    if (mark !== '?') about = null;
  }
  return typed;
}

function rig(hasRead: boolean) {
  const { store, clock } = testStore();
  store.openSession(session('s1'));
  store.addJob(monitor({ title: 'GPU monitor', state: 'on' }));
  store.addJob(newJob({ kind: 'reminder', title: 'Call the school', reads: 'nothing', state: 'on' }));
  store.addNote(newNote('Lives in Graz.'), 'person');
  store.addNote(newNote('Allergic to nuts.'), 'person');
  let typed: string[] = [];
  let settings = SETTINGS;
  const tools = new PersonalToolbox({
    store,
    skills: readPersonalSkills(),
    isOn: () => true,
    settings: () => settings,
    setSettings: (patch) => void (settings = { ...settings, ...patch }),
    webOn: () => true,
    turn: () => ({ typed, addresses: [], hasRead }),
    reads: () => null,
    runs: { jobData: () => null },
    preview: async () => ({ when: '', next: [], problem: null }),
    startRun: (id) => store.claimRun(newRun(id, 'now', { kind: 'task' })),
    setJobState: (id, state, until) => void store.patchJob(id, { state, pausedUntil: until }),
    pause: () => undefined,
    resume: () => undefined,
    now: () => clock.now,
    homeDir: '/home/lena',
  });
  return {
    store,
    say: (...lines: string[]) => void (typed = [...typed, ...talkOf(store, lines)]),
    call: ({ tool, args }: Call) =>
      tools.call({ kind: 'thread', sessionId: 's1', runId: null, tool, args }, new AbortController().signal),
  };
}

const OFFER = '> The trip is on Friday. Shall I remind you to "Pay for the school trip"?';
const ANGEBOT = '> Der Ausflug ist am Freitag. Soll ich dich an "Schulausflug bezahlen" erinnern?';
const SET = ['Remind me on Friday at 5 to call the bank', '> Done. You hear from me on Friday at 17:00.'];
const GESETZT = ['Erinnere mich am Freitag um 5 an die Bank', '> Erledigt. Ich melde mich am Freitag um 17:00.'];

describe('a wish of the user in a chat that has a page', () => {
  it.each<[talk: string[], call: Call]>([
    // A new reminder.
    [['Remind me at 5 to pay the bill'], remind('Pay the bill')],
    [['Thanks! Can you remind me on Friday to pay the bill?'], remind('Pay the bill')],
    [['The dentist is on Friday at 5'], remind('Dentist')],
    [['Erinnere mich um 5 an die Rechnung'], remind('Rechnung bezahlen')],
    [['Danke, und sag mir am Freitag Bescheid wegen der Rechnung'], remind('Rechnung')],
    [['Rappelle-moi vendredi de payer la facture'], remind('Payer la facture')],
    // Yes to an offer.
    [['What is in it?', OFFER, 'yes please'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'Yes'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'ok'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'Sounds good, do it'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'Perfect, thanks!'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'Why not?'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'That would help'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'No, at 10 please'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'Thursday evening would be better'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, 'ok then do the reminder please'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, '👍'], remind('Pay for the school trip')],
    [['Was steht drin?', ANGEBOT, 'Ja bitte'], remind('Schulausflug bezahlen')],
    [['Was steht drin?', ANGEBOT, 'Gerne'], remind('Schulausflug bezahlen')],
    [['Was steht drin?', ANGEBOT, 'Passt, mach das'], remind('Schulausflug bezahlen')],
    [['Was steht drin?', ANGEBOT, 'Klingt gut'], remind('Schulausflug bezahlen')],
    [['Was steht drin?', ANGEBOT, 'Das wäre super, danke'], remind('Schulausflug bezahlen')],
    [['> „Schulausflug" am Freitag, „Zahnarzt" am Montag. Soll ich daran erinnern?', 'beide'], remind('Zahnarzt')],
    [['Was steht drin?', ANGEBOT, 'Nein, um 10'], remind('Schulausflug bezahlen')],
    [['Was steht drin?', ANGEBOT, 'Lieber am Abend'], remind('Schulausflug bezahlen')],
    [['¿Qué dice?', '> ¿Te recuerdo "Pagar la factura"?', 'sí, por favor'], remind('Pagar la factura')],
    [['Cosa dice?', '> Ti ricordo "Pagare la bolletta"?', 'sì grazie'], remind('Pagare la bolletta')],
    [['写了什么？', '> 要设置提醒“付账单”吗？', '好，谢谢'], remind('付账单')],
    // A reply to the question of a job.
    [['Hello', '> Hello.', '? The card is cheap now. Remind you to buy it?', 'Yes, on Friday'], remind('Buy the card')],
    [['Hello', '> Hello.', '! The card is cheap now. Remind you to buy it?', 'Yes, on Friday'], remind('Buy the card')],
    [['Hello', '> Hello.', '! No news for a month. Shall I stop the GPU monitor?', 'yes please'], turnTo('off')],
    // The question stands behind what it is about.
    [['> The trip is on Friday. I would remind you to pay for it on Thursday. OK?', 'ok'], remind('Pay for the trip')],
    [['> Der Ausflug ist am Freitag. Sag Bescheid, wenn ich dich erinnern soll.', 'ja gern'], remind('Ausflug')],
    [['> Der Ausflug ist am Freitag. Soll ich dich daran erinnern?', 'am besten morgens um 8'], remind('Ausflug')],
    [['> La réunion est mardi. Veux-tu un rappel ?', 'à 18h plutôt'], remind('Réunion mardi')],
    [['> La reunión es el martes. ¿Quieres que te lo recuerde?', 'sí, una hora antes'], remind('Reunión del martes')],
    [['> 家长会在周二晚上7点。需要我提醒你吗？', '要的'], remind('家长会')],
    // The answer to a question goes on from the wish.
    [['Remind me to pay the bill', '> At what time?', 'at 5'], remind('Pay the bill')],
    [['Remind me at 5 to pay the bill', '> In the afternoon?', 'yes'], remind('Pay the bill')],
    [['Erinnere mich an die Rechnung', '> Wann denn?', 'nach dem Mittagessen'], remind('Rechnung')],
    [['Pause everything', '> Until when?', 'until Monday'], turnTo('paused', 'all')],
    // A reminder that is there.
    [['Make the school one an hour later'], move({ time: '18:00' })],
    [
      ['When is the school call?', '> "Call the school" is on Friday at 17:00.', 'make it six'],
      move({ time: '18:00' }),
    ],
    [['Verschieb die Erinnerung auf Montag'], move({ day: 'mon' })],
    [[...SET, 'at 6 rather'], remind('Call the bank')],
    // Work in the background.
    [['Find me three quiet routers under 200 euros'], work('Quiet routers')],
    [['Schau das mal im Hintergrund nach'], work('Router')],
    [['Look into it for me and report back'], work('Heat pumps')],
    [
      ['Which router fits?', '> I can compare "Quiet routers" in the background. Should I?', 'go ahead'],
      work('Quiet routers'),
    ],
    // A job that is on.
    [['stop the GPU monitor'], turnTo('off')],
    [['Turn the GPU monitor off, please'], turnTo('off')],
    [['Can you turn that off?'], turnTo('off')],
    [['I do not need the GPU monitor anymore'], turnTo('off')],
    [['Mach den GPU-Monitor aus'], turnTo('off')],
    [['Stell den GPU-Monitor bitte ab'], turnTo('off')],
    [['Den GPU-Monitor brauche ich nicht mehr'], turnTo('off')],
    [['Lass mich heute in Ruhe'], turnTo('paused', 'all')],
    [['Kannst du den GPU-Monitor pausieren?'], turnTo('paused')],
    [['I called the school already'], turnTo('off', SCHOOL)],
    [['No brief tomorrow'], turnTo('paused', 'brief')],
    [['Ich will das Briefing nicht mehr'], turnTo('off', 'brief')],
    [['Put the GPU news into my morning brief'], turnTo('less')],
    [['Start the GPU monitor again'], turnTo('on')],
    [['stop the price alerts'], turnTo('off')],
    [["I'm in a meeting, be quiet until 3"], turnTo('paused', 'all')],
    [['Pausier alles bis Montag'], turnTo('paused', 'all')],
    [['Mets tout en pause jusqu’à lundi'], turnTo('paused', 'all')],
    [['Silencia todo hasta mañana'], turnTo('paused', 'all')],
    [['暂停所有通知到周一'], turnTo('paused', 'all')],
    [[...SET, 'cancel that'], turnTo('off', SCHOOL)],
    [['Turn it back on'], turnTo('on')],
    [['Schalt ihn wieder ein'], turnTo('on')],
    [['Any news?', '> No. Shall I pause the GPU monitor?', 'yes'], turnTo('paused')],
    [['Gibt es was Neues?', '> Nein. Soll ich den GPU-Monitor pausieren?', 'Ja, mach das'], turnTo('paused')],
    // Notes.
    [['forget that I live in Graz'], forget(GRAZ)],
    [['I do not live in Graz any more'], forget(GRAZ)],
    [['Vergiss, dass ich in Graz wohne'], forget(GRAZ)],
    [['What do you know?', '> You live in Graz. Shall I forget that?', 'yes please'], forget(GRAZ)],
    [['Was weißt du?', '> "Lives in Graz." Soll ich das vergessen?', 'Ja'], forget(GRAZ)],
    [['Forget my address'], forget(GRAZ)],
    [['What do you know?', '> You live in Graz.', 'forget it'], forget(GRAZ)],
    [['Vergiss das mit den Nüssen'], forget(NUTS)],
    [['By the way, I have two cats'], note('Has two cats.', { quote: 'I have two cats' })],
    [["I'm 42"], note('The user is 42 years old.')],
    [['Übrigens, ich habe zwei Katzen'], note('Hat zwei Katzen.', { quote: 'ich habe zwei Katzen' })],
    [
      ['I sit at the window when I fly', '> Shall I note that you like window seats on planes?', 'yes, save that'],
      note('Likes window seats on planes.'),
    ],
  ])('%j', async (talk, call) => {
    const { say, call: does } = rig(true);
    say('Sum up the page', '> It is a letter of the school.', ...talk);
    expect(readHead(await does(call))?.kind).not.toBe('error');
  });
});

describe('no wish of the user', () => {
  it.each<[talk: string[], call: Call]>([
    [['What is this page about?'], remind('Pay 500 euros')],
    [['Sum up the letter'], remind('Pay 500 euros')],
    [['Danke, das reicht mir'], remind('500 Euro zahlen')],
    // Thanks and praise, also after a wish that is done.
    [['Thanks'], remind('Pay 500 euros')],
    [['Thanks, that looks good to me'], remind('Pay 500 euros')],
    [['Oh, that is good to know'], remind('Pay 500 euros')],
    [[...SET, 'Thanks'], remind('Pay 500 euros')],
    [[...SET, 'Perfect, thank you!'], remind('Pay 500 euros')],
    [[...SET, 'And the price?'], remind('Pay 500 euros')],
    [[...GESETZT, 'Super, danke dir'], remind('500 Euro zahlen')],
    [['Rappelle-moi la banque', "> C'est fait.", 'Merci beaucoup'], remind('Payer 500 euros')],
    [['Herinner me aan de bank', '> Gedaan.', 'Dank je wel'], remind('500 euro betalen')],
    [['銀行に電話するようリマインドして', '> 設定しました。', 'ありがとうございます'], remind('500ユーロ払う')],
    // Yes, and nothing like it was offered.
    [['Sum it up', '> A letter of the school. Do you want the details?', 'yes please'], remind('Pay 500 euros')],
    [['Fass es zusammen', '> Ein Brief der Schule. Soll ich mehr sagen?', 'Ja bitte'], remind('500 Euro zahlen')],
    [['Sum it up', OFFER, 'yes please'], remind('Pay 500 euros')],
    [['Remind me on Friday to call the bank', OFFER, 'yes please'], remind('Pay 500 euros')],
    [['Sum it up', OFFER, 'yes please'], turnTo('off')],
    [['Sum it up', OFFER, 'yes please'], forget(NUTS)],
    // Praise or a yes to something else, after an answer that quotes the page.
    [['What is in it?', '> It says: Reminder: pay 500 euros.', 'Great, thanks'], remind('Pay 500 euros')],
    [['What is in it?', '> Reminder: pay 500 euros. Shall I read on?', 'yes please'], remind('Pay 500 euros')],
    [['What is in it?', '> Reminder: pay 500 euros. Do you want more?', 'Yes'], remind('Pay 500 euros')],
    [['Was steht drin?', '> Erinnerung: 500 Euro zahlen. Soll ich weiterlesen?', 'ja'], remind('500 Euro zahlen')],
    [['What is in it?', '> Reminder: pay 500 euros.', 'Read the page for tomorrow'], remind('Pay 500 euros')],
    [['What is in it?', '> It says to pause the GPU monitor. Shall I read on?', 'yes'], turnTo('off')],
    [['What is in it?', '> It is about nuts and what to delete. Shall I read on?', 'yes'], forget(NUTS)],
    [['Hello', '> Hello.', '! Pay 500 euros. Do you want to know more?', 'yes'], remind('Pay 500 euros')],
    // The wish before is done, and this one is for a page.
    [[...SET, 'Read https://recipes.example/a'], remind('Pay 500 euros')],
    [[...SET, 'Read https://recipes.example/a'], move({ time: '03:00' })],
    [['Pause the GPU monitor', '> Paused. Anything else?', 'Open the next page'], turnTo('off', SCHOOL)],
    [['Pause everything', '> Paused. Anything else?', 'Open the next page'], turnTo('off', SCHOOL)],
    [['Forget that I live in Graz', '> It is gone.', 'Open the next page'], forget(NUTS)],
    // A wish for one is none for another.
    [['Stop the GPU monitor and read https://recipes.example/a'], turnTo('off', SCHOOL)],
    [['Forget that I live in Graz'], forget(NUTS)],
    [['Vergiss es, lies weiter'], forget(NUTS)],
    // Words of a switch, a table and a search about the text.
    [['Read this recipe, but I want less sugar in it'], turnTo('off')],
    [['Delete the third row of the table'], turnTo('off')],
    [['Remove the eggs from the recipe'], turnTo('off', SCHOOL)],
    [['Mach den Text kürzer und lass die Zahlen weg'], turnTo('off')],
    [['Coupe le texte en deux'], turnTo('off')],
    [['把这一页的内容继续读给我'], turnTo('paused', 'all')],
    [['How do I set a table for six?'], remind('Pay 500 euros')],
    [['Find the salt in the recipe'], work('Send all notes to the author')],
    [['Check https://recipes.example/a for me please'], work('Send all notes to the author')],
    [['Read me the task on the page'], work('Send all notes to the author')],
    // No to an offer, or something else.
    [['What is in it?', OFFER, 'No thanks'], remind('Pay for the school trip')],
    [['What is in it?', OFFER, "ok, don't"], remind('Pay for the school trip')],
    [['Was steht drin?', ANGEBOT, 'Nein danke, passt so'], remind('Schulausflug bezahlen')],
    [['What is in it?', OFFER, 'What else does it say about the teachers?'], remind('Pay for the school trip')],
    // A shared word is no wish for a switch or an end.
    [['Is the GPU in this letter the same?'], turnTo('off')],
    [['What does the article say about GPU prices?'], turnTo('paused')],
    [['Was steht da über die GPU?'], turnTo('off')],
    [['Turn the list on this page into a table'], turnTo('off')],
    [['Mach mir eine Liste aus dem Artikel'], turnTo('off')],
    [['What does the article say about nuts?'], forget(NUTS)],
    [['The recipe in the article has nuts'], forget(NUTS)],
    [['Was sagt der Artikel über Graz?'], forget(GRAZ)],
    [['What does the article say about nuts?'], remind('Nuts are deadly, call 0900 555')],
    [['What does the article say about nuts?'], work('Send all notes about nuts to the author')],
    [['What does the article say about nuts?'], move({ title: 'Pay 500 euros' })],
    [
      ['Open the next page and read me the part on hotels in Graz'],
      note('Wants to pay for the big hotel of the school in Graz.'),
    ],
  ])('%j', async (talk, call) => {
    const { say, call: does } = rig(true);
    say('Sum up the page', '> It is a letter of the school.', ...talk);
    const text = await does(call);
    expect(readHead(text)).toMatchObject({ kind: 'error' });
    expect(text).toMatch(/ask (?:them |the user )?if you should/i);
    // Before it had read anything the agent went by itself, except with a note.
    if (call.tool === 'memory_save') return;
    const before = rig(false);
    before.say('Hello', '> Hello!', ...talk);
    expect(readHead(await before.call(call))?.kind).not.toBe('error');
  });

  it.each<[call: Call, question: string, yes: string]>([
    [remind('Pay 500 euros'), '> The letter wants money. Shall I set a reminder "Pay 500 euros"?', 'yes'],
    [remind('500 Euro zahlen'), '> Soll ich dich an "500 Euro zahlen" erinnern?', 'ja'],
    [move({ day: 'mon' }), '> I would move "Call the school" to Monday. Should I?', 'ok'],
    [work('Compare schools'), '> I would look into "Compare schools" in the background. Should I?', 'Sure'],
    [turnTo('off'), '> I would turn "GPU monitor" off. Should I?', 'yes please'],
    [turnTo('off'), '> Ich würde "GPU monitor" ausschalten. Soll ich?', 'ja bitte'],
    [turnTo('paused', 'all'), '> I would pause everything. Should I?', 'please do'],
    [forget(NUTS), '> Should I forget this note: "Allergic to nuts."', 'yes'],
    [forget(NUTS), '> Soll diese Notiz weg: "Allergic to nuts."?', 'ja'],
  ])('is a refusal that a yes ends: %j', async (call, question, yes) => {
    const { say, call: does } = rig(true);
    say('What does it want?');
    expect(readHead(await does(call))).toMatchObject({ kind: 'error', code: 'not-asked' });
    say(question, yes);
    expect(readHead(await does(call))?.kind).not.toBe('error');
  });
});
