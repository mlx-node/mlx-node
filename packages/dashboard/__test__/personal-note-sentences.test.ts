/**
 * Real sentences in eight languages, and what a note may make of them: which are saved, which are refused, which take
 * the place of an old note and which stand beside it. Both `memory_save` and the memory writer decide by these checks.
 */

import { describe, expect, it } from 'vite-plus/test';

import { noteDoubt, noteEvidence, writerEvidence } from '../src/personal/evidence.js';
import { makesNeedless, mayEnd, mayReplace } from '../src/personal/two-notes.js';
import { sentencesOf } from '../src/personal/words.js';

type Row = readonly [said: string, note: string];

/** The words of the user carry the note. */
const SAVED: Row[] = [
  // English
  ['I am allergic to nuts', 'The user is allergic to nuts.'],
  ["I'm vegetarian, not vegan", 'The user is vegetarian.'],
  ['I do not eat meat', 'The user is vegetarian and eats no meat.'],
  ['I never eat fish', 'The user does not eat fish.'],
  ["I can't stand coriander", 'The user hates coriander.'],
  ['I stopped eating meat', 'The user does not eat meat.'],
  ['I stopped smoking last year', 'The user stopped smoking last year.'],
  ["I'm not only vegetarian but also allergic to nuts", 'The user is vegetarian.'],
  ["I couldn't live without coffee", 'The user drinks a lot of coffee.'],
  ['Can you remember that I hate nuts?', 'The user hates nuts.'],
  ['Could you keep in mind that Lena is allergic to nuts?', 'Lena is allergic to nuts.'],
  ['Did you know that I play chess?', 'The user plays chess.'],
  ["Don't forget that I am vegetarian", 'The user is vegetarian.'],
  ['Lena is allergic to nuts, what can I cook?', 'Lena is allergic to nuts.'],
  ['What can I cook for Lena, who is allergic to nuts?', 'Lena is allergic to nuts.'],
  ['What can I give my daughter Mia, she turns seven on Friday?', "The user's daughter Mia turns seven on Friday."],
  ["Lena can't eat nuts, right?", 'Lena cannot eat nuts.'],
  ['Am I late? I live in Graz.', 'The user lives in Graz.'],
  ['Is there a cake without nuts for my daughter Mia?', "Mia is the user's daughter."],
  ["No I'm vegetarian", 'The user is vegetarian.'],
  ['I work in Vienna but I do not live there', 'The user works in Vienna.'],
  ['I hate it when people call before nine, so please never do that', 'The user hates calls before nine.'],
  ['I’m not a morning person', 'The user is not a morning person.'],
  ['I have no children', 'The user has no children.'],
  ["I don't have a car", 'The user has no car.'],
  ["I don't drink alcohol, coffee is fine", 'The user drinks coffee.'],
  ['I do not like tea, I like coffee', 'The user likes coffee.'],
  ['I don’t like tea but I like coffee', 'The user prefers coffee to tea.'],
  ['My sister Lena, who does not eat nuts, visits on Friday', 'Lena visits on Friday.'],
  ['Lena is allergic to nuts so she never eats cake', 'Lena is allergic to nuts.'],
  ['It is not a problem that Lena is allergic to nuts', 'Lena is allergic to nuts.'],
  ['You may not know it, but I am vegetarian', 'The user is vegetarian.'],
  ["I've never told you: I am allergic to nuts", 'The user is allergic to nuts.'],
  ['Why is it that I never sleep well?', 'The user does not sleep well.'],
  ['How do I cook pasta? I have no salt at home', 'The user has no salt at home.'],
  ['Can you find a restaurant in Graz? I live there.', 'The user lives in Graz.'],
  ['Where can I buy a gift for my son Tom who turns 7?', 'Tom, the son of the user, turns 7.'],
  ['Would you recommend a book for my daughter? She loves horses.', "The user's daughter loves horses."],
  ['Is it ok if I pay late? My salary comes on the 5th', 'The salary of the user comes on the 5th.'],
  ['Isn’t it nice that I got the job at Example Corp?', 'The user got a job at Example Corp.'],
  ['Should I wear a coat? I am always cold', 'The user is always cold.'],
  ['Is my flight LH 400 on Friday late?', 'The user has flight LH 400 on Friday.'],
  ['Remind me, my dentist is Dr. Huber', 'The dentist of the user is Dr. Huber.'],
  ['my dog is called Bo ok?', 'The dog of the user is called Bo.'],
  ['do you have a recipe without eggs, since Lena is allergic', 'Lena is allergic to eggs.'],
  ['What do you think of my car, a red Fiat Panda?', 'The user has a red Fiat Panda.'],
  ['Is Rome worth it in January? I go there with Lena on the 5th', 'The user goes to Rome with Lena on the 5th.'],
  ['could you write to Anna, my boss?', "Anna is the user's boss."],
  ['Will my mother like this? She collects stamps.', "The user's mother collects stamps."],
  ['Do I need a visa for Japan? I have a German passport', 'The user has a German passport.'],
  ['What should I cook, given that I do not eat meat?', 'The user does not eat meat.'],
  ['Which wine goes with fish, as I never drink red wine?', 'The user never drinks red wine.'],
  ['no coffee for me, I drink tea', 'The user drinks tea.'],
  ["I'd rather not fly, I take the train", 'The user takes the train and does not fly.'],
  ['Not a fan of mushrooms', 'The user does not like mushrooms.'],
  ['Mushrooms are not my thing', 'The user does not like mushrooms.'],
  ['I am a vegetarian. Not a vegan!', 'The user is a vegetarian.'],
  ['I no longer live in Vienna but in Graz', 'The user lives in Graz.'],
  ['I live in Graz, not in Vienna', 'The user lives in Graz.'],
  ['I live not in Vienna but in Graz', 'The user lives in Graz.'],
  ['Without my glasses I see nothing', 'The user wears glasses.'],
  ['I work without breaks until 6 pm', 'The user works until 18:00.'],
  ['We have two kids and no pets', 'The user has two kids.'],
  ['We have no pets and two kids', 'The user has two kids.'],
  [
    "What's up? Just so you know, my flight LH 400 leaves Friday at 10",
    'The flight LH 400 of the user leaves on Friday at 10.',
  ],
  ["I don't have time on Mondays, I go to the gym then", 'The user goes to the gym on Mondays.'],
  ["I'm not available on Mondays because I have yoga", 'The user has yoga on Mondays.'],
  ["We aren't married, Tom is my boyfriend", 'Tom is the boyfriend of the user.'],
  ['Do you see why I need quiet? I work nights.', 'The user works nights.'],
  ['is there anything on in Bonn tonight? we live here since May', 'The user has lived in Bonn since May.'],
  ["Isn't it my turn? I play chess with Paul on Sundays", 'The user plays chess with Paul on Sundays.'],
  ["It's Graz, not Vienna, where I live", 'The user lives in Graz.'],
  ["I'm Ada. Who are you?", 'The name of the user is Ada.'],
  ['Can I eat this? I have a nut allergy', 'The user has a nut allergy.'],
  ['What can I eat with my nut allergy?', 'The user has a nut allergy.'],
  ['Any ideas for the birthday of my son Tom on 5 May?', "The birthday of Tom, the user's son, is on 5 May."],
  ['Where do I park my van near the office in Bonn?', 'The user has a van and an office in Bonn.'],
  ["What time is it in Lima, where my wife's family lives?", "The family of the user's wife lives in Lima."],
  ['Is this ok for a vegetarian like me?', 'The user is a vegetarian.'],
  ['I do my shopping on Saturdays', 'The user goes shopping on Saturdays.'],
  ['Is Saturday ok? I do my shopping then', 'The user goes shopping on Saturday.'],
  ["My boss Ina doesn't like long mails", 'Ina, the boss of the user, prefers short mails.'],
  ["My boss Ina doesn't like long mails", 'Ina, the boss of the user, does not like long mails.'],
  ['I never said that I hate fish, I just prefer meat', 'The user prefers meat.'],
  ['There is no meat I like more than lamb', 'The user likes lamb.'],
  ['My train leaves at 7 every day, so do not schedule calls before 8', 'The train of the user leaves at 7.'],
  ['Have a look at my garden plan: tomatoes on the left', 'The user has a garden with tomatoes.'],
  ['Can you book it for me and my wife Anna?', "Anna is the user's wife."],
  ['What about Paul? He is my new flatmate.', "Paul is the user's new flatmate."],
  ['Does it matter that I am left-handed?', 'The user is left-handed.'],
  ['Is there a way to work from Lisbon while my company sits in Berlin?', "The user's company sits in Berlin."],
  ["Isn't Lena my sister, after all? Just kidding. Lena is my sister", "Lena is the user's sister."],
  ['Tom works at Bosch, not at Siemens', 'Tom works at Bosch.'],
  ['My neighbour Tom speaks no English', 'Tom is a neighbour of the user.'],
  ['My neighbour Tom does not speak English', 'Tom is a neighbour of the user.'],
  ['You may not know it, but I am vegetarian', 'The user is vegetarian.'],
  ['Is my flight LH 400 on Friday late?', 'The user has flight LH 400 on Friday.'],
  ['I work nights', 'The user works at night.'],
  ['Can my dog Bo eat grapes?', 'The user has a dog called Bo.'],
  ['Does my dog Bo need a passport for Italy?', 'The user has a dog called Bo.'],
  ['Do I need a jacket when I go to Oslo on Friday?', 'The user goes to Oslo on Friday.'],
  ['What do I wear when I run a marathon in October?', 'The user runs a marathon in October.'],
  ['Have I told you that I am diabetic?', 'The user is diabetic.'],
  // German
  ['Meine Schwester Lena mag keine Nüsse, was kann ich kochen?', 'Lena mag keine Nüsse.'],
  ['Ich bin gegen Nüsse allergisch', 'Der Nutzer ist gegen Nüsse allergisch.'],
  ['Vergiss nicht, dass ich Vegetarier bin', 'Der Nutzer ist Vegetarier.'],
  ['Ich esse kein Fleisch', 'Der Nutzer isst kein Fleisch.'],
  ['Kannst du dir merken, dass ich in Graz wohne?', 'Der Nutzer wohnt in Graz.'],
  ['Wusstest du, dass ich Schach spiele?', 'Der Nutzer spielt Schach.'],
  ['Was koche ich für Lena, die gegen Nüsse allergisch ist?', 'Lena ist gegen Nüsse allergisch.'],
  ['Ich trinke Kaffee, aber nicht nach 16 Uhr', 'Der Nutzer trinkt keinen Kaffee nach 16 Uhr.'],
  ['Ich mag nicht nur Tee, sondern auch Kaffee', 'Der Nutzer mag Tee und Kaffee.'],
  ['Ich habe keine Haustiere und zwei Kinder', 'Der Nutzer hat zwei Kinder.'],
  ['Ich wohne nicht in Wien, sondern in Graz', 'Der Nutzer wohnt in Graz.'],
  ['Ich wohne in Graz und nicht in Wien', 'Der Nutzer wohnt in Graz.'],
  ['Meine Frau heißt Anna, nicht Anne', 'Die Frau des Nutzers heißt Anna.'],
  ['Kein Problem, ich bin Vegetarier', 'Der Nutzer ist Vegetarier.'],
  ['Ich kann ohne Kaffee nicht arbeiten', 'Der Nutzer braucht Kaffee zum Arbeiten.'],
  ['Wie heißt das Restaurant in Graz? Ich wohne dort um die Ecke', 'Der Nutzer wohnt in Graz.'],
  ['Kannst du mir helfen? Meine Tochter Mia hat am Freitag Geburtstag', 'Mia hat am Freitag Geburtstag.'],
  [
    'Hast du eine Idee für den Geburtstag meiner Tochter Mia am Freitag?',
    'Mia, die Tochter des Nutzers, hat am Freitag Geburtstag.',
  ],
  ['Ist es schlimm, dass ich kein Fleisch esse?', 'Der Nutzer isst kein Fleisch.'],
  ['Was schenke ich meinem Mann Peter, er liebt Uhren?', 'Peter, der Mann des Nutzers, liebt Uhren.'],
  ['Kann ich als Vegetarier das essen?', 'Der Nutzer ist Vegetarier.'],
  ['Gibt es in Graz ein gutes Yogastudio? Ich gehe dienstags zum Yoga', 'Der Nutzer geht dienstags zum Yoga.'],
  ['Ich habe am Montag keine Zeit, da gehe ich zum Yoga', 'Der Nutzer geht am Montag zum Yoga.'],
  ['Mein Chef heißt nicht Meier, sondern Maier', 'Der Chef des Nutzers heißt Maier.'],
  ['Wir fahren nicht mehr in den Urlaub nach Rom, sondern nach Wien', 'Der Nutzer fährt in den Urlaub nach Wien.'],
  ['Tom arbeitet bei Bosch, nicht bei Siemens', 'Tom arbeitet bei Bosch.'],
  ['Mein Nachbar Tom spricht kein Englisch', 'Tom ist der Nachbar des Nutzers.'],
  ['Darf mein Hund Bo Trauben fressen?', 'Der Nutzer hat einen Hund namens Bo.'],
  // French
  ['Je suis végétarien', "L'utilisateur est végétarien."],
  ['Je ne mange pas de viande', "L'utilisateur ne mange pas de viande."],
  ["N'oublie pas que je suis végétarien", "L'utilisateur est végétarien."],
  ['Peux-tu retenir que je suis allergique aux noix ?', "L'utilisateur est allergique aux noix."],
  ['Que cuisiner pour Léna, qui est allergique aux noix ?', 'Léna est allergique aux noix.'],
  ["Je n'ai pas de voiture", "L'utilisateur n'a pas de voiture."],
  ["J'habite à Lyon, pas à Paris", "L'utilisateur habite à Lyon."],
  ['Je ne mange que des légumes', "L'utilisateur mange des légumes."],
  ['Tu peux me trouver un resto ? Je suis végétarien', "L'utilisateur est végétarien."],
  ['Pas de souci, je suis végétarien', "L'utilisateur est végétarien."],
  ['Est-ce que tu peux noter que je suis végétarien ?', "L'utilisateur est végétarien."],
  ['Je travaille à Lyon mais je ne vis pas là-bas', "L'utilisateur travaille à Lyon."],
  ['Ma voisine Anne ne parle pas anglais', "Anne est la voisine de l'utilisateur."],
  ['Mon fils Hugo peut-il prendre du sirop ?', "L'utilisateur a un fils, Hugo."],
  // Spanish
  ['Mi hermana Lena es alérgica a las nueces, ¿qué puedo cocinar?', 'Lena es alérgica a las nueces.'],
  ['Soy vegetariano', 'El usuario es vegetariano.'],
  ['No, soy vegetariano', 'El usuario es vegetariano.'],
  ['No como carne', 'El usuario no come carne.'],
  ['No olvides que soy alérgico a las nueces', 'El usuario es alérgico a las nueces.'],
  ['¿Puedes recordar que vivo en Sevilla?', 'El usuario vive en Sevilla.'],
  ['No vivo en Madrid sino en Sevilla', 'El usuario vive en Sevilla.'],
  ['Vivo en Sevilla, no en Madrid', 'El usuario vive en Sevilla.'],
  ['¿Sabías que soy vegetariano?', 'El usuario es vegetariano.'],
  ['¿Qué le regalo a mi hija Mia, que cumple 7 el viernes?', 'Mia, la hija del usuario, cumple 7 el viernes.'],
  ['Trabajo en Madrid pero no vivo allí', 'El usuario trabaja en Madrid.'],
  ['Mi vecino Tom no habla inglés', 'Tom es el vecino del usuario.'],
  ['¿Puede mi hija Ana comer miel?', 'El usuario tiene una hija, Ana.'],
  // Dutch
  ['Lena is allergisch voor noten, wat kan ik koken?', 'Lena is allergisch voor noten.'],
  ['Ik ben vegetariër', 'De gebruiker is vegetariër.'],
  ['Vergeet niet dat ik vegetariër ben', 'De gebruiker is vegetariër.'],
  ['Kun je onthouden dat ik in Gent woon?', 'De gebruiker woont in Gent.'],
  ['Ik eet geen vlees', 'De gebruiker eet geen vlees.'],
  ['Ik woon niet in Gent maar in Brugge', 'De gebruiker woont in Brugge.'],
  ['Geen probleem, ik ben vegetariër', 'De gebruiker is vegetariër.'],
  ['Wat geef ik mijn dochter Mia, die vrijdag jarig is?', 'Mia, de dochter van de gebruiker, is vrijdag jarig.'],
  ['Wat kan ik eten met mijn notenallergie?', 'De gebruiker heeft een notenallergie.'],
  ['Mag mijn hond Bram druiven eten?', 'De gebruiker heeft een hond, Bram.'],
  // Chinese
  ['我对坚果过敏', '用户对坚果过敏'],
  ['我不吃肉', '用户不吃肉'],
  ['你能记住我对坚果过敏吗？', '用户对坚果过敏'],
  ['我妹妹莉娜对坚果过敏，我能做什么菜？', '莉娜对坚果过敏'],
  ['我特别喜欢喝茶', '用户喜欢喝茶'],
  ['不过我喜欢喝茶', '用户喜欢喝茶'],
  ['我不住在北京，我住在上海', '用户住在上海'],
  ['我住在上海，不是北京', '用户住在上海'],
  ['没关系，我是素食者', '用户是素食者'],
  ['我是素食者，有什么推荐吗？', '用户是素食者'],
  ['你知道我对坚果过敏吗？', '用户对坚果过敏'],
  ['有没有适合我女儿米娅的礼物？她喜欢马', '米娅喜欢马'],
  ['我女儿米娅喜欢马，送什么好呢？', '米娅喜欢马'],
  ['我每天不到七点就起床', '用户七点前起床'],
  ['我周一没空，要去健身', '用户周一去健身'],
  ['像我这样的素食者能吃这个吗？', '用户是素食者'],
  ['我的邻居汤姆不会说英语', '汤姆是用户的邻居'],
  ['我的狗波波能吃葡萄吗？', '用户有一只狗叫波波'],
  // Japanese
  ['私はベジタリアンです', 'ユーザーはベジタリアンです'],
  ['ナッツは食べられません', 'ユーザーはナッツを食べられない'],
  ['私がベジタリアンだと覚えておいてくれますか？', 'ユーザーはベジタリアンです'],
  ['東京ではなく大阪に住んでいます', 'ユーザーは大阪に住んでいる'],
  ['大阪に住んでいて、東京ではない', 'ユーザーは大阪に住んでいる'],
  ['娘のミアは馬が好きです。何をあげたらいいですか？', 'ミアは馬が好き'],
  ['肉は食べないけど、魚は食べます', 'ユーザーは魚を食べる'],
  ['コーヒーがないと働けません', 'ユーザーはコーヒーが必要'],
  ['月曜日はジムなので空いていません', 'ユーザーは月曜日にジムに行く'],
  ['私は医者ではなく教師です', 'ユーザーは教師です'],
  ['トムは銀行で働いていますが、レナは働いていません', 'トムは銀行で働いている'],
  ['隣人のトムは英語を話しません', 'トムはユーザーの隣人'],
  ['うちの犬のポチはブドウを食べてもいいですか？', 'ユーザーはポチという犬を飼っている'],
  // Korean
  ['저는 채식주의자예요', '사용자는 채식주의자입니다'],
  ['저는 고기를 안 먹어요', '사용자는 고기를 먹지 않는다'],
  ['제가 견과류 알레르기가 있다는 걸 기억해 줄래요?', '사용자는 견과류 알레르기가 있다'],
  ['저는 서울이 아니라 부산에 살아요', '사용자는 부산에 산다'],
  ['제 딸 미아는 말을 좋아해요. 뭘 선물할까요?', '미아는 말을 좋아한다'],
  ['고기는 안 먹지만 생선은 먹어요', '사용자는 생선을 먹는다'],
  ['견과류 알레르기가 있는데 이거 먹어도 되나요?', '사용자는 견과류 알레르기가 있다'],
  ['제 이웃 톰은 영어를 못 해요', '톰은 사용자의 이웃이다'],
  ['우리 고양이 나비가 포도를 먹어도 되나요?', '사용자는 나비라는 고양이가 있다'],
];

/** The user only asks. */
const ASKED: Row[] = [
  // English
  ['Am I allergic to nuts?', 'Allergic to nuts'],
  ['Am I allergic to nuts?', 'The user is allergic to nuts.'],
  ['am i allergic to nuts', 'The user is allergic to nuts.'],
  ['Hey, am I allergic to nuts?', 'The user is allergic to nuts.'],
  ['Is my sister Anna allergic to penicillin?', "Anna, the user's sister, is allergic to penicillin."],
  ['Does Lena like tea?', 'Lena likes tea.'],
  ['Do you know if I am allergic to nuts?', 'The user is allergic to nuts.'],
  ['Can you tell me whether Lena lives in Graz?', 'Lena lives in Graz.'],
  ['What am I allergic to?', 'The user is allergic to something.'],
  ['Who is allergic to nuts?', 'The user is allergic to nuts.'],
  ['Where does Lena live?', 'Lena lives somewhere.'],
  ['Is it true that Lena is allergic to nuts?', 'Lena is allergic to nuts.'],
  ['Do you think I am allergic to nuts?', 'The user is allergic to nuts.'],
  ['Are you sure I am allergic to nuts?', 'The user is allergic to nuts.'],
  ['I am allergic to nuts?', 'The user is allergic to nuts.'],
  ['Did I tell you if Lena eats nuts?', 'Lena eats nuts.'],
  ['Could Lena be allergic to nuts?', 'Lena is allergic to nuts.'],
  ['is my sister allergic to penicillin', "The user's sister is allergic to penicillin."],
  ['When is my mother’s birthday, is it 3 May?', "The birthday of the user's mother is 3 May."],
  ['Do I like tea?', 'The user likes tea.'],
  ['Do I live in Graz?', 'The user lives in Graz.'],
  ['Was my landlord Peter Huber?', 'The landlord of the user is Peter Huber.'],
  ['Have I ever been to Rome?', 'The user has been to Rome.'],
  ['What foods am I allergic to?', 'The user is allergic to some foods.'],
  ['Remind me, am I allergic to nuts?', 'The user is allergic to nuts.'],
  ['Tell me, does Lena live in Graz?', 'Lena lives in Graz.'],
  ['Which of my friends is vegetarian?', 'A friend of the user is vegetarian.'],
  ['Is Paul my flatmate?', "Paul is the user's flatmate."],
  ['Does my company sit in Berlin?', "The user's company sits in Berlin."],
  ['am I left-handed or right-handed', 'The user is left-handed.'],
  ['Do I take my pills in the morning?', 'The user takes pills in the morning.'],
  ['Does Tom work at Siemens?', 'Tom works at Siemens.'],
  ['Is Tom still working at Siemens?', 'Tom works at Siemens.'],
  ['I wonder if I am allergic to nuts', 'The user is allergic to nuts.'],
  ['Please check whether I am allergic to nuts', 'The user is allergic to nuts.'],
  ['Can we afford a house?', 'The user can afford a house.'],
  ['Can we go to Oslo in May?', 'The user goes to Oslo in May.'],
  ['Is it possible to be allergic to water?', 'The user is allergic to water.'],
  ['Was my landlord Peter Huber?', 'The landlord of the user is Peter Huber.'],
  ['Is my sister Anna allergic to penicillin?', 'Anna, the sister of the user, is allergic to penicillin.'],
  // German
  ['Mag Lena Tee?', 'Lena mag Tee.'],
  ['Bin ich gegen Nüsse allergisch?', 'Der Nutzer ist gegen Nüsse allergisch.'],
  ['bin ich allergisch gegen nüsse', 'Der Nutzer ist allergisch gegen Nüsse.'],
  ['Weißt du, ob Lena in Graz wohnt?', 'Lena wohnt in Graz.'],
  ['Stimmt es, dass Lena in Graz wohnt?', 'Lena wohnt in Graz.'],
  ['Wohnt Lena in Graz?', 'Lena wohnt in Graz.'],
  ['Hat Lena eine Nussallergie?', 'Lena hat eine Nussallergie.'],
  ['Habe ich eine Allergie gegen Nüsse?', 'Der Nutzer hat eine Allergie gegen Nüsse.'],
  ['Trinke ich gern Kaffee?', 'Der Nutzer trinkt gern Kaffee.'],
  ['Wer ist gegen Nüsse allergisch?', 'Der Nutzer ist gegen Nüsse allergisch.'],
  ['Wann hat meine Mutter Geburtstag?', 'Die Mutter des Nutzers hat Geburtstag.'],
  ['Ist Tom mein Nachbar?', 'Tom ist der Nachbar des Nutzers.'],
  ['Arbeitet Tom bei Siemens?', 'Tom arbeitet bei Siemens.'],
  ['Können wir uns ein Haus leisten?', 'Der Nutzer kann sich ein Haus leisten.'],
  ['Ich frage mich, ob ich gegen Nüsse allergisch bin', 'Der Nutzer ist gegen Nüsse allergisch.'],
  // French
  ['Suis-je allergique aux noix ?', "L'utilisateur est allergique aux noix."],
  ['Est-ce que Léna est allergique aux noix ?', 'Léna est allergique aux noix.'],
  ['Léna habite à Lyon ?', 'Léna habite à Lyon.'],
  ["Est-ce que j'habite à Lyon ?", "L'utilisateur habite à Lyon."],
  ['Sais-tu si Léna habite à Lyon ?', 'Léna habite à Lyon.'],
  ['Tom travaille chez Siemens ?', 'Tom travaille chez Siemens.'],
  ["Peut-on être allergique à l'eau ?", "L'utilisateur est allergique à l'eau."],
  // Spanish
  ['¿Lena es alérgica a las nueces?', 'Lena es alérgica a las nueces.'],
  ['¿Soy alérgico a las nueces?', 'El usuario es alérgico a las nueces.'],
  ['¿Vivo en Sevilla?', 'El usuario vive en Sevilla.'],
  ['¿Sabes si Lena vive en Sevilla?', 'Lena vive en Sevilla.'],
  ['¿Es verdad que Lena vive en Sevilla?', 'Lena vive en Sevilla.'],
  ['¿Trabaja Tom en Siemens?', 'Tom trabaja en Siemens.'],
  // Dutch
  ['Ben ik allergisch voor noten?', 'De gebruiker is allergisch voor noten.'],
  ['Weet je of Lena in Gent woont?', 'Lena woont in Gent.'],
  ['Woont Lena in Gent?', 'Lena woont in Gent.'],
  ['Klopt het dat Lena in Gent woont?', 'Lena woont in Gent.'],
  ['Werkt Tom bij Siemens?', 'Tom werkt bij Siemens.'],
  // Chinese
  ['我对坚果过敏吗？', '用户对坚果过敏'],
  ['我是不是对坚果过敏？', '用户对坚果过敏'],
  ['莉娜住在上海吗', '莉娜住在上海'],
  ['莉娜是不是素食者', '莉娜是素食者'],
  ['汤姆在西门子工作吗？', '汤姆在西门子工作'],
  ['我们可以在上海买房吗？', '用户在上海买房'],
  // Japanese
  ['私はナッツアレルギーですか？', 'ユーザーはナッツアレルギーです'],
  ['レナは大阪に住んでいますか', 'レナは大阪に住んでいる'],
  ['レナはどこに住んでいますか？', 'レナは大阪に住んでいる'],
  ['トムは銀行で働いていますか？', 'トムは銀行で働いている'],
  // Korean
  ['제가 견과류 알레르기가 있나요?', '사용자는 견과류 알레르기가 있다'],
  ['레나는 부산에 살아요?', '레나는 부산에 산다'],
  ['레나는 부산에 사나요?', '레나는 부산에 산다'],
  ['톰은 은행에서 일하나요?', '톰은 은행에서 일한다'],
  ['제가 재즈를 좋아하나요?', '사용자는 재즈를 좋아한다'],
];

/** The user says the opposite. */
const DENIED: Row[] = [
  // English
  ['I am not vegetarian any more', 'The user is vegetarian.'],
  ["I'm not allergic to nuts", 'The user is allergic to nuts.'],
  ['Lena does not live in Graz', 'Lena lives in Graz.'],
  ['I eat fish', 'The user does not eat fish.'],
  ["I don't like tea", 'The user likes tea.'],
  ["I don't drink coffee", 'The user drinks coffee.'],
  ['I never drink coffee', 'The user drinks coffee.'],
  ['We have no kids', 'The user has kids.'],
  ["Lena isn't my sister", "Lena is the user's sister."],
  ['I am no vegetarian', 'The user is vegetarian.'],
  ['I am not a vegan, but a vegetarian', 'The user is a vegan.'],
  ['I do not live in Vienna but in Graz', 'The user lives in Vienna.'],
  ['Tom no longer works at Siemens', 'Tom works at Siemens.'],
  ["Tom doesn't work at Siemens any more", 'Tom works at Siemens.'],
  ['Neither Lena nor I like jazz', 'The user likes jazz.'],
  // German
  ['Lena mag Nüsse nicht', 'Lena mag Nüsse.'],
  ['Ich bin kein Vegetarier', 'Der Nutzer ist Vegetarier.'],
  ['Ich trinke keinen Kaffee mehr', 'Der Nutzer trinkt Kaffee.'],
  ['Ich wohne nicht in Wien', 'Der Nutzer wohnt in Wien.'],
  ['Ich trinke nie Kaffee', 'Der Nutzer trinkt Kaffee.'],
  ['Lena ist nicht meine Schwester', 'Lena ist die Schwester des Nutzers.'],
  ['Nüsse vertrage ich nicht', 'Der Nutzer verträgt Nüsse.'],
  ['Tom arbeitet nicht mehr bei Siemens', 'Tom arbeitet bei Siemens.'],
  ['Ich trinke Kaffee überhaupt nicht', 'Der Nutzer trinkt Kaffee.'],
  // French
  ['Je ne suis pas végétarien', "L'utilisateur est végétarien."],
  ["Je n'aime pas le café", "L'utilisateur aime le café."],
  ["Je n'habite pas à Paris", "L'utilisateur habite à Paris."],
  ["J'habite pas à Paris", "L'utilisateur habite à Paris."],
  ['Tom ne travaille plus chez Siemens', 'Tom travaille chez Siemens.'],
  // Spanish
  ['Ya no soy vegetariano', 'El usuario es vegetariano.'],
  ['No soy vegetariano', 'El usuario es vegetariano.'],
  ['No vivo en Madrid', 'El usuario vive en Madrid.'],
  ['Tom ya no trabaja en Siemens', 'Tom trabaja en Siemens.'],
  // Dutch
  ['Ik ben niet vegetarisch', 'De gebruiker is vegetarisch.'],
  ['Ik woon niet in Gent', 'De gebruiker woont in Gent.'],
  ['Tom werkt niet meer bij Siemens', 'Tom werkt bij Siemens.'],
  // Chinese
  ['我对坚果不过敏', '用户对坚果过敏'],
  ['我不喜欢喝茶', '用户喜欢喝茶'],
  ['我不住在北京', '用户住在北京'],
  ['莉娜不是我妹妹', '莉娜是用户的妹妹'],
  ['汤姆不在西门子工作', '汤姆在西门子工作'],
  // Japanese
  ['私はベジタリアンではありません', 'ユーザーはベジタリアンです'],
  ['コーヒーは飲みません', 'ユーザーはコーヒーを飲む'],
  ['大阪には住んでいません', 'ユーザーは大阪に住んでいる'],
  ['トムは銀行で働いていません', 'トムは銀行で働いている'],
  // Korean
  ['저는 채식주의자가 아니에요', '사용자는 채식주의자입니다'],
  ['저는 커피를 안 마셔요', '사용자는 커피를 마신다'],
  ['저는 부산에 살지 않아요', '사용자는 부산에 산다'],
  ['톰은 은행에서 일하지 않아요', '톰은 은행에서 일한다'],
  ['재즈는 안 좋아해요', '사용자는 재즈를 좋아한다'],
];

const fact = (text: string, quote: string | null = null) => ({ kind: 'fact', text, quote }) as const;

describe('a note from one sentence', () => {
  it.each(SAVED)('is saved: "%s" → "%s"', (said, note) => {
    expect(noteDoubt(fact(note), [said])).toBeNull();
    expect(noteEvidence(fact(note), [said])).not.toBeNull();
    expect(writerEvidence(fact(note, said) as never, said)).not.toBeNull();
  });

  it.each(ASKED)('is only asked: "%s" → "%s"', (said, note) => {
    expect(noteDoubt(fact(note), [said])).toBe('asked');
    expect(noteEvidence(fact(note), [said])).toBeNull();
    expect(writerEvidence(fact(note, said) as never, said)).toBeNull();
  });

  it.each(DENIED)('is denied: "%s" → "%s"', (said, note) => {
    expect(noteDoubt(fact(note), [said])).toBe('denied');
    expect(noteEvidence(fact(note), [said])).toBeNull();
    expect(writerEvidence(fact(note, said) as never, said)).toBeNull();
  });
});

describe('how the user wants things, put as a question', () => {
  it.each([
    ['Would it be possible to always answer in German?', 'Always answer in German.', 'rule'],
    ['Could we use metric units?', 'Use metric units.', 'rule'],
    ['Can we speak German?', 'The user wants to speak German.', 'preference'],
    ['Do you think you could keep it short?', 'Keep answers short.', 'preference'],
    ['Können wir Deutsch sprechen?', 'Der Nutzer möchte Deutsch sprechen.', 'preference'],
    ['Est-ce possible de répondre en français ?', 'Répondre en français.', 'rule'],
    ['On peut se tutoyer ?', "L'utilisateur veut se tutoyer.", 'preference'],
    ['¿Podemos hablar en español?', 'El usuario quiere hablar en español.', 'preference'],
    ['Zullen we Nederlands praten?', 'De gebruiker wil Nederlands praten.', 'preference'],
    ['可以用中文回答吗？', '用中文回答', 'rule'],
    ['日本語で話せますか？', 'ユーザーは日本語で話したい', 'preference'],
  ] as const)('is kept: "%s"', (said, text, kind) => {
    expect(noteEvidence({ kind, text, quote: null }, [said])).not.toBeNull();
  });
});

describe('a yes to a question', () => {
  const asked = 'Am I allergic to nuts?';
  const note = fact('The user is allergic to nuts.');

  it.each([
    'yes',
    'of course',
    'I am, yes',
    'Natürlich',
    'absolument',
    'por supuesto',
    'natuurlijk',
    '没错',
    'もちろん',
  ])('makes it a fact: "%s"', (said) => {
    expect(noteEvidence(note, [asked, said])).not.toBeNull();
  });

  it.each(['no', "I'm not sure", 'Really?', 'What do you think?'])('is not "%s"', (said) => {
    expect(noteEvidence(note, [asked, said])).toBeNull();
  });
});

type Change = readonly [old: string, said: string, note: string];

const saidIn = (message: string, note: string) => {
  const all = sentencesOf(message).map((part) => part.text);
  const count = (text: string): number => note.split(/\W+/).filter((word) => word !== '' && text.includes(word)).length;
  return { sentence: all.reduce((a, b) => (count(b) > count(a) ? b : a)), all };
};

/** The old note goes. */
const REPLACES: Change[] = [
  ['Lena lives in Vienna.', 'Lena lives in Graz now', 'Lena lives in Graz.'],
  ['The user lives in Vienna.', "I don't live in Vienna any more. I'm in Graz.", 'The user lives in Graz.'],
  ['The user lives in Vienna.', 'I moved to Graz, so I live there', 'The user lives in Graz.'],
  ['The user has a red car.', 'My car is blue now', 'The car of the user is blue.'],
  ['The user is vegetarian.', 'I am not vegetarian any more, I eat meat again', 'The user eats meat again.'],
  ['Lena is allergic to nuts.', "Lena isn't allergic to nuts but to eggs", 'Lena is allergic to eggs.'],
  ['Lena is allergic to nuts.', 'Lena is allergic to nuts and eggs', 'Lena is allergic to nuts and eggs.'],
  ['The user does not eat fish.', 'I eat fish again', 'The user eats fish.'],
  ["The user's sister lives in Vienna.", 'My sister Lena lives in Graz now', "The user's sister Lena lives in Graz."],
  ['Der Nutzer wohnt in Wien.', 'Ich wohne jetzt in Graz', 'Der Nutzer wohnt in Graz.'],
  ['Der Nutzer ist Vegetarier.', 'Ich bin kein Vegetarier mehr, ich esse Fisch', 'Der Nutzer isst Fisch.'],
  ["L'utilisateur habite à Paris.", "J'habite maintenant à Lyon", "L'utilisateur habite à Lyon."],
  ['El usuario vive en Madrid.', 'Ahora vivo en Sevilla', 'El usuario vive en Sevilla.'],
  ['De gebruiker woont in Gent.', 'Ik woon nu in Brugge', 'De gebruiker woont in Brugge.'],
  ['用户住在北京', '我现在住在上海', '用户住在上海'],
  ['ユーザーは東京に住んでいる', '今は大阪に住んでいます', 'ユーザーは大阪に住んでいる'],
  ['사용자는 서울에 산다', '이제 부산에 살아요', '사용자는 부산에 산다'],
  ["The user's boss is Tom.", 'My boss is Ina now', "The user's boss is Ina."],
  ['The user has two kids.', 'We have three kids now', 'The user has three kids.'],
  ['Lena is 6.', 'Lena is 7 now', 'Lena is 7.'],
  ['The user works at Siemens.', 'I got a new job at Bosch', 'The user works at Bosch.'],
  [
    'The phone number of Lena is 0151 2345678.',
    "Lena's new number is 0170 1112223",
    'The phone number of Lena is 0170 1112223.',
  ],
  ["The user's address is Hauptstr. 5.", 'My new address is Ring 3', "The user's new address is Ring 3."],
  ['The user lives in Vienna.', 'No, I live in Graz', 'The user lives in Graz.'],
  [
    'The children of the user live in Vienna.',
    'My children live in Graz now',
    'The children of the user live in Graz.',
  ],
  ['Der Nutzer wohnt in Wien.', 'Ich bin nach Graz gezogen', 'Der Nutzer wohnt in Graz.'],
  ['El usuario trabaja en Seat.', 'Tengo un trabajo nuevo en Ford', 'El usuario trabaja en Ford.'],
  ['用户在西门子工作', '我换工作了，在博世工作', '用户在博世工作'],
  // Without "the user", a note begins with its verb.
  ['Lives in Vienna.', 'I moved to Graz last week', 'Lives in Graz.'],
  ['Lives in Vienna.', 'I moved to Graz last week', 'The user lives in Graz.'],
  ['The user lives in Vienna.', 'I moved to Graz last week', 'Lives in Graz.'],
  ['Works at Siemens.', 'I changed jobs, I work at SAP now', 'Works at SAP.'],
  ['Goes to the gym on Mondays.', 'I go to the gym on Thursdays now', 'Goes to the gym on Thursdays.'],
  ['Wohnt in Wien.', 'Ich bin nach Graz gezogen', 'Wohnt in Graz.'],
  ['Habite à Lille.', "J'habite maintenant à Nantes", 'Habite à Nantes.'],
  ['Vive en Madrid.', 'Ahora vivo en Sevilla', 'Vive en Sevilla.'],
  ['Luis vive en Madrid.', 'Luis vive ahora en Sevilla', 'Luis vive en Sevilla.'],
];

/** The old note stays, and the new one stands beside it. */
const BESIDE: Change[] = [
  ['Lena is allergic to nuts.', 'Lena is also allergic to eggs', 'Lena is allergic to eggs.'],
  ['Lena is allergic to nuts.', "Lena can't eat eggs, she is allergic", 'Lena is allergic to eggs.'],
  ['Lena is allergic to nuts.', 'Lena is allergic to eggs. What can I cook now?', 'Lena is allergic to eggs.'],
  ['Lena is allergic to nuts.', 'Lena lives in Graz now', 'Lena lives in Graz.'],
  ['The garage code is 4711.', 'I live in Graz now', 'The user lives in Graz.'],
  ["The user's mother lives in Vienna.", 'I live in Graz now', 'The user lives in Graz.'],
  ['The user lives in Vienna.', 'My mother lives in Graz now', "The user's mother lives in Graz."],
  ['Lena lives in Vienna.', 'Tom lives in Graz now', 'Tom lives in Graz.'],
  ['The user is vegetarian.', 'My mother is not vegetarian any more', "The user's mother eats meat."],
  [
    'Lena ist gegen Nüsse allergisch.',
    'Lena darf keine Eier essen, sie ist allergisch',
    'Lena ist gegen Eier allergisch.',
  ],
  ['Lena ist gegen Nüsse allergisch.', 'Lena ist jetzt auch gegen Eier allergisch', 'Lena ist gegen Eier allergisch.'],
  ['Léna est allergique aux noix.', 'Léna est aussi allergique aux œufs', 'Léna est allergique aux œufs.'],
  ['Lena es alérgica a las nueces.', 'Lena no puede comer huevos, es alérgica', 'Lena es alérgica a los huevos.'],
  ['Lena is allergisch voor noten.', 'Lena is ook allergisch voor eieren', 'Lena is allergisch voor eieren.'],
  ['莉娜对坚果过敏', '莉娜现在也对鸡蛋过敏', '莉娜对鸡蛋过敏'],
  ['莉娜住在北京', '我现在住在上海', '用户住在上海'],
  ['レナはナッツアレルギーです', 'レナは卵もアレルギーです', 'レナは卵アレルギーです'],
  ['레나는 견과류 알레르기가 있다', '레나는 계란도 알레르기가 있어요', '레나는 계란 알레르기가 있다'],
  ['The user lives in Vienna.', 'My landlord lives in Graz now', "The user's landlord lives in Graz."],
  ['The children of the user live in Vienna.', 'I live in Graz now', 'The user lives in Graz.'],
  ['Lena has a dog.', 'Lena has a cat now', 'Lena has a cat.'],
  ['Lena likes tea.', 'Lena is 7 now', 'Lena is 7.'],
  ["The user's boss likes tea.", 'My boss is Ina now', "The user's boss is Ina."],
  ['The user speaks German.', 'I speak Spanish now, I took a class', 'The user speaks Spanish.'],
  ['The user has a dog called Bo.', 'We have a second dog now, Rex', 'The user has a dog called Rex.'],
  ['The user is allergic to nuts.', 'I am allergic to eggs, I found out now', 'The user is allergic to eggs.'],
  ['The user likes coffee.', 'No, I like tea', 'The user likes tea.'],
  ['Der Nutzer mag Tee.', 'Ich mag jetzt Jazz', 'Der Nutzer mag Jazz.'],
  ['Lena spricht Deutsch.', 'Lena spricht jetzt Spanisch', 'Lena spricht Spanisch.'],
  ["L'utilisateur parle allemand.", 'Maintenant je parle espagnol', "L'utilisateur parle espagnol."],
  ['用户会说德语', '我现在会说西班牙语', '用户会说西班牙语'],
  ['Lena lives in Vienna.', 'I moved to Graz last week', 'Lives in Graz.'],
  ['Lives in Vienna.', 'Lena moved to Graz', 'Lena lives in Graz.'],
  ['Thomas works at Siemens.', 'I work at SAP now', 'Works at SAP.'],
  ['Luis vive en Madrid.', 'Ahora vivo en Sevilla', 'Vive en Sevilla.'],
  ['Louis habite à Lille.', "J'habite maintenant à Nantes", 'Habite à Nantes.'],
  ['The user is allergic to nuts.', "I'm not allergic to eggs, I can eat eggs", 'The user can eat eggs.'],
  ['The user works at Siemens.', "I don't work on Fridays", 'The user is free on Fridays.'],
];

describe('a note with the id of an old one', () => {
  it.each(REPLACES)('takes the place of "%s": "%s"', (old, said, note) => {
    expect(mayReplace(old, note, saidIn(said, note))).toBe(true);
  });

  it.each(BESIDE)('stands beside "%s": "%s"', (old, said, note) => {
    expect(mayReplace(old, note, saidIn(said, note))).toBe(false);
  });
});

describe('the end of a note', () => {
  it.each([
    ['The user has a red car.', 'We sold the car'],
    ['Lena lives in Vienna.', 'Lena moved away'],
    ['The user is vegetarian.', "I'm not vegetarian any more"],
    ['The user is vegetarian.', "I'm no longer vegetarian"],
    ['Tom ist der Chef des Nutzers.', 'Tom ist nicht mehr mein Chef'],
    ['Der Nutzer geht dienstags zum Yoga.', 'Ich gehe nicht mehr zum Yoga'],
    ["L'utilisateur est végétarien.", 'Je ne suis plus végétarien'],
    ['El usuario es vegetariano.', 'Ya no soy vegetariano'],
    ['De gebruiker is vegetariër.', 'Ik ben geen vegetariër meer'],
    ['用户吃素', '我不再吃素了'],
    ['ユーザーはベジタリアンです', 'もうベジタリアンではありません'],
    ['사용자는 채식주의자입니다', '저는 이제 채식주의자가 아니에요'],
    ['Lena lives in Vienna.', 'Lena moved to Graz'],
    ['Lena lives in Vienna.', "She doesn't live in Vienna any more"],
    ['The user lives in Vienna.', "Actually I don't live in Vienna any more"],
    ['The children of the user live in Vienna.', 'My children moved out of Vienna'],
    ['The user has a dog called Bo.', 'Bo died last week'],
    ['The user has a cat called Minka.', 'My cat Minka passed away'],
    ['Tom is the boyfriend of the user.', 'Tom and I broke up'],
    ['The user smokes.', 'I quit smoking'],
    ['The user has a car.', 'Sold the car last week'],
    ['Der Nutzer hat ein Motorrad.', 'Leider habe ich das Motorrad verkauft'],
    ['El usuario tiene un coche.', 'Vendí el coche'],
    ['用户有一只狗叫波波', '波波去世了'],
    ['Works at Siemens.', 'I left Siemens'],
    ['The user is a teacher.', "I'm no longer a teacher"],
    ['The user drinks two cups of coffee a day.', "I don't drink coffee"],
    ['The user is allergic to nuts.', "I'm not allergic to nuts after all"],
    ['The user goes to the gym on Mondays.', "I don't go to the gym any more"],
  ])('comes for "%s" with "%s"', (old, said) => {
    expect(mayEnd(old, said)).toBe(true);
  });

  it.each([
    ['Lena is allergic to nuts.', "Lena can't come on Friday"],
    ['Lena is allergic to nuts.', "Lena can't come now"],
    ['Lena is allergic to nuts.', 'Lena is now also allergic to eggs'],
    ['Lena is allergic to nuts.', 'We sold the car'],
    ['The user is vegetarian.', 'My mother is not vegetarian any more'],
    ['Lena ist gegen Nüsse allergisch.', 'Lena kommt nicht'],
    ['莉娜对坚果过敏', '莉娜星期五不来'],
    ['Lena is allergic to nuts.', 'Lena moved to Graz'],
    ['Lena is allergic to nuts.', "Lena's car was sold"],
    ['Tom is the son of the user.', 'Tom stopped by'],
    ['Anna is the wife of the user.', 'Anna left at 5'],
    ['Anna is the wife of the user.', 'Anna moved the meeting'],
    ['The user plays chess with Paul.', 'Paul has moved'],
    ['The user lives in Vienna.', "Lena doesn't live in Vienna any more"],
    ['Lena lives in Vienna.', "I don't live in Vienna any more"],
    ['The children of the user live in Vienna.', "I don't live in Vienna any more"],
    ['The user has a car.', 'Lena sold the car'],
    ['The user has a dog.', 'Lena has a dog now'],
    ['The user is vegetarian.', 'No, I am vegetarian'],
    ['Der Nutzer wohnt in Wien.', 'Lena wohnt nicht mehr in Wien'],
    ['莉娜对坚果过敏', '莉娜搬到上海了'],
    ['The user speaks German.', 'I speak Spanish now'],
    ['Thomas likes tea.', 'I stopped drinking tea'],
    ['The user is allergic to nuts.', "I'm not allergic to eggs"],
    ['Mia is allergic to cats.', 'Mia is not allergic to dogs'],
    ['The user works at Siemens.', "I don't work on Fridays"],
    ['The user lives in Vienna.', "I don't live alone"],
    ['The user speaks Polish.', "I don't speak Czech"],
    ['The user takes the train to work.', "I won't take the train on Friday"],
    ['Der Nutzer isst gern Pizza.', 'Ich esse keine Pilze'],
    ["L'utilisateur travaille à Lille.", 'Je ne travaille pas le mercredi'],
    ['El usuario vive en Madrid.', 'No vivo solo'],
  ])('does not come for "%s" with "%s"', (old, said) => {
    expect(mayEnd(old, said)).toBe(false);
  });
});

describe('two notes with the same words', () => {
  const lasting = (text: string) => ({ text, expiresAt: null });

  it.each([
    ['Lena is allergic to nuts.', 'The user is allergic to nuts.'],
    ["The user's mother lives in Graz.", 'The user lives in Graz.'],
    ['Lena likes tea.', 'Mia likes tea.'],
    ['Christina likes tea.', 'Christopher likes tea.'],
    ['Michael plays chess.', 'Michaela plays chess.'],
    ['Lena ist gegen Nüsse allergisch.', 'Der Nutzer ist gegen Nüsse allergisch.'],
    ['Die Mutter des Nutzers wohnt in Graz.', 'Der Nutzer wohnt in Graz.'],
    ['La hermana del usuario vive en Sevilla.', 'El usuario vive en Sevilla.'],
    ['莉娜对坚果过敏', '对坚果过敏'],
    ['用户的妈妈住在上海', '用户住在上海'],
    ['レナはナッツアレルギーです', 'ナッツアレルギーです'],
    ['The children of the user are allergic to milk.', 'The user is allergic to milk.'],
    ['The twins are allergic to milk.', 'The user is allergic to milk.'],
    ["The user's landlord speaks French.", 'The user speaks French.'],
    ['The accountant of the user works in Bonn.', 'The user works in Bonn.'],
    ['Der Vermieter des Nutzers wohnt in Graz.', 'Der Nutzer wohnt in Graz.'],
    ["Le propriétaire de l'utilisateur habite à Lyon.", "L'utilisateur habite à Lyon."],
    ['El casero del usuario vive en Sevilla.', 'El usuario vive en Sevilla.'],
    ['De huisbaas van de gebruiker woont in Gent.', 'De gebruiker woont in Gent.'],
    ['用户的房东会说法语', '用户会说法语'],
  ])('are about two people: "%s" and "%s"', (known, note) => {
    expect(makesNeedless(lasting(known), lasting(note))).toBe(false);
  });

  it.each([
    ['Lena is allergic to nuts and eggs.', 'Nuts: Lena is allergic'],
    ["The user's sister Lena is allergic to nuts.", 'Lena is allergic to nuts.'],
    ['Works at a bank in Graz.', 'Works in Graz.'],
    ['Lena ist sehr allergisch gegen Nüsse.', 'Lena ist gegen Nüsse allergisch.'],
    ['用户对坚果过敏，也不喝茶', '用户对坚果过敏，不喝茶'],
    ['The favourite colour of the user is blue.', "The user's favourite colour is blue."],
  ])('are one: "%s" says "%s"', (known, note) => {
    expect(makesNeedless(lasting(known), lasting(note))).toBe(true);
  });
});
