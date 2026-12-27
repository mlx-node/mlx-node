import Foundation
import Testing

@testable import LegatoKit

struct SentenceTests {
  private func split(_ text: String) -> [String] { Sentence.split(text).map(\.text) }

  @Test(arguments: [
    ("One. Two! Three?", ["One.", "Two!", "Three?"]),
    ("See Dr. Reyes at 3 p.m. today. Thanks", ["See Dr. Reyes at 3 p.m. today.", "Thanks"]),
    ("Read https://example.com/a.b?c=d. Then call.", ["Read https://example.com/a.b?c=d.", "Then call."]),
    ("你好。明天见！", ["你好。", "明天见！"]),
    ("Dear Ana,\n\nThanks.", ["Dear Ana,", "Thanks."]),
    ("Wir treffen uns am 3. Mai. Bis dann!", ["Wir treffen uns am 3. Mai.", "Bis dann!"]),
    ("My flight to St. Louis leave at nine.", ["My flight to St. Louis leave at nine."]),
    ("J. K. Rowling met Sen. Warren. He works at Acme Ltd. in Kent.",
      ["J. K. Rowling met Sen. Warren.", "He works at Acme Ltd. in Kent."]),
    ("He came 1st. She came last.", ["He came 1st.", "She came last."]),
    ("See Fig. 2 and Art. 5 of it. I said no. Then I left.",
      ["See Fig. 2 and Art. 5 of it.", "I said no.", "Then I left."]),
    ("今日は良い天気ですね。散歩に行きましょう！「はい。」と言った。", ["今日は良い天気ですね。", "散歩に行きましょう！", "「はい。」", "と言った。"]),
    ("老师说：“你们要认真学习。”“好的！”我们一起回答。", ["老师说：“你们要认真学习。”", "“好的！”", "我们一起回答。"]),
    ("Er sagte: „Ich komme morgen.“ Dann ging er.", ["Er sagte: „Ich komme morgen.“", "Dann ging er."]),
    ("\"Did you eat?\" my brother asked. \"Not yet.\" He sat down.",
      ["\"Did you eat?\" my brother asked.", "\"Not yet.\"", "He sat down."]),
    ("„Kommst du heute?“ fragte sie. Ich blieb.", ["„Kommst du heute?“ fragte sie.", "Ich blieb."]),
    (" \n\n ", []), ("", []),
  ])
  func splits(_ text: String, _ sentences: [String]) { #expect(split(text) == sentences) }

  @Test func theRangeIsTheSentenceInUTF16() {
    let text = "👋🏽 Hi there!  \r\n\r\n- Tea 🍵 please.\n2. 你好。 ok"
    for sentence in Sentence.split(text) {
      #expect((text as NSString).substring(with: sentence.range) == sentence.text)
    }
    #expect(Sentence.split(text).map(\.mark).contains("- "))
  }

  @Test func aListMarkIsNoPartOfTheSentence() {
    let sentences = Sentence.split("- two apples\n1. Mix it. Then rest.\na) cut")
    #expect(sentences.map(\.text) == ["two apples", "Mix it.", "Then rest.", "cut"])
    #expect(sentences.map(\.mark) == ["- ", "1. ", "", "a) "])
  }

  @Test func onlyATextWithoutAClosingSignIsOpen() {
    #expect(Sentence.split("I was wondering if").last?.isOpen == true)
    #expect(Sentence.split("He said \"go.\"").last?.isOpen == false)
    #expect(Sentence.split("Go home. Then").map(\.isLast) == [false, true])
  }
}

struct LanguageTests {
  @Test(arguments: [
    ("The store was closed when I arrived yesterday.", "en"),
    ("Der Laden war geschlossen, als ich gestern ankam.", "de"),
    ("明天的会议改到下午三点。", "zh-Hans"), ("明日の打ち合わせをお願いします。", "ja"),
    ("这个 feature next sprint 再做吧，先 fix bug，不然 QA 又要 complain。", "zh-Hans"),
    ("The word 你好 means hello in Chinese.", "en"),
  ])
  func detects(_ text: String, _ language: String) { #expect(Languages.detect(text, device: ["en"]) == language) }

  @Test(arguments: [
    ("Bis morgen!", "de"), ("Hasta luego", "es"), ("Kommst du heute?", "de"), ("no problem", "en"), ("yes", "en"),
  ])
  func aShortTextIsNotTakenForTheLanguageOfThePhone(_ text: String, _ language: String) {
    #expect(Languages.detect(text, device: ["en"]) == language)
  }

  /// Both scripts write these the same way.
  @Test(arguments: ["你好", "好的", "我知道了", "明天一起吃午餐好不好", "晚安"])
  func aTextOfBothChineseScriptsIsInTheOneOfThePhone(_ text: String) {
    #expect(Languages.detect(text, device: ["zh-Hans-CN", "en-US"]) == "zh-Hans")
    #expect(Languages.detect(text, device: ["en-US", "zh-Hant-TW"]) == "zh-Hant")
    #expect(Languages.detect(text, device: ["en-US"]) == "zh-Hans")
  }

  @Test(arguments: [("我们明天见面吧", "zh-Hans"), ("我們明天見面吧", "zh-Hant")])
  func thePhoneDoesNotDecideAClearScript(_ text: String, _ language: String) {
    #expect(Languages.detect(text, device: ["zh-Hans-CN", "zh-Hant-TW"]) == language)
  }

  @Test func shortChineseIsTranslated() {
    let settings = WritingSettings()
    for text in ["明天一起吃午餐好不好", "你好，我快到了"] {
      #expect(Languages.target(for: text, settings: settings, device: ["zh-Hans-CN", "en-US"]) == "en-US")
    }
  }

  @Test func aTextWithoutLettersHasNoLanguage() { #expect(Languages.detect("12:30 👍", device: ["en"]) == nil) }

  @Test func namesAreEnglish() {
    #expect(Languages.englishName("zh-Hans") == "Chinese (Simplified)")
    #expect(Languages.englishName("zh-TW") == "Chinese (Traditional)")
    #expect(Languages.englishName("de") == "German")
  }

  @Test func translateGoesBackWhenTheTextIsInTheTarget() {
    var settings = WritingSettings()
    settings.translateTo = "en"
    settings.translateBack = "de"
    let german = "Können wir das Treffen auf Montag verschieben?"
    #expect(Languages.target(for: german, settings: settings, device: ["en"]) == "en")
    #expect(Languages.target(for: "Can we move the meeting to Monday?", settings: settings, device: ["en"]) == "de")
  }

  /// A text from Brazil, and the first language is the one of Portugal.
  @Test func aPickKeepsTheLanguageOfTheOtherWay() {
    var settings = WritingSettings()
    settings.translateTo = "pt-PT"
    settings.translateBack = "en"
    let text = "Você pode me mandar o endereço da loja amanhã?"
    #expect(Languages.isInFirst(text, settings: settings, device: ["en"]))
    Languages.save("pt-PT", isBack: true, in: &settings, device: ["en"])
    #expect(settings.translateBack == "en")
    Languages.save("de", isBack: true, in: &settings, device: ["en"])
    #expect(settings.translateTo == "pt-PT")
    #expect(Languages.target(for: text, settings: settings, device: ["en"]) == "de")
    let french = "Pouvez-vous m'envoyer l'adresse du magasin demain ?"
    #expect(!Languages.isInFirst(french, settings: settings, device: ["en"]))
    Languages.save("it", isBack: false, in: &settings, device: ["en"])
    #expect(settings.translateTo == "it")
    #expect(settings.translateBack == "de")
  }
}

struct WordDiffTests {
  private func edits(_ old: String, _ new: String) -> [String] {
    WordDiff(old, new).edits.map { "\($0.original)>\($0.replacement)" }
  }

  @Test func changesThatTouchAreOneEdit() {
    #expect(edits("I have went to the store.", "I went to the store.") == ["have went>went"])
  }

  @Test func aWordIsNeverCutInLetters() {
    #expect(edits("See you tomorow.", "See you tomorrow.") == ["tomorow>tomorrow"])
  }

  @Test func chineseIsComparedByCharacter() {
    #expect(edits("他跑的很快。", "他跑得很快。") == ["的>得"])
  }

  @Test(arguments: [
    ("He dont know where the keys is", "He doesn't know where the keys are"),
    ("👋 its a nice day,isnt it", "👋 It's a nice day, isn't it"), ("我们 tomorow 见。", "我们 tomorrow 见。"),
    ("a b c", ""), ("", "new"), ("The the cat", "The cat"), ("Hello world", "Hello, world!"),
  ])
  func theEditsMakeTheNewText(_ old: String, _ new: String) {
    let before = "👍 前 "
    let diff = WordDiff(old, new, offset: before.utf16.count)
    let text = NSMutableString(string: before + old)
    for edit in diff.edits.reversed() {
      #expect(text.substring(with: edit.range) == edit.original)
      text.replaceCharacters(in: edit.range, with: edit.replacement)
    }
    #expect(text as String == before + new)
    #expect(diff.pieces.filter { $0.change != .removed }.map(\.text).joined() == new)
    #expect(diff.pieces.filter { $0.change != .added }.map(\.text).joined() == old)
  }

  @Test func textsThatShareTooLittleHaveNoChanges() {
    #expect(Correction.Piece.changes(from: "We meet on Monday at ten.", to: "Quite another thing, really").isEmpty)
    #expect(!Correction.Piece.changes(from: "We meet on Monday at ten.", to: "We meet Monday at ten.").isEmpty)
    // The letters of two long texts in one language are nearly always alike.
    let harbor = "The harbor lies north of the old town and every boat waits there until the wind turns. "
    let bakery = "Our bakery opens at seven on Linden Street, so people stand in line for fresh rolls. "
    let texts = [harbor, bakery].map { String(repeating: $0, count: 14) }
    #expect(Correction.Piece.changes(from: texts[0], to: texts[1]).isEmpty)
    #expect(!Correction.Piece.changes(from: texts[0], to: texts[0] + bakery).isEmpty)
    let long = String(repeating: "word ", count: 2000)
    #expect(Correction.Piece.changes(from: long, to: long + "more").isEmpty)
  }
}
