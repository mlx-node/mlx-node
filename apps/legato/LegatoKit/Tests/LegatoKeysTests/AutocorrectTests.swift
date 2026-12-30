import Testing

@testable import LegatoKeys

struct AutocorrectTests {
  private let spelling = ListSpelling(
    known: ["ten", "tech", "hello", "fur", "tomorrow", "wont", "form"],
    guesses: [
      "teh": ["eh", "tech", "ten", "the", "Ted"], "hte": ["hate", "the", "hoe"], "adn": ["ADN", "and", "add"],
      "recieve": ["receive", "relieve"], "tomorow": ["tomorrow"], "yuo": ["you", "yo"], "wrk": ["work", "wrk", "ark"],
      "zqxv": ["zoo", "box"], "alot": ["allot", "a lot", "slot"], "brooklin": ["Brooklyn", "brooking"],
      "definately": ["definitely", "defiantly"], "helo": ["hello", "help", "held", "halo"], "fo": ["of", "to", "do"],
      // What iOS 27 gives.
      "Hte": ["tHe", "The"], "Amzing": ["Amazing", "Amping", "mAzing"],
      "intresting": ["interesting", "intreating"], "tounge": ["tongue", "lounge"], "rember": ["remember", "ember"],
      "amzing": ["amazing", "amping", "mazing"], "hwat": ["what", "heat"], "htis": ["this", "his"],
      "goverment": ["government"], "haruto": ["Naruto"], "tomek": ["Tomsk", "tome"], "linh": ["Ling", "line"],
      "podés": ["podes", "podrás"], "núñez": ["Nunez"], "tambien": ["también"], "rapído": ["rápido"],
    ],
    completions: ["h": ["he", "his"], "hel": ["hel", "hello", "help", "held"], "tomor": ["tomorrow", "tomorrow's"]])

  private func fix(_ word: String, _ autocorrect: Autocorrect = Autocorrect(), isNameLike: Bool = false) -> String? {
    autocorrect.suggestions(for: word, isNameLike: isNameLike, spelling: spelling).replacement
  }

  @Test(arguments: [
    ("teh", "the"), ("Teh", "The"), ("hte", "the"), ("adn", "and"), ("dont", "don't"), ("Dont", "Don't"),
    ("i", "I"), ("im", "I'm"), ("i'm", "I'm"), ("ive", "I've"), ("wont", "won't"), ("cant", "can't"),
    ("recieve", "receive"), ("tomorow", "tomorrow"), ("yuo", "you"), ("alot", "a lot"), ("definately", "definitely"),
    ("atleast", "at least"), ("Hte", "The"), ("Hwat", "What"), ("Htis", "This"), ("Goverment", "Government"),
    ("tambien", "también"), ("rapído", "rápido"),
  ]) func correctsWhatIsSure(_ typed: String, _ right: String) {
    #expect(fix(typed) == right)
  }

  @Test(arguments: [
    "the", "don't", "I", "I'm", "hello", "ten", "were", "well", "its", "id", "ill",  // Right, or can be
    "teh2", "4th", "iPhone", "tehTeh", "TEH", "@teh", "#teh", "a/teh", "teh.com", "teh_x",  // No words of a sentence
    "lol", "btw", "sooo", "hahaha", "zqxv", "fo", "helo", "x", "你好",  // On purpose, or not sure
    "tounge", "rember", "amzing", "Amzing",  // The nearest word is a rare one, and iOS has another one first
    "Haruto", "Tomek", "Linh",  // Names, also where a sentence starts
    "podés", "Núñez",  // The accent took a long press
  ]) func leavesTheRest(_ word: String) {
    #expect(fix(word) == nil)
  }

  @Test func leavesTheWordsOfThePerson() {
    #expect(fix("teh", Autocorrect(keep: ["Teh"])) == nil)
    #expect(fix("teh", Autocorrect(keep: ["Teh Tarik"])) == nil)
    #expect(fix("Brooklin", Autocorrect(names: ["Brooklin"])) == nil)
    #expect(fix("teh", isNameLike: true) == nil)
  }

  @Test func theOwnReplacementWins() {
    let own = Autocorrect(keep: ["omw"], replacements: [("omw", "on my way"), ("Teh", "tea")])
    #expect(fix("omw", own) == "on my way")
    #expect(fix("Omw", own) == "On my way")
    #expect(fix("teh", own) == "tea")
    let shortcuts = Autocorrect(shortcuts: [("addr", "Bahnhofstrasse 1")])
    #expect(fix("addr", shortcuts) == "Bahnhofstrasse 1")
  }

  @Test func aWordThatWasPutBackStays() {
    var autocorrect = Autocorrect()
    #expect(fix("teh", autocorrect) == "the")
    autocorrect.remember("Teh")
    let after = autocorrect.suggestions(for: "teh", spelling: spelling)
    #expect(after.replacement == nil)
    #expect(after.candidates == [.init("teh", .typed)])
  }

  @Test func theBarHasTheTypedWordFirst() {
    let teh = Autocorrect().suggestions(for: "teh", spelling: spelling)
    #expect(teh.candidates.first == .init("teh", .typed))
    #expect(teh.candidates.dropFirst().first == .init("the", .correction))
    #expect(teh.candidates.count == 3)
    let part = Autocorrect().suggestions(for: "Hel", spelling: spelling)
    #expect(part.candidates.map(\.text) == ["Hel", "Hello", "Help"])
    #expect(part.replacement == nil)
    #expect(Autocorrect().suggestions(for: "tomor", spelling: spelling).candidates[1].text == "tomorrow")
    // From the first letter on, as on the system keyboard.
    #expect(Autocorrect().suggestions(for: "h", spelling: spelling).candidates.map(\.text) == ["h", "he", "his"])
    #expect(Autocorrect().suggestions(for: "", spelling: spelling).candidates.isEmpty)
  }

  @Test func theLanguageDecidesTheShortForms() {
    #expect(fix("i", Autocorrect(letters: .qwertz, language: "de-DE")) == nil)
    #expect(fix("dont", Autocorrect(letters: .azerty, language: "fr-FR")) == nil)
    let french = Autocorrect(letters: .azerty, language: "fr-FR")
    #expect(fix("cest", french) == "c'est" && fix("quil", french) == "qu'il")
    // A word of its own.
    #expect(fix("quelle", french) == nil)
    // The text goes on in German.
    var both = Autocorrect(language: "en_US")
    #expect(fix("im", both) == "I'm")
    both.language = "de_DE"
    #expect(fix("im", both) == nil && fix("i", both) == nil)
  }

  @Test func aReplacementWithAPeriodTakesNoSecondOne() {
    let short = WordSuggestions(typed: "eventuell", replacement: "evtl.")
    #expect(short.replacement(before: ".") == "evtl" && short.replacement(before: " ") == "evtl.")
    #expect(WordSuggestions(typed: "evtl", replacement: "evtl.").replacement(before: ".") == nil)
    #expect(WordSuggestions(typed: "evtl").replacement(before: " ") == nil)
  }

  @Test func aDeletePutsTheTypedWordBack() {
    let last = LastCorrection(typed: "teh", replacement: "the", ending: " ")
    #expect(last.undo(in: "I saw the ") == .init(delete: 4, insert: "teh"))
    #expect(last.undo(in: "I saw the c") == nil)
  }

  @Test func aLetterAfterThePeriodPutsTheTypedWordBack() {
    let last = LastCorrection(typed: "teh", replacement: "the", ending: ".")
    #expect(last.undo(for: "c", in: "go to the.") == .init(delete: 4, insert: "teh."))
    #expect(last.undo(for: "2", in: "go to the.") == .init(delete: 4, insert: "teh."))
    #expect(last.undo(for: " ", in: "go to the.") == nil)
    let space = LastCorrection(typed: "teh", replacement: "the", ending: " ")
    #expect(space.undo(for: "c", in: "go to the ") == nil)
  }

  @Test func aNearKeyCostsLess() {
    let distance = KeyDistance(.qwerty)
    #expect(distance("hwllo", "hello") < distance("hpllo", "hello"))
    #expect(distance("teh", "the") < distance("teh", "tea"))
    #expect(distance("helo", "hello") < distance("helo", "helios"))
    #expect(distance("cafe", "café") < 0.2)
    #expect(distance("word", "word") == 0)
    // Z and Y are at other places.
    #expect(KeyDistance(.qwertz)("tzpe", "type") > KeyDistance(.qwertz)("tupe", "tzpe"))
  }
}

struct WordScannerTests {
  @Test func findsTheWordBeforeTheCursor() {
    #expect(WordScanner.current(in: "I saw teh") == "teh")
    #expect(WordScanner.current(in: "I saw (\"teh") == "teh")
    #expect(WordScanner.current(in: "I don't") == "don't")
    #expect(WordScanner.current(in: "say 'teh") == "teh")
    #expect(WordScanner.current(in: "a well-knwon") == "knwon")
    #expect(WordScanner.current(in: "at a.b@teh") == "a.b@teh")
    #expect(WordScanner.current(in: "done ").isEmpty)
    #expect(WordScanner.current(in: "你好teh") == "teh")
    #expect(WordScanner.text(before: "teh", in: "I saw teh") == "I saw ")
  }

  @Test func countsWords() {
    #expect(WordScanner.count("I don't know, Ana.").words == 4)
    #expect(WordScanner.count("今天天气很好").ideographs == 6)
    #expect(WordScanner.count("我用 iPhone 写").words == 1)
    #expect(WordScanner.count(" - ! ").words == 0)
  }

  @Test func measuresTheLastWord() {
    #expect(WordScanner.lengthOfLastWord(in: "one two") == 3)
    #expect(WordScanner.lengthOfLastWord(in: "one two  ") == 5)
    #expect(WordScanner.lengthOfLastWord(in: "one don't") == 5)
    #expect(WordScanner.lengthOfLastWord(in: "one two...") == 3)
    #expect(WordScanner.lengthOfLastWord(in: "one\n") == 1)
    #expect(WordScanner.lengthOfLastWord(in: "one\n  ") == 2)
    #expect(WordScanner.lengthOfLastWord(in: "今天") == 1)
    #expect(WordScanner.lengthOfLastWord(in: "") == 0)
  }

  @Test func knowsTheEndOfAWord() {
    #expect(WordScanner.endsWord(" ") && WordScanner.endsWord(".") && WordScanner.endsWord("\n"))
    #expect(!WordScanner.endsWord("a") && !WordScanner.endsWord("'") && !WordScanner.endsWord(".com"))
  }
}

struct KeywordTests {
  private let keywords = ["/fix", nil, "/short", "tldr"]

  @Test func findsTheKeywordBeforeTheCursor() {
    #expect(KeywordTrigger.match(keywords, before: "Please come /short") == 2)
    #expect(KeywordTrigger.match(keywords, before: "/SHORT") == 2)
    #expect(KeywordTrigger.match(keywords, before: "a long text\ntldr") == 3)
    #expect(KeywordTrigger.match(keywords, before: "请早点来/short") == 2)
  }

  @Test(arguments: ["Please /shor", "/short ", "home/short", "atldr", "请tldr", ""])
  func findsNothing(_ before: String) {
    #expect(KeywordTrigger.match(keywords, before: before) == nil)
  }

  @Test func theSpaceBeforeItGoesToo() {
    #expect(KeywordTrigger.length(of: "/short", before: "Come /short") == 7)
    #expect(KeywordTrigger.length(of: "/short", before: "/short") == 6)
    #expect(KeywordTrigger.length(of: "/short", before: "Come\n/short") == 6)
  }
}

struct CheckGateTests {
  private let start = ContinuousClock.now

  @Test func waitsForThePause() {
    var gate = CheckGate()
    #expect(gate.wait(at: start) == .zero)
    gate.touched(at: start)
    #expect(gate.wait(at: start) == .milliseconds(900))
    #expect(gate.wait(at: start + .milliseconds(400)) == .milliseconds(500))
    gate.touched(at: start + .milliseconds(400))
    #expect(gate.wait(at: start + .milliseconds(900)) == .milliseconds(400))
    #expect(gate.wait(at: start + .seconds(2)) == .zero)
  }

  @Test func asksOnceForEachText() {
    var gate = CheckGate()
    #expect(gate.wants("I have went home", in: Field()))
    gate.started("I have went home")
    #expect(!gate.wants("I have went home", in: Field()))
    #expect(!gate.wants("I have went home ", in: Field()))
    #expect(gate.wants("I have went home now", in: Field()))
    gate.forget()
    #expect(gate.wants("I have went home", in: Field()))
  }

  /// The person fixes the first sentence and wrote a second one after the check.
  @Test func aFixSaysNothingAboutNewWords() {
    var gate = CheckGate()
    gate.started("I have went home.")
    let isAll = gate.finished("I went home.", now: "I went home. ", in: Field())
    #expect(isAll)
    #expect(!gate.wants("I went home. ", in: Field()))
    let isAllAgain = gate.finished("I went home.", now: "I went home. She go to school.", in: Field())
    #expect(!isAllAgain)
    #expect(gate.wants("I went home. She go to school.", in: Field()))
  }

  @Test func needsEnoughText() {
    #expect(!CheckGate.isEnough("Hello there"))
    #expect(CheckGate.isEnough("Hello there Ana"))
    #expect(!CheckGate.isEnough("今天天气好"))
    #expect(CheckGate.isEnough("今天天气很好"))
  }

  @Test func leavesFieldsAloneThatAreNoWriting() {
    let gate = CheckGate()
    #expect(!gate.wants("one two three four", in: Field(kind: .search)))
    #expect(!gate.wants("one two three four", in: Field(isPrivate: true)))
  }
}
