import Testing

@testable import LegatoKeys

struct ShiftTests {
  @Test func oneTapIsForOneLetter() {
    var shift = ShiftState()
    shift.tap(at: 0)
    #expect(shift.mode == .on)
    shift.typed()
    #expect(shift.mode == .off)
  }

  @Test func twoFastTapsLock() {
    var shift = ShiftState()
    shift.tap(at: 0)
    shift.tap(at: 0.2)
    #expect(shift.mode == .locked)
    shift.typed()
    shift.follow(wantsCapital: false)
    #expect(shift.mode == .locked)
    shift.tap(at: 3)
    #expect(shift.mode == .off)
  }

  @Test func twoSlowTapsDoNot() {
    var shift = ShiftState()
    shift.tap(at: 0)
    shift.tap(at: 1)
    #expect(shift.mode == .off)
  }

  @Test func locksAlsoWhenTheSentenceStarts() {
    var shift = ShiftState()
    shift.follow(wantsCapital: true)
    #expect(shift.mode == .on)
    shift.tap(at: 0)
    #expect(shift.mode == .off)
    shift.tap(at: 0.2)
    #expect(shift.mode == .locked)
  }

  @Test func thePersonWinsOverTheText() {
    var shift = ShiftState()
    shift.follow(wantsCapital: true)
    shift.tap(at: 0)
    shift.follow(wantsCapital: true)
    #expect(shift.mode == .off)
    shift.typed()
    shift.follow(wantsCapital: true)
    #expect(shift.mode == .on)
    shift.tap(at: 5)
    shift.reset()
    shift.follow(wantsCapital: true)
    #expect(shift.mode == .on)
  }

  @Test(arguments: [
    "", "Done. ", "Main St. ", "Really?! ", "One\n", "One\n\n", "He said \"no.\" ", "Done. “", "好。 ", "Well… ", "(",
  ]) func aSentenceStarts(_ before: String) {
    #expect(Capitalization.sentences.wantsCapital(after: before))
  }

  @Test(arguments: [
    "Done.", "one ", "e.g. ", "Hello, ", "Dr. ", "3.", "a (", "one, \"", "At 5 p.m. ", "milk, etc. ", "kommen evtl. ",
    "um ca. ", "usw. ", "prends qqch. ", "(inkl. ",
  ])
  func noSentenceStarts(_ before: String) {
    #expect(!Capitalization.sentences.wantsCapital(after: before))
  }

  @Test func theOtherKinds() {
    #expect(Capitalization.words.wantsCapital(after: "Anna "))
    #expect(!Capitalization.words.wantsCapital(after: "An"))
    #expect(Capitalization.all.wantsCapital(after: "AN"))
    #expect(!Capitalization.none.wantsCapital(after: ""))
  }
}

struct TypingRulesTests {
  private let rules = TypingRules(smartQuotes: true)

  @Test func twoSpacesMakeAPeriod() {
    #expect(rules.change(for: " ", after: "Hello ", followsSpaceKey: true) == .init(delete: 1, insert: ". "))
    #expect(rules.change(for: " ", after: "(Hello) ", followsSpaceKey: true) == .init(delete: 1, insert: ". "))
    let off = TypingRules(doubleSpaceIsPeriod: false)
    #expect(off.change(for: " ", after: "Hello ", followsSpaceKey: true) == .init(insert: " "))
  }

  @Test(arguments: ["Room 5 ", "Hello. ", "Hello  ", "", " ", "see example.com ", "https://a.io/b "])
  func twoSpacesStay(_ before: String) {
    #expect(rules.change(for: " ", after: before, followsSpaceKey: true) == .init(insert: " "))
  }

  @Test func aPickedWordHasItsSpace() {
    #expect(rules.change(for: " ", after: "tomorrow ", followsPickedWord: true) == .init(insert: ""))
    #expect(rules.change(for: " ", after: "tomorrow", followsPickedWord: true) == .init(insert: " "))
    #expect(rules.change(for: " ", after: "tomorrow ", followsSpaceKey: true) == .init(delete: 1, insert: ". "))
  }

  @Test func aSpaceThatWasThereMakesNoPeriod() {
    #expect(rules.change(for: " ", after: "Hello ", followsSpaceKey: false) == .init(insert: " "))
  }

  @Test(arguments: [".", ",", "!", "?", ":", ";"]) func theSpaceOfAPickedWordGoes(_ sign: String) {
    #expect(rules.change(for: sign, after: "Hello ", followsPickedWord: true) == .init(delete: 1, insert: sign))
    #expect(rules.change(for: sign, after: "Hello ") == .init(insert: sign))
  }

  @Test func frenchKeepsTheSpaceBeforeAQuestionMark() {
    let french = TypingRules(keepsSpaceBeforeMarks: true)
    #expect(french.change(for: "?", after: "Bonjour ", followsPickedWord: true) == .init(insert: "?"))
    #expect(french.change(for: ",", after: "Bonjour ", followsPickedWord: true) == .init(delete: 1, insert: ","))
  }

  @Test func quotesBendOnlyWhenTheAppAsks() {
    #expect(rules.change(for: "'", after: "don").insert == "’")
    #expect(rules.change(for: "'", after: "say ").insert == "‘")
    #expect(rules.change(for: "\"", after: "").insert == "“")
    #expect(rules.change(for: "\"", after: "“Yes").insert == "”")
    #expect(TypingRules().change(for: "'", after: "don").insert == "'")
  }

  @Test func quotesStayStraightAfterADigitAndInALink() {
    #expect(rules.change(for: "'", after: "6").insert == "'")
    #expect(rules.change(for: "\"", after: "6'2").insert == "\"")
    #expect(rules.change(for: "'", after: "https://a.io/it").insert == "'")
  }
}
