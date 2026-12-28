import Foundation
import Testing

@testable import LegatoKeys

/// Each habit alone and all of them together.
private enum Habit: CaseIterable, CustomTestStringConvertible {
  case plain, countsCharacters, isLate, showsLittle, showsSentence, all
  var testDescription: String { "\(self)" }

  @MainActor func apply(to document: FakeDocument) {
    if self == .countsCharacters || self == .all { document.counting = .characters }
    if self == .isLate || self == .all { document.lag = 1 }
    if self == .showsLittle || self == .all { document.window = 40 }
    if self == .showsSentence || self == .all { document.showsSentence = true }
  }
}

@MainActor private func editor(_ document: FakeDocument) -> DocumentEditor {
  DocumentEditor(document, patience: 4) { await Task.yield() }
}
@MainActor private func editor(_ document: GuessingDocument) -> DocumentEditor {
  DocumentEditor(document, patience: 4) { await document.pause() }
}

@MainActor struct ApplyTests {
  @Test(arguments: Habit.allCases) private func changesTheWordAndPutsTheCursorBack(_ habit: Habit) async throws {
    let document = FakeDocument("I have went home and slept.")
    habit.apply(to: document)
    let text = document.text
    try await editor(document).apply([edit("have went", "went", in: text)], to: text)
    #expect(document.marked == "I went home and slept.|")
  }

  @Test(arguments: Habit.allCases) private func keepsTheCursorWhereThePersonWas(_ habit: Habit) async throws {
    let document = FakeDocument("she go to school, he go home", cursor: 12)
    habit.apply(to: document)
    let text = document.text
    try await editor(document).apply(
      [edit("she go", "She goes", in: text), edit("he go home", "he goes home", in: text)], to: text)
    #expect(document.marked == "She goes to sc|hool, he goes home")
  }

  @Test(arguments: Habit.allCases) private func worksAroundSignsOfMoreThanOneUnit(_ habit: Habit) async throws {
    let document = FakeDocument("👩‍👩‍👧 teh 🇨🇭 flag e\u{301}t un cafe\u{301}, 今天天气很好", cursor: 1)
    habit.apply(to: document)
    // `after` shows 40 characters, which is all of it.
    let text = document.text
    try await editor(document).apply(
      [edit("teh", "the", in: text), edit("🇨🇭", "🇫🇷", in: text), edit("天气", "天氣", in: text)], to: text)
    #expect(document.marked == "👩‍👩‍👧| the 🇫🇷 flag e\u{301}t un cafe\u{301}, 今天天氣很好")
  }

  @Test(arguments: [Habit.plain, .countsCharacters, .isLate, .showsLittle])
  private func worksOverLines(_ habit: Habit) async throws {
    let document = FakeDocument("Hi Ana,\r\nI has a question.\r\nThanks")
    habit.apply(to: document)
    let text = document.text
    try await editor(document).apply([edit("has", "have", in: text), edit("Thanks", "Thanks!", in: text)], to: text)
    #expect(document.marked == "Hi Ana,\r\nI have a question.\r\nThanks!|")
  }

  @Test func changesOnlyTheSmallestPart() async throws {
    let document = FakeDocument("Their going home")
    let text = document.text
    try await editor(document).apply([edit("Their going", "Theirs going", in: text)], to: text)
    #expect(document.text == "Theirs going home")
    // One move, one insert, one step and back to look at it, one move back.
    #expect(document.changes == 5)
  }

  @Test func findsTheTextWhenThePersonTypedOn() async throws {
    let checked = "I have went home"
    let document = FakeDocument("I have went home yesterday and")
    try await editor(document).apply([edit("have went", "went", in: checked)], to: checked)
    #expect(document.marked == "I went home yesterday and|")
  }

  @Test func findsTheTextWhenTheWindowMovedOn() async throws {
    let long = "The first sentence is right. The second one have a mistake."
    let document = FakeDocument(long + " And more came after it.")
    document.window = 60
    try await editor(document).apply([edit("have a", "has a", in: long)], to: long)
    #expect(document.text == "The first sentence is right. The second one has a mistake. And more came after it.")
  }

  @Test func stopsWhenTheTextIsAnother() async {
    let document = FakeDocument("Something else is here now.")
    let checked = "I have went home"
    await #expect(throws: DocumentError.changed) {
      try await editor(document).apply([edit("have went", "went", in: checked)], to: checked)
    }
    #expect(document.changes == 0)
  }

  @Test func stopsWhenTheTextIsThereTwice() async {
    let document = FakeDocument("Well. I have went home. I have went home.")
    let checked = "I have went home."
    await #expect(throws: DocumentError.changed) {
      try await editor(document).apply([edit("have went", "went", in: checked)], to: checked)
    }
    #expect(document.changes == 0)
  }

  /// The person changed the text after the check. The last sentence fits a place, and nobody knows if it is its own.
  @Test(arguments: [
    ("We was home. All good. We was home.", "We was home. All fine. We was home."),
    ("We was home.\nAll good.\nWe was home.", "We was home.\nAll fine.\nWe was home."),
    ("We was home. All good. We was home.", "We was home. Then it rained."),
    ("All good. We was home.", "We was home. All fine. We was home."),
  ])
  func aSentenceThatIsThereTwiceIsNoPlace(_ checked: String, _ text: String) async {
    let document = FakeDocument(text)
    let start = checked.utf16.count - 9
    let last = DocumentEdit(range: start..<start + 3, original: "was", replacement: "were")
    await #expect(throws: DocumentError.changed) { try await editor(document).apply([last], to: checked) }
    #expect(document.marked == text + "|")
    #expect(document.changes == 0)
  }

  /// The app shows no first sentence, and the piece that it shows stands in the checked text once.
  @Test func findsTheSecondOfTwoEqualSentences() async throws {
    let checked = "We was home. All good. We was home."
    let document = FakeDocument(checked + " Then it rained.")
    document.window = 39
    let second = DocumentEdit(range: 26..<29, original: "was", replacement: "were")
    try await editor(document).apply([second], to: checked)
    #expect(document.marked == "We was home. All good. We were home. Then it rained.|")
  }

  @Test func stopsWhenTheEditDoesNotFitItsText() async {
    let document = FakeDocument("I have went home")
    await #expect(throws: DocumentError.changed) {
      try await editor(document).apply(
        [DocumentEdit(range: 2..<6, original: "went", replacement: "x")], to: "I have went home")
    }
    #expect(document.changes == 0)
  }

  @Test(arguments: 1...3) func stopsWhenTheAppChangesTheTextInBetween(_ change: Int) async {
    let document = FakeDocument("she go home and he go to work")
    document.interruption = (change, { $0.write("The app put another text here") })
    let text = document.text
    await #expect(throws: DocumentError.self) {
      try await editor(document).apply(
        [edit("she go", "She goes", in: text), edit("he go to", "he goes to", in: text)], to: text)
    }
    #expect(document.text.contains("text"))
  }

  @Test func putsTheOldWordBackWhenTheFieldIsFull() async {
    let document = FakeDocument("I go home")
    document.limit = 9
    let text = document.text
    let editor = editor(document)
    await #expect(throws: DocumentError.putBack) {
      try await editor.apply([edit("go", "was going", in: text)], to: text)
    }
    #expect(document.marked == "I go home|")
    #expect(editor.lostText == nil)
  }

  @Test func learnsOnceHowTheAppCounts() async throws {
    let document = FakeDocument("I saw teh 🙂🙂🙂🙂 again")
    document.counting = .characters
    let editor = editor(document)
    let text = document.text
    try await editor.apply([edit("teh", "the", in: text)], to: text)
    #expect(document.marked == "I saw the 🙂🙂🙂🙂 again|")
    #expect(editor.counting == .characters)
    let changes = document.changes
    try await editor.undo()
    #expect(document.marked == "I saw teh 🙂🙂🙂🙂 again|")
    // One move there, two deletes, one insert, one move back.
    #expect(document.changes == changes + 5)
  }

  @Test func changesInsideASelectionAtOnce() async throws {
    let document = FakeDocument("Keep this. she go home. Keep that.")
    document.select("she go home.")
    let editor = editor(document)
    #expect(editor.snapshot.text == "she go home.")
    try await editor.apply([edit("she go", "She goes", in: "she go home.")], to: "she go home.")
    #expect(document.marked == "Keep this. She goes home.| Keep that.")
    // One insert, and one step and back to look at it.
    #expect(document.changes == 3)
  }

  @Test func changesOutsideASelection() async throws {
    let document = FakeDocument("she go home. Keep that.")
    document.select("that")
    try await editor(document).apply([edit("she go", "She goes", in: "she go home.")], to: "she go home.")
    #expect(document.marked == "She goes home. Keep that|.")
  }

  /// The proxy guesses that the cursor comes out at the end.
  @Test func looksWhereTheCursorComesOutOfASelection() async throws {
    let app = FakeDocument("she go home. Keep that.")
    app.leavesAtTheStart = true
    app.select("that")
    let editor = editor(GuessingDocument(app))
    try await editor.apply([edit("she go", "She goes", in: "she go home.")], to: "she go home.")
    #expect(app.text == "She goes home. Keep that.")
  }

  /// After the line break the proxy shows nothing, but a step to the right goes over it.
  @Test(arguments: ["bred", "i like bred", "like"])
  func changesOutsideASelectionAtTheEndOfALine(_ selected: String) async throws {
    let app = FakeDocument("Hi Ana\ni like bred\nTom")
    app.showsParagraph = true
    app.select(selected)
    let text = "i like bred"
    let edits = [edit("i", "I", in: text), edit("bred", "bread", in: text)]
    try await editor(GuessingDocument(app)).apply(edits, to: text)
    #expect(app.text == "Hi Ana\nI like bread\nTom")
  }
}

@MainActor struct ReplaceTests {
  /// Letters with signs: a delete takes one sign, and a character has some of them.
  @Test(arguments: [
    ("พรุ่งนี้เจอกันที่ร้านกาแฟนะ", "เจอกันพรุ่งนี้ที่ร้านกาแฟ"),
    ("मैं कल दिल्ली जाऊंगा", "कल मैं दिल्ली जाऊँगा।"),
    ("שָׁלוֹם חָבֵר", "היי"),
    ("أُرِيدُ أَنْ أَذْهَبَ", "سأذهب"),
    ("한국어로 써요", "안녕하세요"),
  ]) func replacesLettersWithSigns(_ old: String, _ new: String) async throws {
    let document = FakeDocument(old)
    document.splitsLetters = true
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: new)
    #expect(document.text == new)
    try await editor.undo()
    #expect(document.text == old)
  }

  @Test(arguments: [
    ("The bank is closed. I went to the bank and the bank was full.", "I went to the credit union and"),
    ("bank here, and a bank there", "bank here, and a credit union there"),
  ]) func replacesTheSelectedOneOfTheSameWords(_ text: String, _ part: String) async throws {
    let document = FakeDocument(text)
    document.select("bank", 1)
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: "credit union")
    #expect(document.text.contains(part))
    #expect(document.text.ranges(of: "credit union").count == 1)
  }

  /// The last two have an empty line at the end or at the start.
  @Test(arguments: ["Hi Ana.  See you.", "Hi Ana.  \n", "  Hi Ana."])
  func leavesASelectionThatIOSCut(_ text: String) async {
    let document = FakeDocument(text)
    document.select(text)
    let editor = editor(document)
    await #expect(throws: DocumentError.changed) { try await editor.replace(editor.snapshot, with: "Hello") }
    await #expect(throws: DocumentError.changed) {
      try await editor.apply([edit("Hi", "Hello", in: text)], to: text)
    }
    #expect(document.changes == 0)
    #expect(editor.lostText == nil)
  }

  @Test func theSameAnswerIsNoStep() async throws {
    let document = FakeDocument("I have went home. See you")
    let editor = editor(document)
    try await editor.apply([edit("have went", "went", in: document.text)], to: document.text)
    #expect(editor.canUndo)
    try await editor.replace(editor.snapshot, with: "I went home. See you")
    #expect(!editor.canUndo)
  }

  /// The answer is longer than what the app shows of it.
  @Test(arguments: [
    (window: 40, isParagraph: false, new: "Could you please send me the file soon? I need it for the customer."),
    (window: 25, isParagraph: false, new: "Hello Ana 👩‍👩‍👧,\n\nCould you please send me the file 🇨🇭?\n\nThank you 🙂"),
    (window: 300, isParagraph: true, new: "Hello Ana,\n\nCould you please send me the file?\nWhen is the meeting?"),
  ]) func undoWorksWhenTheAppShowsOnlyTheEnd(_ window: Int, _ isParagraph: Bool, _ new: String) async throws {
    let start = "Hey, can u send the file?"
    let document = FakeDocument(start)
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: new)
    (document.window, document.showsParagraph) = (window, isParagraph)
    try await editor.undo()
    #expect(document.marked == start + "|")
  }

  /// A native field shows two sentences, and nothing before the cursor at the start of one.
  @Test(arguments: [
    "Hi Ana,\n\nHe goes home. Do you want to see the dog? I can bring photos.\n\n- Bread 🍞\n- Bikes\n\nThank you 👩‍👩‍👧",
    "He goes home.  She said \"no.\" And then?",
  ]) func undoGoesSentenceBySentence(_ new: String) async throws {
    let start = "Keep this. And that. he go home"
    let app = FakeDocument(start)
    app.showsSentence = true
    let document = GuessingDocument(app)
    let editor = editor(document)
    #expect(editor.snapshot.text == "And that. he go home")
    try await editor.replace(editor.snapshot, with: new)
    #expect(app.text == "Keep this. " + new)
    try await editor.undo()
    #expect(app.marked == start + "|")
  }

  @Test func undoWritesNothingIntoAnotherField() async throws {
    let document = FakeDocument("Hey, can u send it")
    document.showsParagraph = true
    var isUndo = false
    let editor = DocumentEditor(document, patience: 4) {
      // After the first piece is gone.
      if isUndo, document.text == "Hello Ana," { document.becomeAnother("Another field") }
      await Task.yield()
    }
    try await editor.replace(editor.snapshot, with: "Hello Ana,\nCould you please send it?")
    document.lag = 1
    isUndo = true
    await #expect(throws: DocumentError.refused) { try await editor.undo() }
    #expect(document.text == "Another field")
    #expect(editor.lostText == "Hey, can u send it")
  }

  @Test func undoKeepsTheTextWhenAPartOfItIsAnother() async throws {
    let new = "Could you please send me the file as soon as you can? I need it for the customer."
    let document = FakeDocument("Hey, can u send it")
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: new)
    document.window = 40
    // The app changed the start, and only the end is visible.
    document.write("Can I ask you to send me the thing as soon as you can? I need it for the customer.")
    let other = document.text
    await #expect(throws: DocumentError.refused) { try await editor.undo() }
    #expect(document.text == other)
    #expect(editor.lostText == "Hey, can u send it")
  }

  @Test(arguments: Habit.allCases) private func replacesTheVisibleText(_ habit: Habit) async throws {
    let document = FakeDocument("  pls send the file 📎 asap  ")
    habit.apply(to: document)
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: "Could you please send the file today?")
    #expect(document.text == "  Could you please send the file today?  ")
  }

  @Test func replacesOnlyTheSelection() async throws {
    let document = FakeDocument("One. two two two. Three.")
    document.select("two two two.")
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: "Two.")
    #expect(document.marked == "One. Two.| Three.")
  }

  /// The person selected the same word at another place before the answer came. The text on one side can be the same.
  @Test(arguments: [
    ("I went to the bank today.\nShe sat on the bank all day.", 300, false),
    ("I went to the bank today.\nShe sat on the bank all day.", 12, false),
    ("I went to the bank today.\nShe sat on the bank all day.", 300, true),
    ("I went to the bank today.\nI went to the bank all day.", 300, true),
    ("I went to the bank today.\nShe sat on the bank today.", 300, true),
  ]) func findsTheSelectionByTheTextAroundIt(_ text: String, _ window: Int, _ isParagraph: Bool) async {
    let document = FakeDocument(text)
    (document.window, document.showsParagraph) = (window, isParagraph)
    document.select("bank")
    let editor = editor(document)
    let old = editor.snapshot
    let new = text.replacing("bank today", with: "bakery today", maxReplacements: 1)
    document.select("bank", 1)
    do {
      try await editor.replace(old, with: "bakery")
      #expect(document.text == new)
    } catch {
      #expect(error == .changed)
      #expect(document.text == text)
    }
    // At the old place it is right, also when the app shows more of the text now.
    document.write(text)
    document.window = 300
    document.select("bank")
    try? await editor.replace(old, with: "bakery")
    #expect(document.text == new)
  }

  @Test func leavesAnotherWordAtTheSamePlace() async {
    let document = FakeDocument("I went to the bank today.")
    document.select("bank")
    let editor = editor(document)
    let old = editor.snapshot
    document.write("I went to the bonk today.")
    document.select("bonk")
    await #expect(throws: DocumentError.changed) { try await editor.replace(old, with: "bakery") }
    #expect(document.text == "I went to the bonk today.")
  }

  @Test func replacesTheSelectionThatIsGone() async throws {
    let document = FakeDocument("One. two two two. Three.")
    document.select("two two two.")
    let editor = editor(document)
    let old = editor.snapshot
    document.moveCursor(by: 0)
    try await editor.replace(old, with: "Two.")
    #expect(document.text == "One. Two. Three.")
  }

  @Test func leavesAnotherDocumentAlone() async {
    let document = FakeDocument("The first message")
    let editor = editor(document)
    let old = editor.snapshot
    document.becomeAnother("The second one")
    await #expect(throws: DocumentError.changed) { try await editor.replace(old, with: "New") }
    #expect(document.text == "The second one")
  }

  @Test(arguments: Habit.allCases) private func undoGivesTheOldTextBack(_ habit: Habit) async throws {
    let start = "Hey 👋 can u send it"
    let document = FakeDocument(start)
    habit.apply(to: document)
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: "Hello, could you send it, please?")
    #expect(editor.canUndo)
    try await editor.undo()
    #expect(document.marked == start + "|")
    #expect(!editor.canUndo)
  }

  @Test func undoWorksAfterMoreTyping() async throws {
    let document = FakeDocument("she go home. ")
    let editor = editor(document)
    let text = editor.snapshot.text
    try await editor.apply([edit("she go", "She goes", in: text)], to: text)
    editor.type(.init(insert: "Then"))
    try await editor.undo()
    #expect(document.marked == "she go home. Then|")
  }

  /// `place`: the sentence that was fixed.
  @Test(arguments: [" ", "\n"], [0, 2])
  func undoLeavesAnEqualSentenceAlone(_ space: String, _ place: Int) async throws {
    var sentences = ["We were home.", "All good.", "We were home."]
    sentences[place] = "We was home."
    let document = FakeDocument(sentences.joined(separator: space))
    let editor = editor(document)
    try await editor.apply([edit("was", "were", in: document.text)], to: document.text)
    let changed = document.text.replacing("good", with: "fine")
    document.write(changed)
    await #expect(throws: DocumentError.changed) { try await editor.undo() }
    #expect(document.marked == changed + "|")
  }

  /// The text goes on for longer than the piece that the app shows.
  @Test func undoFindsTheOnlyOneOfTheSentences() async throws {
    let document = FakeDocument("We were home. All good. We was home.")
    document.window = 40
    let editor = editor(document)
    try await editor.apply([edit("was", "were", in: document.text)], to: document.text)
    editor.type(.init(insert: " Then it rained."))
    try await editor.undo()
    #expect(document.marked == "We were home. All good. We was home. Then it rained.|")
  }

  /// The cursor is at the start of the next sentence, so the app shows nothing of the changed text.
  @Test func undoComesBackFromTheNextSentence() async throws {
    let document = FakeDocument("she go home. ", cursor: 12)
    document.showsSentence = true
    let editor = editor(document)
    try await editor.apply([edit("go", "goes", in: document.text)], to: document.text)
    document.write(document.text + "Then it rained.")
    document.moveCursor(by: -15)
    #expect(document.before == nil)
    try await editor.undo()
    #expect(document.text == "she go home. Then it rained.")
  }

  @Test func undoOfSeveralEditsIsOneStep() async throws {
    let document = FakeDocument("she go home, he go to work")
    let editor = editor(document)
    let text = editor.snapshot.text
    try await editor.apply([edit("she go", "She goes", in: text), edit("he go to", "he goes to", in: text)], to: text)
    #expect(document.text == "She goes home, he goes to work")
    try await editor.undo()
    #expect(document.marked == text + "|")
  }

  /// The cursor goes to the end of the answer. There the app shows only the end of the text, without the old place of
  /// the cursor.
  @Test func undoWorksWhenTheOldCursorIsOutOfSight() async throws {
    let start = "The package came late. The driver had an accident, but all of the boxs are fine."
    let document = FakeDocument(start, cursor: 3)
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: start.replacing("boxs", with: "boxes"))
    document.window = 60
    try await editor.undo()
    #expect(document.text == start)
  }

  /// "When" begins a sentence and "when" does not, so after the fixes a native field shows less of the text.
  @Test(arguments: [5, 24, 38]) func undoFindsTheFixesThatAreOutOfSight(_ cursor: Int) async throws {
    let start = "I has a question for you. when is the meeting tomorow?"
    let app = FakeDocument(start, cursor: cursor)
    let document = GuessingDocument(app)
    let editor = editor(document)
    let edits = [("has", "have"), ("when", "When"), ("tomorow", "tomorrow")].map { edit($0.0, $0.1, in: start) }
    try await editor.apply(edits, to: start)
    app.showsSentence = true
    #expect(await editor.prove())
    try await editor.undo()
    await document.rest()
    #expect(app.marked == String(start.prefix(cursor)) + "|" + start.dropFirst(cursor))
  }

  /// `steps`: the person moved before the Undo.
  @Test(arguments: [0, 5]) func undoFindsAnAnswerBehindTheCursor(_ steps: Int) async throws {
    let app = FakeDocument("she go home, he go to work", cursor: 0)
    let document = GuessingDocument(app)
    let editor = editor(document)
    try await editor.apply([edit("he go to work", "he works. He is nice", in: app.text)], to: app.text)
    app.showsSentence = true
    editor.moveCursor(by: steps)
    #expect(await editor.prove())
    try await editor.undo()
    await document.rest()
    #expect(app.marked == (steps == 0 ? "|she go home, he go to work" : "she go home, he go to work|"))
  }

  /// The message was sent, and nothing of it belongs into the empty field.
  @Test func undoWritesNothingIntoAnEmptyField() async throws {
    let app = FakeDocument("你好。我来。")
    let editor = editor(GuessingDocument(app))
    try await editor.apply([edit("你好", "您好", in: app.text), edit("我来", "我去", in: app.text)], to: app.text)
    app.write("")
    _ = await editor.prove()
    await #expect(throws: DocumentError.self) { try await editor.undo() }
    #expect(app.text.isEmpty)
  }

  @Test func undoStopsInAnotherDocument() async throws {
    let document = FakeDocument("she go home")
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: "She goes home")
    document.becomeAnother("She goes home")
    #expect(!editor.canUndo)
    await #expect(throws: DocumentError.changed) { try await editor.undo() }
  }
}

@MainActor struct TypingTests {
  @Test func replacesTheWordBeforeTheCursor() {
    let document = FakeDocument("I saw teh", cursor: 9)
    #expect(editor(document).replaceWord("teh", with: "the", ending: " "))
    #expect(document.marked == "I saw the |")
    // Two letters and one insert: the "t" stays.
    #expect(document.changes == 3)
  }

  @Test func leavesAWordThatIsNotThere() {
    let document = FakeDocument("I saw it")
    #expect(!editor(document).replaceWord("teh", with: "the"))
    #expect(document.text == "I saw it")
  }

  /// "teh" becomes "the" in the same moment. An app knows its Send key only by a line break that comes alone.
  @Test(arguments: ["see you teh", "see you the", ""]) func theReturnKeyComesAlone(_ text: String) async {
    let app = FakeDocument(text)
    app.sendsOnReturn = true
    let document = GuessingDocument(app)
    let editor = editor(document)
    editor.replaceWord("teh", with: "the")
    editor.type(TypingRules.Change(insert: "\n"))
    #expect(document.before == text.replacing("teh", with: "the") + "\n")
    await document.rest()
    #expect(app.sent == [text.replacing("teh", with: "the")])
    #expect(app.text.isEmpty)
  }

  @Test func aReturnAtTheStartStaysThere() {
    let document = GuessingDocument(FakeDocument("Hello", cursor: 0))
    editor(document).type(TypingRules.Change(insert: "\n"))
    #expect(document.before == "\n")
    #expect(document.after == "Hello")
  }

  /// At the start of the text a step that is too long stops there and looks right, so it says nothing.
  @Test(arguments: [FakeDocument.Counting.units, .characters], [false, true])
  func aStepToTheStartOfTheTextLearnsNothing(_ counting: FakeDocument.Counting, _ goesBack: Bool) async throws {
    let app = FakeDocument("👋🏽 hi ana", cursor: 1)
    app.counting = counting
    let document = GuessingDocument(app)
    let editor = editor(document)
    try await editor.learnStep(by: -1)
    #expect(app.marked == "|👋🏽 hi ana")
    if goesBack {
      try await editor.learnStep(by: 1)
      await document.rest()
      #expect(app.marked == "👋🏽| hi ana")
    }
    try await editor.replace(editor.snapshot, with: "Sounds good 👍")
    #expect(app.text == "Sounds good 👍")
  }

  @Test(arguments: [FakeDocument.Counting.units, .characters], ["👩‍👩‍👧", "😀", "\r\n"])
  func theFirstStepOverAnEmojiLearns(_ counting: FakeDocument.Counting, _ sign: String) async throws {
    let app = FakeDocument("I love you all \(sign) so much", cursor: 16)
    app.counting = counting
    let document = GuessingDocument(app)
    let editor = editor(document)
    #expect(!editor.moveCursor(by: -1))
    try await editor.learnStep(by: -1)
    await document.rest()
    #expect(app.marked == "I love you all |\(sign) so much")
    #expect(editor.counting == (counting == .units ? .units : .characters))
    #expect(editor.moveCursor(by: 1))
    await document.rest()
    #expect(app.marked == "I love you all \(sign)| so much")
  }

  @Test func aStepOverLettersWaitsForNothing() {
    let document = FakeDocument("Hello 😀")
    #expect(!editor(document).moveCursor(by: -1))
    #expect(document.changes == 0)
    #expect(DocumentEditor(document, countsUnits: true).moveCursor(by: -1))
    #expect(document.marked == "Hello |😀")
    #expect(editor(document).moveCursor(by: -1))
    #expect(document.marked == "Hello| 😀")
  }

  @Test(arguments: [FakeDocument.Counting.units, .characters])
  func theSpaceBarMovesByCharacters(_ counting: FakeDocument.Counting) async throws {
    let document = FakeDocument("👩‍👩‍👧🇨🇭ab")
    document.counting = counting
    let editor = editor(document)
    // It learns the counting with the first change.
    try await editor.replace(editor.snapshot, with: "👩‍👩‍👧🇨🇭abc")
    if counting == .characters {
      try await editor.apply([edit("👩‍👩‍👧", "👧", in: document.text)], to: document.text)
      #expect(document.marked == "👧🇨🇭abc|")
      try await editor.learnStep(by: -4)
      #expect(document.marked == "👧|🇨🇭abc")
    } else {
      try await editor.learnStep(by: -4)
      #expect(document.marked == "👩‍👩‍👧|🇨🇭abc")
      editor.moveCursor(by: 1)
      #expect(document.marked == "👩‍👩‍👧🇨🇭|abc")
    }
  }
}

private let long = "I love baking bread, riding my bike and walking my dogs"
private let longer = long + ". On Sunday we take the train to the sea and come back late in the evening"

@MainActor struct CursorTests {
  /// "really" keeps its last letters, and there the cursor would stand inside of the word.
  @Test(arguments: Habit.allCases) private func standsAfterTheAnswerAndGoesBack(_ habit: Habit) async throws {
    let document = FakeDocument("We was there and it was realy nice. Bye", cursor: 16)
    habit.apply(to: document)
    let text = "We was there and it was realy nice."
    let editor = editor(document)
    try await editor.apply(
      [DocumentEdit(range: 0..<35, original: text, replacement: "We were there and it was really nice.")], to: text)
    #expect(document.marked == "We were there and it was really nice.| Bye")
    try await editor.undo()
    #expect(document.marked == "We was there and| it was realy nice. Bye")
  }

  @Test func anUndoFollowsAPersonWhoMoved() async throws {
    let document = FakeDocument("We was there. Bye", cursor: 6)
    let editor = editor(document)
    try await editor.apply([edit("was", "were", in: document.text)], to: document.text)
    #expect(document.marked == "We were| there. Bye")
    editor.moveCursor(by: 7)
    try await editor.undo()
    #expect(document.marked == "We was there.| Bye")
  }
}

/// The proxy shows its own guess, and the app does something else.
@MainActor struct ProveTests {
  @Test(arguments: Habit.allCases) private func leavesTheTextAndTheCursor(_ habit: Habit) async {
    for cursor in [0, 1, 6, 13] {
      let document = FakeDocument("He go 😀 home 😀", cursor: cursor)
      habit.apply(to: document)
      let old = document.marked
      #expect(await editor(document).prove())
      #expect(document.marked == old)
    }
  }

  @Test(arguments: ["a", "ana", "Ana lives here. ana", ""])
  func showsTheFieldWhereTheCursorReallyIs(_ field: String) async {
    let app = FakeDocument("He go home. ")
    let document = GuessingDocument(app)
    let editor = editor(document)
    // The person taps into another field of the page, and types.
    app.write(field)
    editor.type(TypingRules.Change(delete: 0, insert: "x"))
    #expect(editor.snapshot.before == "He go home. x")
    #expect(await editor.prove())
    await document.rest()
    #expect(editor.snapshot.before == field + "x")
    #expect(app.marked == field + "x|")
  }

  /// The page does not tell a key right after the last step, so the keyboard knows some letters less or more.
  @Test(arguments: [
    ("I gave it to us", "I gave it to us "), ("I gave it to us", "I gave it to us a"),
    ("we were at the l", "we were at the"), ("the road zq", "the road zq12 zq"),
  ]) func goesBackWhenThePageHasAnotherText(_ known: String, _ text: String) async {
    let app = FakeDocument(known)
    let document = GuessingDocument(app)
    app.write(text)
    #expect(await editor(document).prove())
    await document.rest()
    #expect(app.marked == text + "|")
  }

  /// The "m" before the cursor is also the first letter of the text that the keyboard knows. One letter is no place.
  @Test func oneLetterThatIsTheSameIsNoPlace() async {
    let app = FakeDocument("my order is late")
    let document = GuessingDocument(app)
    let editor = editor(document)
    app.write("Hello Tom.")
    for sign in " I am" { editor.type(TypingRules.Change(insert: String(sign))) }
    #expect(await editor.prove())
    await document.rest()
    #expect(app.marked == "Hello Tom. I am|")
  }

  /// The person taps on a fix while the step runs.
  @Test func aFixWaitsForTheStep() async throws {
    let app = FakeDocument("I has a question")
    let document = GuessingDocument(app)
    let editor = editor(document)
    let proof = Task { await editor.prove() }
    while !editor.isBusy { await Task.yield() }
    try await editor.apply([edit("has", "have", in: app.text)], to: app.text)
    #expect(await proof.value)
    #expect(app.marked == "I have a question|")

    let next = Task { await editor.prove() }
    while !editor.isBusy { await Task.yield() }
    await editor.waitForStep()
    #expect(!editor.isBusy)
    #expect(await next.value)
  }

  /// The step back is told some ms after the first one, and a key before that would be gone again for a moment.
  @Test func waitsForTheNewsOfTheStepBack() async {
    let document = GuessingDocument(FakeDocument("see teh"))
    #expect(await editor(document).prove())
    let states = document.states
    await document.rest()
    #expect(document.states == states)
  }

  @Test func saysThatTheAppToldNothing() async {
    let document = GuessingDocument(FakeDocument("He go home"))
    #expect(await !DocumentEditor(document, pause: {}).prove())
  }

  @Test func leavesASelectionAlone() async {
    let document = FakeDocument("He go home")
    document.select("go")
    #expect(await !DocumentEditor(document, pause: {}).prove())
    #expect(document.changes == 0)
  }
}

@MainActor struct ConfirmTests {
  @Test(arguments: [1, 2, 6]) func waitsForTheApp(_ delay: Int) async throws {
    let app = FakeDocument("I has a question 🙂 for you")
    let document = GuessingDocument(app)
    document.delay = delay
    let editor = editor(document)
    try await editor.apply([edit("has", "have", in: app.text)], to: app.text)
    #expect(app.marked == "I have a question 🙂 for you|")
    try await editor.undo()
    #expect(app.marked == "I has a question 🙂 for you|")
  }

  @Test func believesAnAppThatTellsNothing() async throws {
    let app = FakeDocument("I has a question")
    let document = GuessingDocument(app)
    document.delay = 1000
    try await editor(document).apply([edit("has", "have", in: app.text)], to: app.text)
    #expect(document.states == 0)
    #expect(document.before == "I have a question")
  }

  @Test(arguments: [
    // The old text does not fit any more.
    (selected: "i like bread and bikes" as String?, limit: 20, hasOneLine: false, new: long),
    (selected: nil, limit: 0, hasOneLine: false, new: long),
    // Nobody knows what the field made of it, or which of the two equal parts it is.
    (selected: nil, limit: 45, hasOneLine: false, new: long + long),
    (selected: nil, limit: 500, hasOneLine: true, new: "- Bread\n- Bikes"),
  ]) func saysThatTheFieldTookOnlyAPart(_ selected: String?, _ limit: Int, _ hasOneLine: Bool, _ new: String) async {
    let app = FakeDocument("Baker. i like bread and bikes")
    if let selected { app.select(selected) }
    (app.limit, app.hasOneLine) = (limit, hasOneLine)
    let document = GuessingDocument(app)
    document.hidesInserts = true
    let editor = editor(document)
    let old = editor.snapshot
    await #expect(throws: DocumentError.refused) { try await editor.replace(old, with: new) }
    #expect(editor.lostText == old.text)
    #expect(!editor.canUndo)
  }

  /// A field with one line has the answer with spaces in the place of the breaks. The old text must not come behind it.
  @Test(arguments: [false, true], ["bread, milk, eggs", "Baker. i like bread and bikes"])
  func theOldTextDoesNotComeBehindTheAnswer(_ hidesInserts: Bool, _ text: String) async {
    let app = FakeDocument(text)
    app.hasOneLine = true
    let document = GuessingDocument(app)
    document.hidesInserts = hidesInserts
    let editor = editor(document)
    let new = "- Bread\n- Milk\n- Eggs, please"
    await #expect(throws: DocumentError.refused) { try await editor.replace(editor.snapshot, with: new) }
    await document.rest()
    #expect(app.text == "- Bread - Milk - Eggs, please")
    #expect(editor.lostText == text)
  }

  @Test(arguments: [
    // All of the text, and a selection at the end, in the middle and at the start.
    (text: "Baker. i like bread and bikes", selected: nil as String?, limit: 45, window: 300, delay: 2),
    (text: "Baker. i like bread and bikes", selected: "i like bread and bikes", limit: 45, window: 300, delay: 2),
    (text: "Baker. i like bread. And bikes 😀", selected: "i like bread.", limit: 45, window: 300, delay: 2),
    (text: "i like bread. And bikes", selected: "i like bread.", limit: 45, window: 300, delay: 2),
    // The field takes nothing, the app shows only the end, or it is slow.
    (text: "Baker. i like bread and bikes", selected: "i like bread and bikes", limit: 29, window: 300, delay: 2),
    (text: "Baker. i like bread and bikes", selected: nil, limit: 90, window: 40, delay: 2),
    (text: "Baker. i like bread and bikes", selected: nil, limit: 45, window: 300, delay: 5),
  ]) func theOldTextComesBackWhenTheNewOneIsTooLong(
    _ text: String, _ selected: String?, _ limit: Int, _ window: Int, _ delay: Int
  ) async {
    for hidesInserts in [false, true] {
      let app = FakeDocument(text)
      if let selected { app.select(selected) }
      (app.limit, app.window) = (limit, window)
      let document = GuessingDocument(app)
      (document.delay, document.hidesInserts) = (delay, hidesInserts)
      let editor = DocumentEditor(document, patience: 8) { await document.pause() }
      await #expect(throws: DocumentError.putBack) { try await editor.replace(editor.snapshot, with: longer) }
      await document.rest()
      #expect(app.text == text)
      #expect(editor.lostText == nil)
      #expect(!editor.canUndo)
    }
  }

  /// The delegate of the field says no to all of the new text. The deletes before it are gone with it, when they come
  /// together with it, or they are done.
  @Test(arguments: [
    (text: "Baker. i like bread", selected: "i like bread" as String?, limit: 40, new: long),
    (text: "i like bread and bikes", selected: "i like bread and bikes", limit: 60, new: longer),
    (text: "Baker. i like bread and bikes", selected: "i like bread", limit: 45, new: long),
    (text: "Baker. i like bread. Bye", selected: "i like bread.", limit: 50, new: long),
    (text: "i", selected: "i", limit: 45, new: "I think i can ride my bike and walk with my dogs"),
    (text: "i like bread and bikes", selected: nil, limit: 60, new: longer),
    (text: "Baker. i like bread", selected: nil, limit: 60, new: "Baker. " + longer),
    (text: "Bye\nAna", selected: nil, limit: 40, new: "Bye, and see you all at the lake on Sunday"),
    // The app shows nothing before the cursor at the end of these.
    (text: "Baker. i like bread. ", selected: "i like bread. ", limit: long.count + 9, new: longer),
    (text: "我喜欢面包。", selected: "我喜欢面包。", limit: 20, new: "我每天都喜欢烤面包，也喜欢骑自行车，还去湖边。你呢？"),
    (text: "我喜欢面包。", selected: nil, limit: 20, new: "每天早上我都喜欢烤面包，也喜欢骑自行车。还去湖边！"),
  ], [false, true]) func aFieldThatRefusesTheTextHasTheOldOneOnce(
    _ field: (text: String, selected: String?, limit: Int, new: String), _ areAlone: Bool
  ) async {
    // Before "。" the text is visible also without a selection.
    let app = FakeDocument(field.text, cursor: field.text.hasSuffix("。") ? 3 : nil)
    var end = app.selection.lowerBound
    if let selected = field.selected {
      app.select(selected)
      end = app.selection.upperBound
    }
    (app.limit, app.refusesLongTexts, app.showsSentence) = (field.limit, true, true)
    let document = GuessingDocument(app)
    document.areAlone = areAlone
    let editor = editor(document)
    await #expect(throws: DocumentError.putBack) { try await editor.replace(editor.snapshot, with: field.new) }
    await document.rest()
    #expect(app.text == field.text)
    #expect(app.selection == end..<end)
    #expect(editor.lostText == nil)
  }

  /// The words before it are the last ones of the answer, too. They are not the answer in another form.
  @Test func theOldTextComesBackBehindTheSameWords() async {
    let app = FakeDocument("Thank you! okay then.")
    (app.window, app.limit, app.refusesLongTexts) = (10, 21, true)
    let document = GuessingDocument(app)
    document.areAlone = true
    let editor = editor(document)
    #expect(editor.snapshot.text == "okay then.")
    let new = "Okay, I come at 8. Thank you!"
    await #expect(throws: DocumentError.putBack) { try await editor.replace(editor.snapshot, with: new) }
    await document.rest()
    #expect(app.marked == "Thank you! okay then.|")
  }

  /// Here the cursor comes out before the old text.
  @Test func findsTheOldTextAfterTheCursor() async {
    let app = FakeDocument("Baker, i like bread")
    app.select("i like bread")
    (app.limit, app.refusesLongTexts, app.leavesAtTheStart) = (40, true, true)
    let document = GuessingDocument(app)
    let editor = editor(document)
    await #expect(throws: DocumentError.putBack) { try await editor.replace(editor.snapshot, with: long) }
    await document.rest()
    #expect(app.marked == "Baker, i like bread|")
  }

  /// The part that the field took ends with the old text, or with a sentence, and then the app shows nothing of it.
  @Test(arguments: [("i", 10, "I think i can go"), ("i like bread", long.count + 2, longer)])
  func aPartOfTheNewTextIsNotTheOldOne(_ text: String, _ limit: Int, _ new: String) async {
    let app = FakeDocument(text)
    if text == "i" { app.select(text) }
    (app.limit, app.showsSentence) = (limit, true)
    let document = GuessingDocument(app)
    let editor = editor(document)
    await #expect(throws: DocumentError.putBack) { try await editor.replace(editor.snapshot, with: new) }
    await document.rest()
    #expect(app.marked == text + "|")
  }

  /// No spaces after a sentence, and the ten words that Safari shows are short.
  @Test(arguments: ["你好！请把文件发给我。谢谢你！", "请你在星期五之前把文件发给我，好吗？谢谢！"])
  func believesAChineseText(_ new: String) async throws {
    let app = FakeDocument("明天去公园。你来")
    app.window = 14
    let document = GuessingDocument(app)
    let editor = editor(document)
    try await editor.replace(editor.snapshot, with: new)
    #expect(app.marked == new + "|")
    try await editor.undo()
    #expect(app.marked == "明天去公园。你来|")
  }

  /// A page tells the kind of the field first, and then the keyboard still sees its own guess.
  @Test(arguments: 1...6) func changesNothingInAnotherFieldOfThePage(_ delay: Int) async {
    let app = FakeDocument("The food was good. And it were cold.")
    let document = GuessingDocument(app)
    (document.delay, document.tellsTwice) = (delay, true)
    let editor = DocumentEditor(document, patience: 8) { await document.pause() }
    let text = editor.snapshot.visible
    app.write("ana.miller.bern@example.com")
    await #expect(throws: DocumentError.changed) { try await editor.apply([edit("were", "was", in: text)], to: text) }
    #expect(app.text == "ana.miller.bern@example.com")
  }

  /// The step that looks at the result goes over the emoji, and nobody knows yet how this app counts one.
  @Test(arguments: [FakeDocument.Counting.units, .characters], [
    ("", "ok", "OK 👩‍👩‍👧", ""), ("", "ok", "👩‍👩‍👧", ""), ("", "ok", "OK 👩‍👩‍👧👩‍👩‍👧 🇨🇭", ""),
    ("", "ok", "OK 👩‍👩‍👧", ", see you there"),
    ("Keep this. ", "And that. ok", "It is okay for me and for all of us 👩‍👩‍👧", ""),
    ("Keep this. ", "And that. he go home", "He goes home. See you 😀", ""),
  ]) func theNewTextCanEndWithAnEmoji(
    _ counting: FakeDocument.Counting, _ texts: (before: String, old: String, new: String, after: String)
  ) async throws {
    for hidesInserts in [false, true] {
      let app = FakeDocument(texts.before + texts.old + texts.after)
      app.counting = counting
      if !texts.after.isEmpty { app.select(texts.old) }
      app.showsSentence = true
      let document = GuessingDocument(app)
      document.hidesInserts = hidesInserts
      let editor = editor(document)
      try await editor.replace(editor.snapshot, with: texts.new)
      await document.rest()
      #expect(app.marked == texts.before + texts.new + "|" + texts.after)
      // One emoji alone is a step to the start for every app.
      if texts.new.count > 1 { #expect(editor.counting == (counting == .units ? .units : .characters)) }
      try await editor.undo()
      #expect(app.marked == texts.before + texts.old + "|" + texts.after)
    }
  }

  /// The line ends after the emoji. There the guess of the proxy stops, and the app can be in the next line already.
  @Test(arguments: [FakeDocument.Counting.units, .characters])
  func anEmojiAtTheEndOfALineIsOneStep(_ counting: FakeDocument.Counting) async throws {
    let app = FakeDocument("Hi Ana 👋\nthanks for the invite, i come with tom 🎉\nsee you", cursor: 20)
    (app.counting, app.showsParagraph) = (counting, true)
    let editor = editor(GuessingDocument(app))
    try await editor.replace(editor.snapshot, with: "Thanks for the invite, I will come with Tom 🎉")
    #expect(app.marked == "Hi Ana 👋\nThanks for the invite, I will come with Tom 🎉|\nsee you")
  }

  @Test(arguments: [FakeDocument.Counting.units, .characters])
  func undoTakesAnEmojiAtTheEndOfALineAway(_ counting: FakeDocument.Counting) async throws {
    let app = FakeDocument("- Milk\n- Bread\n- Bikes", cursor: 11)
    app.counting = counting
    let editor = editor(GuessingDocument(app))
    app.showsParagraph = true
    try await editor.apply([edit("- Milk\n- Bread", "👍", in: app.text)], to: app.text)
    try await editor.undo()
    #expect(app.text == "- Milk\n- Bread\n- Bikes")
  }

  /// The step over the family goes into the next sentence and ends there, so the same step back is too long.
  @Test func findsTheWayBackFromTheEndOfTheText() async throws {
    let text = "Happy birthday 👨‍👩‍👧‍👦 to you too! Ana"
    for cursor in 0..<26 {
      let app = FakeDocument(text, cursor: cursor)
      (app.counting, app.showsSentence) = (.characters, true)
      let editor = editor(GuessingDocument(app))
      try await editor.apply([edit("too", "both", in: editor.snapshot.text)], to: editor.snapshot.text)
      #expect(app.text == "Happy birthday 👨‍👩‍👧‍👦 to you both! Ana")
    }
  }

  @Test(arguments: [FakeDocument.Counting.units, .characters], [20, 40, 52])
  func theOldTextComesBackWhenTheEmojiDoesNotFit(_ counting: FakeDocument.Counting, _ limit: Int) async {
    let app = FakeDocument("Baker. i like bread")
    (app.counting, app.limit) = (counting, limit)
    let document = GuessingDocument(app)
    document.hidesInserts = true
    let editor = editor(document)
    let new = "I like bread. And bikes, and the lake with you 👩‍👩‍👧"
    #expect("Baker. \(new)".count > limit)
    await #expect(throws: DocumentError.putBack) { try await editor.replace(editor.snapshot, with: "Baker. " + new) }
    await document.rest()
    #expect(app.marked == "Baker. i like bread|")
  }

  /// One letter that fits proves nothing: here the page put its own text into the field.
  @Test func nothingIsPutBackIntoAnotherText() async {
    let app = FakeDocument("Baker. i like bread")
    // One step and back, twelve deletes and the insert come first.
    app.interruption = (16, { $0.write("k") })
    let editor = editor(app)
    let new = "Baker. I take it, and more of it"
    await #expect(throws: DocumentError.refused) { try await editor.replace(editor.snapshot, with: new) }
    #expect(app.text == "k")
    #expect(editor.lostText == "Baker. i like bread")
  }

  /// The new text stays, so "your text is back" would be wrong.
  @Test func anUndoThatDoesNotFitGivesTheOldTextToCopy() async throws {
    let app = FakeDocument("i like bread and bikes")
    let editor = editor(GuessingDocument(app))
    try await editor.replace(editor.snapshot, with: "I like both")
    app.limit = 15
    await #expect(throws: DocumentError.refused) { try await editor.undo() }
    #expect(app.text == "I like both")
    #expect(editor.lostText == "i like bread and bikes")
  }

  /// The model gives its fixes in any order, and the cursor is between them.
  @Test func theOrderOfTheFixesDoesNotMatter() async throws {
    let text = "She go in. He go out. They goes on."
    let app = FakeDocument(text, cursor: 14)
    let edits = [edit("They goes", "They go", in: text), edit("She go", "She goes", in: text)]
    try await editor(app).apply(edits, to: text)
    #expect(app.marked == "She goes in. He |go out. They go on.")
  }

  /// Without its first word the second sentence is at its start, and there a native field shows nothing.
  @Test func changesTheFirstWordOfTheSecondSentence() async throws {
    let app = FakeDocument("Can you come? i will buy the food")
    app.showsSentence = true
    let editor = editor(GuessingDocument(app))
    try await editor.replace(editor.snapshot, with: "Can you come? We buy the food")
    #expect(app.marked == "Can you come? We buy the food|")
    try await editor.undo()
    #expect(app.marked == "Can you come? i will buy the food|")
  }

  @Test(arguments: [false, true]) func allFixesGoBackWhenOneIsTooLong(_ hidesInserts: Bool) async {
    let text = "We go up. You go in. They go out."
    let app = FakeDocument(text, cursor: 9)
    app.limit = text.count + 5
    let document = GuessingDocument(app)
    document.hidesInserts = hidesInserts
    let editor = editor(document)
    let edits = ["We go", "You go", "They go"].map { edit($0, $0 + "ing", in: text) }
    await #expect(throws: DocumentError.putBack) { try await editor.apply(edits, to: text) }
    await document.rest()
    #expect(app.marked == "We go up.| You go in. They go out.")
    #expect(editor.lostText == nil)
  }

  @Test func nothingIsLostWhenTheTextIsAnother() async throws {
    let app = FakeDocument("Something else is here")
    let editor = editor(GuessingDocument(app))
    await #expect(throws: DocumentError.changed) {
      try await editor.apply([edit("went", "go", in: "I went home today")], to: "I went home today")
    }
    #expect(editor.lostText == nil)
  }

  /// Safari does not tell that the person took "Select All". The mistake is right at the cursor, so without a step of
  /// the cursor the first delete takes all.
  @Test(arguments: [nil, 23] as [Int?]) func aSelectionThatTheAppHidesStays(_ cursor: Int?) async throws {
    let app = FakeDocument("Hi Ana. See you tomorow and bring food", cursor: cursor)
    let document = GuessingDocument(app)
    let editor = editor(document)
    let text = app.text
    let (old, new) = cursor == nil ? ("food", "the food") : ("tomorow", "tomorrow")
    app.selectAllInSecret()
    try await editor.apply([edit(old, new, in: text)], to: text)
    #expect(app.text == text.replacing(old, with: new))
    app.selectAllInSecret()
    try await editor.undo()
    #expect(app.text == text)
  }

  /// The end of the selection is far from what the keyboard sees.
  @Test func leavesATextAloneWhenItsCursorIsSomewhereElse() async throws {
    let app = FakeDocument("I has a question. " + long + ". " + long + ".", cursor: 17)
    app.window = 40
    let document = GuessingDocument(app)
    let (text, seen) = (app.text, (document.before ?? "") + (document.after ?? ""))
    app.selectAllInSecret()
    await #expect(throws: DocumentError.changed) {
      try await editor(document).apply([edit("question.", "question!", in: seen)], to: seen)
    }
    #expect(app.text == text)
  }

  /// Not "the field did not take all of it".
  @Test func saysThatAPageChangedItsText() async throws {
    let app = FakeDocument("Please bring some food with yuo")
    let document = GuessingDocument(app)
    let text = app.text
    app.writeInSecret("x")
    await #expect(throws: DocumentError.changed) {
      try await editor(document).apply([edit("yuo", "you", in: text)], to: text)
    }
    #expect(app.text == text + "x")
  }

  @Test func undoOfALongAnswerAlsoStaysOutOfAHiddenSelection() async throws {
    let app = FakeDocument("Hi Ana. i like bread")
    app.window = 40
    let editor = editor(GuessingDocument(app))
    try await editor.replace(editor.snapshot, with: "Hi Ana. " + long + " and " + long)
    app.selectAllInSecret()
    try await editor.undo()
    #expect(app.text == "Hi Ana. i like bread")
  }

  /// The many units of the emoji send the cursor out of the ten words that Safari shows.
  @Test(arguments: ["👨‍👩‍👧👨‍👩‍👧👨‍👩‍👧 see you all soon", "😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀 see you"])
  func comesBackFromOutsideTheVisibleText(_ tail: String) async throws {
    let start = "We had such a nice day at the lake and all were there. "
    let app = FakeDocument(start + "She go home " + tail)
    (app.counting, app.window) = (.characters, 40)
    let editor = editor(GuessingDocument(app))
    let text = editor.snapshot.text
    try await editor.apply([edit("She go", "She goes", in: text)], to: text)
    #expect(app.marked == start + "She goes home " + tail + "|")
    #expect(editor.counting == .characters)
  }
}

struct SnapshotTests {
  private func snapshot(_ before: String, _ selection: String = "", _ after: String = "") -> DocumentSnapshot {
    DocumentSnapshot(id: UUID(), before: before, selection: selection, after: after)
  }

  @Test func theTextIsTheSelectionOrAllOfIt() {
    #expect(snapshot("One ", "two", " three").text == "two")
    #expect(snapshot("One ", "", "three").text == "One three")
  }

  /// What iOS 27 gives for selections of 69 to 102 units, and selections that are whole.
  @Test(arguments: [
    ("Hi Ana.  See you.", true), ("Hi  Bye\n", true), ("你好  再见。", true), ("She came.  It was so late then", true),
    ("I went to the shop and it was closed the whole day.  Bye.", true),
    // The first or the last line is empty, or the last one begins with a tab or a wide space.
    ("Hi Ana.  \n", true), ("  See you.", true), ("Hi Ana.  \tTom", true), ("你好。  \u{3000}再见。", true),
    ("Hi Ana. See you.", false), ("Hi Ana.\n\nSee you.", false), (" indented", false), ("two\n  lines", false),
    ("the end  ", false), ("", false),
  ]) func knowsASelectionThatIsCut(_ selection: String, _ isCut: Bool) {
    #expect(snapshot("One ", selection, " two").isCut == isCut)
  }

  @Test(arguments: [
    ("I think he go", "I think he go", true), ("I think he go. Then", "I think he go", true),
    ("I think he going to win", "I think he go", false), ("he going, and he go", "he go", true),
    ("Home.Then we left", "Home.", true), ("I left", "he go", false),
  ]) func knowsThatThePersonWroteOnInAWord(_ text: String, _ part: String, _ has: Bool) {
    #expect(snapshot(text).has(part) == has)
  }

  @Test func editsMoveTheRangesAfterThem() {
    let edits = [
      DocumentEdit(range: 2..<4, original: "go", replacement: "goes"),
      DocumentEdit(range: 10..<10, original: "", replacement: ","),
    ]
    #expect(edits.moved(0..<2) == 0..<2)
    #expect(edits.moved(5..<8) == 7..<10)
    #expect(edits.moved(12..<14) == 15..<17)
    #expect(edits.moved(3..<8) == nil)
  }
}
