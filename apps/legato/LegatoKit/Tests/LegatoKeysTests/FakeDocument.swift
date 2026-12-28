import Foundation

@testable import LegatoKeys

/// A text field with the habits that real apps have.
@MainActor final class FakeDocument: TextDocument {
  enum Counting { case units, characters }

  private(set) var id = UUID()
  private(set) var text: String
  /// In UTF-16 units.
  private(set) var selection: Range<Int>
  var counting = Counting.units
  /// The most characters that it shows at each side.
  var window: Int?
  /// It shows the sentence of the cursor and the one before, and nothing before the cursor at the start of a sentence,
  /// as the fields of iOS do it.
  var showsSentence = false
  /// It shows only the paragraph of the cursor.
  var showsParagraph = false
  /// Reads that still get the old text after a change.
  var lag = 0
  /// The most characters that fit.
  var limit: Int?
  /// It says no to all of a text that is too long, as `shouldChangeCharactersIn` does it, and keeps the selection.
  /// Then UIKit takes the first step of the cursor to the end of the selection.
  var refusesLongTexts = false
  /// The other way: a step to the left goes from the start of the selection.
  var leavesAtTheStart = false
  private var hasRefused = false
  /// A delete takes one sign of a letter with signs, as iOS does it for Thai, Hindi and Arabic.
  var splitsLetters = false
  /// A field with one line.
  var hasOneLine = false
  /// A chat: a line break that comes alone is the Send key.
  var sendsOnReturn = false
  private(set) var sent: [String] = []
  private var written = ""
  /// Runs before the change with this number, to act behind the back of the keyboard.
  var interruption: (after: Int, act: (FakeDocument) -> Void)?
  private(set) var changes = 0
  /// It answers at once.
  var states: Int { changes }

  private var old: (text: String, selection: Range<Int>)?
  private var staleReads = 0

  /// `cursor`: a place in characters. Nil: the end.
  init(_ text: String, cursor: Int? = nil) {
    self.text = text
    let place = cursor.map { String(text.prefix($0)).utf16.count } ?? text.utf16.count
    selection = place..<place
  }

  /// `place`: 1 is the second time that it is in the text.
  func select(_ part: String, _ place: Int = 0) {
    let ranges = text.ranges(of: part)
    guard ranges.indices.contains(place) else { fatalError("\(part) is not in the text") }
    let start = text.utf16.distance(from: text.startIndex, to: ranges[place].lowerBound)
    selection = start..<start + part.utf16.count
  }

  /// Safari tells nothing of it until the next change.
  func selectAllInSecret() {
    (old, staleReads) = ((text, selection), .max)
    selection = 0..<text.utf16.count
  }

  /// As a web page does it.
  func writeInSecret(_ new: String) {
    (old, staleReads) = ((text, selection), .max)
    write(text + new)
  }

  /// The text with a mark at the cursor.
  var marked: String { slice(0..<selection.lowerBound) + "|" + slice(selection.lowerBound..<text.utf16.count) }

  func becomeAnother(_ text: String) {
    id = UUID()
    self.text = text
    selection = text.utf16.count..<text.utf16.count
    old = nil
  }

  func write(_ text: String) {
    self.text = text
    selection = text.utf16.count..<text.utf16.count
  }

  // MARK: What the keyboard sees

  var before: String? { read { text, selection in cut(slice(0..<selection.lowerBound, of: text), fromEnd: true) } }
  var selected: String? { read { text, selection in selection.isEmpty ? nil : slice(selection, of: text) } }
  var after: String? {
    read(last: true) { text, selection in
      cut(slice(selection.upperBound..<text.utf16.count, of: text), fromEnd: false)
    }
  }

  private func read(last: Bool = false, _ part: (String, Range<Int>) -> String?) -> String? {
    guard let old, staleReads > 0 else { return part(text, selection) }
    defer { if last, staleReads != .max { staleReads -= 1 } }
    return part(old.text, old.selection)
  }

  private func cut(_ side: String, fromEnd: Bool) -> String? {
    var side = side
    if showsSentence {
      var starts: [String.Index] = []
      var isAfterEnd = false
      for place in side.indices {
        let isSpace = side[place].isWhitespace
        if isAfterEnd, !isSpace { starts.append(place) }
        let isBreak = isSpace && place > side.startIndex && ".!?".contains(side[side.index(before: place)])
        let isWideEnd = "。！？".contains(side[place])
        isAfterEnd = side[place].isNewline || isBreak || isWideEnd || isAfterEnd && isSpace
      }
      if fromEnd {
        side = isAfterEnd ? "" : String(side[(starts.dropLast().last ?? side.startIndex)...])
      } else if let next = starts.first {
        side = String(side[..<next])
      }
    }
    if showsParagraph {
      side = fromEnd
        ? String(side.reversed().prefix { !$0.isNewline }.reversed()) : String(side.prefix { !$0.isNewline })
    }
    if let window { side = fromEnd ? String(side.suffix(window)) : String(side.prefix(window)) }
    return side.isEmpty ? nil : side
  }

  private func slice(_ range: Range<Int>, of text: String? = nil) -> String {
    String(decoding: Array((text ?? self.text).utf16)[range], as: UTF16.self)
  }

  // MARK: What the keyboard does

  private func change() {
    changes += 1
    if let interruption, changes == interruption.after {
      self.interruption = nil
      interruption.act(self)
    }
    if staleReads == 0 || staleReads == .max { old = (text, selection) }
    staleReads = lag
  }

  /// UIKit asks a field once for the deletes and the text after them. Then a no is for both.
  func doTogether(_ steps: [(FakeDocument) -> Void]) {
    let old = (text, selection)
    (hasRefused, written) = (false, "")
    for step in steps { step(self) }
    if hasRefused { (text, selection) = old }
    if sendsOnReturn, written == "\n" {
      sent.append(old.0)
      write("")
    }
  }

  func moveCursor(by offset: Int) {
    change()
    let isLeft = leavesAtTheStart && offset < 0
    let offset = refusesLongTexts && !isLeft && !selection.isEmpty ? offset - offset.signum() : offset
    let end = isLeft ? selection.lowerBound : selection.upperBound
    selection = end..<end
    let place = selection.lowerBound
    let goal: Int
    switch counting {
    case .units: goal = min(max(0, place + offset), text.utf16.count)
    case .characters:
      goal = offset > 0
        ? place + String(slice(place..<text.utf16.count).prefix(offset)).utf16.count
        : place - String(slice(0..<place).suffix(-offset)).utf16.count
    }
    selection = goal..<goal
  }

  func insert(_ typed: String) {
    change()
    written += typed
    let new = hasOneLine ? typed.replacing("\n", with: " ") : typed
    let free = limit.map { max(0, $0 - text.count) } ?? .max
    if refusesLongTexts, let limit, text.count - slice(selection).count + new.count > limit {
      hasRefused = true
      return
    }
    put(String(new.prefix(free)), in: selection)
  }

  func deleteBackward() {
    change()
    guard selection.isEmpty else { return put("", in: selection) }
    guard let last = slice(0..<selection.lowerBound).last else { return }
    let isEmoji = last.unicodeScalars.contains { $0.properties.isEmojiPresentation }
    let sign = splitsLetters && !isEmoji ? last.unicodeScalars.last.map { $0.utf16.count } : nil
    put("", in: selection.lowerBound - (sign ?? last.utf16.count)..<selection.lowerBound)
  }

  private func put(_ new: String, in range: Range<Int>) {
    var units = Array(text.utf16)
    units.replaceSubrange(range, with: new.utf16)
    text = String(decoding: units, as: UTF16.self)
    selection = range.lowerBound + new.utf16.count..<range.lowerBound + new.utf16.count
  }
}

/// The proxy of iOS: it shows its own guess at once, and later the text of the app takes its place.
@MainActor final class GuessingDocument: TextDocument {
  let app: FakeDocument
  private var guess: FakeDocument
  /// The changes between two steps of the cursor go to the app together.
  private var steps: [[(FakeDocument) -> Void]] = []
  /// Each change goes to the app alone.
  var areAlone = false
  private(set) var states = 0
  /// Pauses until the text of the app is there.
  var delay = 2
  /// Safari tells after an insert only what it expects. Its real text comes after the next step of the cursor.
  var hidesInserts = false
  /// A page tells the kind of its field first, and the text some moments later.
  var tellsTwice = false
  private var isTextLate = false
  private var isInsertLast = false
  private var pauses = 0

  init(_ app: FakeDocument) {
    self.app = app
    guess = Self.guess(app)
  }

  private static func guess(_ app: FakeDocument) -> FakeDocument {
    let (before, selected) = (app.before ?? "", app.selected ?? "")
    let guess = FakeDocument(before + selected + (app.after ?? ""), cursor: before.count)
    if !selected.isEmpty { guess.select(selected, before.ranges(of: selected).count) }
    // Its own steps are always characters.
    guess.counting = .characters
    guess.splitsLetters = app.splitsLetters
    return guess
  }

  var id: UUID { app.id }
  var before: String? { guess.before }
  var selected: String? { guess.selected }
  var after: String? { guess.after }

  private func send(isMove: Bool = false, _ step: @escaping (FakeDocument) -> Void) {
    step(guess)
    if steps.isEmpty { pauses = 0 }
    if isMove || steps.isEmpty || areAlone { steps.append([]) }
    steps[steps.count - 1].append(step)
    if isMove { steps.append([]) }
    isInsertLast = false
  }
  func moveCursor(by offset: Int) { send(isMove: true) { $0.moveCursor(by: offset) } }
  func insert(_ text: String) {
    send { $0.insert(text) }
    isInsertLast = true
  }
  func deleteBackward() { send { $0.deleteBackward() } }

  /// Until the app did all steps.
  func rest() async { while !steps.isEmpty { await pause() } }

  func pause() async {
    await Task.yield()
    pauses += 1
    if isTextLate {
      (isTextLate, guess) = (false, Self.guess(app))
      states += 1
    }
    guard pauses >= delay, !steps.isEmpty else { return }
    for part in steps { app.doTogether(part) }
    steps = []
    isTextLate = tellsTwice
    if !tellsTwice, !isInsertLast || !hidesInserts { guess = Self.guess(app) }
    states += 1
  }
}

/// The edit that turns the only `original` of a text into `replacement`.
func edit(_ original: String, _ replacement: String, in text: String) -> DocumentEdit {
  guard let range = text.range(of: original) else { fatalError("\(original) is not in the text") }
  let start = text.utf16.distance(from: text.startIndex, to: range.lowerBound)
  return DocumentEdit(range: start..<start + original.utf16.count, original: original, replacement: replacement)
}

/// A spelling with a small list.
struct ListSpelling: SpellingSource {
  var known: Set<String> = []
  var guesses: [String: [String]] = [:]
  var completions: [String: [String]] = [:]
  func isKnown(_ word: String) -> Bool { known.contains(word.lowercased()) }
  func guesses(for word: String) -> [String] { guesses[word] ?? guesses[word.lowercased()] ?? [] }
  func completions(for part: String) -> [String] { completions[part.lowercased()] ?? [] }
}
