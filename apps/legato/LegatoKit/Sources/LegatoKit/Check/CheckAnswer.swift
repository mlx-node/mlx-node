import Foundation
import PortatoKit

/// One line of an answer.
struct CheckEntry: Sendable, Equatable {
  var number: Int
  var kind: Correction.Kind
  var corrected: String
  var reason: String
}

/// Reads the corrections out of an answer while it comes.
struct CheckAnswerReader: Sendable {
  private let format: AnswerFormat
  /// The sentences by their number. A sentence can have a `|` of its own.
  private let sentences: [String]
  private var lines = LineAnswer()
  private var objects = ObjectAnswer()

  init(_ format: AnswerFormat, sentences: [String]) {
    self.format = format
    self.sentences = sentences
  }

  mutating func add(_ text: String) -> [CheckEntry] {
    switch format {
    case .lines: lines.add(text).compactMap { read(line: $0) }
    case .schema: objects.add(text).compactMap(Self.read(object:))
    }
  }

  /// The model stopped without a word. A right text has an "OK", or an empty list.
  var isEmpty: Bool { format == .lines && lines.isEmpty }

  /// The rest of the answer. Throws when it was no answer to the question.
  mutating func end() throws(WritingProblem) -> [CheckEntry] {
    switch format {
    case .lines:
      let entries = lines.end().compactMap { read(line: $0) }
      guard lines.isAnswer else { throw .badAnswer }
      return entries
    case .schema:
      guard objects.isWhole else { throw .badAnswer }
      return []
    }
  }

  private mutating func read(line: String) -> CheckEntry? {
    guard let bar = line.firstIndex(of: "|"),
      let number = Int(line[..<bar].filter { !$0.isWhitespace && !"[]*#.-".contains($0) }), number >= 1,
      number <= sentences.count
    else {
      lines.sawOther(line)
      return nil
    }
    lines.sawEntry()
    var fields = line[line.index(after: bar)...].split(separator: "|", omittingEmptySubsequences: false)
      .map(String.init)
    let old = sentences[number - 1].split(separator: "|", omittingEmptySubsequences: false).map(String.init)
    var kind = Correction.Kind.mistake
    // A sentence such as "Mistake | cost" begins with a kind of its own.
    if fields.count > 1, old.count == 1 || Self.kind(old[0]) == nil, let named = Self.kind(fields[0]) {
      kind = named
      fields.removeFirst()
    }
    // With another number of bars than the sentence and one more, nobody can tell the end of the sentence from the
    // reason, and "Fix" would write the reason into the text. One field alone is a sentence without a reason.
    guard old.count == 1 || fields.count == old.count + 1 || fields.count == 1 else { return nil }
    let own = min(old.count, fields.count)
    return CheckEntry(
      number: number, kind: kind, corrected: Self.trim(fields[..<own].joined(separator: "|")),
      reason: Self.trim(fields[own...].joined(separator: "|")))
  }

  private static func read(object: JSON) -> CheckEntry? {
    guard let number = object.at.int, let corrected = object.corrected.string else { return nil }
    return CheckEntry(
      number: number, kind: object.kind.string.flatMap(kind) ?? .mistake, corrected: trim(corrected),
      reason: trim(object.reason.string ?? ""))
  }

  private static func kind(_ text: String) -> Correction.Kind? {
    switch trim(text).lowercased() {
    case "mistake": .mistake
    case "clarity": .clarity
    default: nil
    }
  }

  private static func trim(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
}

private struct LineAnswer: Sendable {
  private var rest = ""
  private var hasEntry = false
  private var hasOK = false
  private var hasOther = false
  private(set) var isEmpty = true
  /// Corrections, or an "OK" alone, and not other words or nothing.
  var isAnswer: Bool { hasEntry || hasOK && !hasOther }

  mutating func add(_ text: String) -> [String] {
    if Self.hasWords(text) { isEmpty = false }
    rest += text
    var lines: [String] = []
    while let end = rest.firstIndex(where: \.isNewline) {
      lines.append(String(rest[..<end]))
      rest = String(rest[rest.index(after: end)...])
    }
    return lines.filter(Self.hasWords)
  }

  mutating func end() -> [String] {
    defer { rest = "" }
    return [rest].filter(Self.hasWords)
  }

  mutating func sawEntry() { hasEntry = true }
  mutating func sawOther(_ line: String) {
    let word = line.filter(\.isLetter).uppercased()
    if word == "OK" { hasOK = true } else if !word.isEmpty { hasOther = true }
  }

  private static func hasWords(_ line: String) -> Bool { line.contains { !$0.isWhitespace && $0 != "`" } }
}

/// The objects of the one list in a JSON answer, each as soon as it is whole.
private struct ObjectAnswer: Sendable {
  private var bytes: [UInt8] = []
  private var place = 0
  private var depth = 0
  private var isInString = false
  private var isEscaped = false
  private var start = 0
  /// The answer was one whole object.
  private(set) var isWhole = false

  mutating func add(_ text: String) -> [JSON] {
    bytes += Array(text.utf8)
    var found: [JSON] = []
    while place < bytes.count {
      let byte = bytes[place]
      if isEscaped {
        isEscaped = false
      } else if isInString {
        if byte == UInt8(ascii: "\\") { isEscaped = true }
        if byte == UInt8(ascii: "\"") { isInString = false }
      } else {
        switch byte {
        case UInt8(ascii: "\""): isInString = true
        case UInt8(ascii: "{"), UInt8(ascii: "["):
          if depth == 2 { start = place }
          depth += 1
        case UInt8(ascii: "}"), UInt8(ascii: "]"):
          depth -= 1
          if depth == 2, let object = try? JSON(data: Data(bytes[start...place])) { found.append(object) }
          if depth == 0 { isWhole = true }
        default: break
        }
      }
      place += 1
    }
    return found
  }
}
