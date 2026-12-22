import Foundation

/// Sentences that are made from words of the person or of the agent. The rules are those of the desktop app, so that
/// both say the same.
public enum PersonalPhrases {
  /// Words that have a capital letter only at the start of a sentence. Any other keeps its own: it can be a name.
  private static let starts = Set(
    """
    a all an another any anyone anything articles at each every everything files he it its more my new news no nothing \
    one only our people posts price prices she some someone something that the there these they this those tickets we \
    you your
    """.split(separator: " ").map(String.init))
  private static let joins: Set<String> = ["when", "whenever", "if", "until"]
  private static let soon = "as soon as "

  /// A condition as a line: "Only if it rains." reads "When it rains". `whenText` in
  /// `packages/dashboard/ui/src/components/arc-x/agent-routines/routine-words.ts`.
  public static func when(_ condition: String) -> String {
    var text = withoutJoin(condition.trimmingCharacters(in: .whitespacesAndNewlines))
    if text.hasSuffix("."), !text.hasSuffix("..") { text.removeLast() }
    let isSmall = starts.contains(firstWord(text))
    return "When \(isSmall ? text.prefix(1).lowercased() : String(text.prefix(1)))\(text.dropFirst())"
  }

  /// In small letters, up to a space or an apostrophe: "It's sold out" begins with "it".
  private static func firstWord(_ text: String) -> String {
    text.prefix { !" '’".contains($0) }.lowercased()
  }

  private static func withoutJoin(_ text: String) -> String {
    if text.lowercased().hasPrefix(soon) {
      return text.dropFirst(soon.count).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    let word = firstWord(text)
    let rest = text.dropFirst(word.count).trimmingCharacters(in: .whitespacesAndNewlines)
    if rest.isEmpty { return text }
    if joins.contains(word) { return rest }
    return word == "only" && joins.contains(firstWord(rest)) ? withoutJoin(rest) : text
  }

  /// One plain line of a Markdown text. `withoutMarkdown` in `packages/dashboard/src/personal/output.ts`.
  public static func plain(_ text: String) -> String {
    let lines = text.split(whereSeparator: \.isNewline).compactMap { line -> String? in
      let words = line.replacing(#/^\s*(?:\#{1,6}\s+|>\s?|[-*+]\s+)/#, with: "")
        .trimmingCharacters(in: .whitespaces)
      let isMark = words.hasPrefix("```") || words.count > 2 && words.allSatisfy { "-*_| :".contains($0) }
      return words.isEmpty || isMark ? nil : words
    }
    let line = lines.joined(separator: " ").replacing(#/\*\*|__|~~|`/#, with: "")
    return withoutSingleMarks(Array(line)).trimmingCharacters(in: .whitespaces)
  }

  /// `*so*` and `_so_` lose their marks. `2*3` and `snake_case` have none.
  private static func withoutSingleMarks(_ text: [Character]) -> String {
    func isWord(_ character: Character) -> Bool { character.isLetter || character.isNumber }
    return String(
      text.indices.filter { index in
        guard text[index] == "*" || text[index] == "_" else { return true }
        let before = index > 0 ? text[index - 1] : nil, after = index + 1 < text.count ? text[index + 1] : nil
        let opens = !(before.map(isWord) ?? false) && after.map { !$0.isWhitespace } ?? false
        let closes = !(after.map(isWord) ?? false) && before.map { !$0.isWhitespace } ?? false
        return !opens && !closes
      }.map { text[$0] })
  }

  /// The title and the times of a job that changed at once, from the second line of the result:
  /// `"New papers", weekdays at 09:30, next Monday 2026-12-28 09:30.` The call has only what the agent changed.
  static func changed(_ output: String) -> String? {
    let lines = output.split(separator: "\n", omittingEmptySubsequences: false)
    guard lines.count > 1 else { return nil }
    let line = lines[1].trimmingCharacters(in: .whitespacesAndNewlines)
    guard line.hasPrefix("\""), let end = line.range(of: "\", ", options: .backwards), end.lowerBound > line.startIndex
    else { return nil }
    let title = line[line.index(after: line.startIndex)..<end.lowerBound]
    var when = line[end.upperBound...]
    if let next = when.range(of: ", next ", options: .backwards) {
      when = when[..<next.lowerBound]
    } else if when.hasSuffix(".") {
      when.removeLast()
    }
    return title.isEmpty || when.isEmpty ? nil : "\(title) · \(when.prefix(1).uppercased())\(when.dropFirst())"
  }
}

/// Where the result of a job ends up.
public enum JobPlace: Sendable {
  case message, brief, log
  /// It is for the brief, and the brief is off: a message without a notification.
  case silent
}

extension JobInput {
  /// A task and a reminder always tell, whatever they were given.
  public func place(isBriefOff: Bool) -> JobPlace {
    if kind == .task || kind == .reminder { return .message }
    return switch delivery {
    case .message: .message
    case .brief: isBriefOff ? .silent : .brief
    case .log: .log
    }
  }
}
