/// What really goes into the text when a person types a sign.
public struct TypingRules: Sendable, Hashable {
  public struct Change: Sendable, Hashable {
    /// Characters to delete before the cursor first.
    public var delete: Int
    public var insert: String
    public init(delete: Int = 0, insert: String) {
      self.delete = delete
      self.insert = insert
    }
  }

  public var doubleSpaceIsPeriod: Bool
  /// The app asked for curly quotes.
  public var smartQuotes: Bool
  /// French puts a space before "!", "?", ":" and ";".
  public var keepsSpaceBeforeMarks: Bool

  public init(doubleSpaceIsPeriod: Bool = true, smartQuotes: Bool = false, keepsSpaceBeforeMarks: Bool = false) {
    self.doubleSpaceIsPeriod = doubleSpaceIsPeriod
    self.smartQuotes = smartQuotes
    self.keepsSpaceBeforeMarks = keepsSpaceBeforeMarks
  }

  /// `followsSpaceKey`: the last key was the space bar. `followsPickedWord`: the space before the cursor came with a
  /// word of the bar and not from the person.
  public func change(
    for text: String, after before: String, followsSpaceKey: Bool = false, followsPickedWord: Bool = false
  ) -> Change {
    let typed = Change(insert: text)
    if text == " " {
      if followsPickedWord, before.last == " " { return Change(insert: "") }
      guard doubleSpaceIsPeriod, followsSpaceKey, before.last == " " else { return typed }
      let rest = before.dropLast()
      guard let end = rest.last, end.isLetter || Self.closers.contains(end), !Self.isInLink(rest) else { return typed }
      return Change(delete: 1, insert: ". ")
    }
    if followsPickedWord, before.last == " ", marks.contains(text) { return Change(delete: 1, insert: text) }
    if smartQuotes, text == "'" || text == "\"" { return Change(insert: Self.curly(text, after: before)) }
    return typed
  }

  private var marks: Set<String> { keepsSpaceBeforeMarks ? [".", ","] : [".", ",", "!", "?", ":", ";"] }
  private static let closers: Set<Character> = [")", "]", "\"", "”", "'", "’", "»"]

  private static func curly(_ quote: String, after before: String) -> String {
    let isSingle = quote == "'"
    guard let last = before.last else { return isSingle ? "‘" : "“" }
    // 6'2" are feet and inches.
    if last.isNumber || isInLink(before[...]) { return quote }
    let opens = last.isWhitespace || "([{“‘„«—–-/".contains(last)
    return isSingle ? (opens ? "‘" : "’") : (opens ? "“" : "”")
  }

  /// The last word is a web address, a path or an email address.
  static func isInLink(_ before: Substring) -> Bool {
    let word = String(before.reversed().prefix { !$0.isWhitespace }.reversed()).lowercased()
    guard !word.isEmpty else { return false }
    if word.contains("://") || word.contains("@") || word.hasPrefix("www.") { return true }
    // "example.com", and not "end.": a sign follows the period.
    guard let dot = word.dropLast().lastIndex(of: "."), dot > word.startIndex else { return false }
    return word[word.index(after: dot)...].allSatisfy { $0.isLetter || $0.isNumber || $0 == "/" || $0 == "-" }
  }
}
