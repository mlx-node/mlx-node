import Foundation

/// A change in the few words that fit in the bar: the old words and the new ones.
public struct EditSummary: Sendable, Hashable {
  public var old: String
  public var new: String
  public init(old: String, new: String) {
    self.old = old
    self.new = new
  }

  /// `edit` in `text`. A change of a sign alone gets the word before it, because "→ ," says nothing.
  public static func of(_ edit: DocumentEdit, in text: String) -> EditSummary {
    let summary = EditSummary(old: trimmed(edit.original), new: trimmed(edit.replacement))
    guard !hasWord(edit.original) || !hasWord(edit.replacement) else { return summary }
    let units = Array(text.utf16)
    guard edit.range.upperBound <= units.count else { return summary }
    let before = String(decoding: units[..<edit.range.lowerBound], as: UTF16.self)
    let after = String(decoding: units[edit.range.upperBound...], as: UTF16.self)
    // A new sign in front of a word belongs to that word, and any other one to the word before it.
    let isBeforeWord = after.first.map { $0.isLetter || $0.isNumber } ?? false
    let start = String(before.reversed().prefix { !$0.isWhitespace }.reversed())
    let head = start.isEmpty && !isBeforeWord ? lastWord(before) : start
    let tail = isBeforeWord || head.isEmpty ? String(after.prefix { $0.isLetter || $0.isNumber || $0 == "'" }) : ""
    return EditSummary(old: trimmed(head + edit.original + tail), new: trimmed(head + edit.replacement + tail))
  }

  private static func hasWord(_ text: String) -> Bool { text.contains { $0.isLetter || $0.isNumber } }

  private static func trimmed(_ text: String) -> String {
    text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
  }

  private static func lastWord(_ text: String) -> String {
    let rest = text.reversed().drop(while: \.isWhitespace)
    let space = String(text.reversed().prefix(while: \.isWhitespace).reversed())
    return String(rest.prefix { !$0.isWhitespace }.reversed()) + space
  }
}
