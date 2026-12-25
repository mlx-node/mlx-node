import Foundation
import LegatoKit

/// Puts corrections into a text, and shows a sentence before and after them.
nonisolated enum TextFixes {
  /// Nil when an edit does not find its old words where it expects them.
  static func apply(_ edits: [TextEdit], to text: String) -> String? {
    let result = NSMutableString(string: text)
    for edit in edits.sorted(by: { $0.range.location > $1.range.location }) {
      guard fits(edit, in: result) else { return nil }
      result.replaceCharacters(in: edit.range, with: edit.replacement)
    }
    return result as String
  }

  /// `answer` between the spaces and line breaks at the ends of `text`. An answer comes without them, and would run
  /// into the words around the text.
  static func edged(_ answer: String, like text: String) -> String {
    let start = text.prefix(while: \.isWhitespace)
    let end = text.reversed().prefix(while: \.isWhitespace).reversed()
    return String(start) + answer + String(end)
  }

  static func fits(_ edit: TextEdit, in text: NSString) -> Bool {
    edit.range.location >= 0 && NSMaxRange(edit.range) <= text.length
      && text.substring(with: edit.range) == edit.original
  }

  /// The words of `range`, with each edit as removed and added words.
  static func pieces(of text: String, in range: NSRange, edits: [TextEdit]) -> [Correction.Piece] {
    let source = text as NSString
    guard range.location >= 0, NSMaxRange(range) <= source.length else { return [] }
    var pieces: [Correction.Piece] = []
    var place = range.location
    func add(_ change: Correction.Piece.Change, _ words: String) {
      if !words.isEmpty { pieces.append(Correction.Piece(change, words)) }
    }
    for edit in edits.sorted(by: { $0.range.location < $1.range.location }) {
      guard edit.range.location >= place, NSMaxRange(edit.range) <= NSMaxRange(range) else { continue }
      add(.same, source.substring(with: NSRange(location: place, length: edit.range.location - place)))
      add(.removed, edit.original)
      add(.added, edit.replacement)
      place = NSMaxRange(edit.range)
    }
    add(.same, source.substring(with: NSRange(location: place, length: NSMaxRange(range) - place)))
    return pieces
  }
}
