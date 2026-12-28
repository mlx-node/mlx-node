import Foundation
import LegatoKit

/// The old and the new words of a text beside each other, as the panel shows them.
struct ShownChanges {
  /// Without it the struck word and the new one after it read as one word.
  private static let gap = "\u{2009}"

  /// Nil for the change: a gap, which is in no text.
  let parts: [(text: String, change: Correction.Piece.Change?)]

  init(_ pieces: [Correction.Piece]) {
    var last = Correction.Piece.Change.same
    parts = pieces.reduce(into: []) { parts, piece in
      let isBeside = last == .removed && piece.change == .added && piece.text.first?.isWhitespace == false
      if isBeside { parts.append((Self.gap, nil)) }
      last = piece.change
      parts.append((piece.text, piece.change))
    }
  }

  /// The new text in `ranges` of what is shown, in UTF-16 places. Empty when only struck words are in them.
  func newText(in ranges: [NSRange]) -> String {
    let texts = ranges.map { range in
      var start = 0
      return parts.reduce(into: "") { text, part in
        let own = NSRange(location: start, length: part.text.utf16.count)
        start = NSMaxRange(own)
        guard part.change == .same || part.change == .added, let marked = own.intersection(range) else { return }
        let place = NSRange(location: marked.location - own.location, length: marked.length)
        text += (part.text as NSString).substring(with: place)
      }
    }
    return texts.filter { !$0.isEmpty }.joined(separator: "\n")
  }
}
