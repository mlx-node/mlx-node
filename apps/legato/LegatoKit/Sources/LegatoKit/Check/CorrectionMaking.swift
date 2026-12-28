import CryptoKit
import Foundation

extension Correction {
  /// The card of one sentence. The id has no place in it, so that a dismissed fix stays away when the text around the
  /// sentence changes.
  init(sentence: Sentence, corrected: String, kind: Kind, reason: String) {
    let diff = WordDiff(sentence.text, corrected, offset: sentence.range.location)
    self.init(
      id: Self.id(sentence.text, corrected), kind: kind, range: sentence.range, original: sentence.text,
      corrected: corrected, reason: reason, pieces: diff.pieces, edits: diff.edits)
  }

  private static func id(_ original: String, _ corrected: String) -> String {
    SHA256.hash(data: Data("\(original)\u{0}\(corrected)".utf8)).prefix(12).map { String($0, radix: 36) }
      .joined(separator: "-")
  }

  /// The id without the number that a second card for the same sentence has in one text.
  var baseId: String { id.split(separator: "#").first.map(String.init) ?? id }
}
