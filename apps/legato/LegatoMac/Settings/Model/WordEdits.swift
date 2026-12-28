import Foundation
import LegatoKit

extension WordList {
  /// The words of `text`, one on each line, that `known` does not have.
  static func new(in text: String, known: [String]) -> [String] {
    var known = Set(known)
    return text.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
      .filter { !$0.isEmpty && $0.count <= 60 && known.insert($0).inserted }
  }

  /// Nil when one of the two is empty or both are the same. A word has one way to be written, so a new one takes the
  /// place of the old one.
  static func adding(_ from: String, _ to: String, to rows: [Replacement]) -> [Replacement]? {
    let (from, to) = (
      from.trimmingCharacters(in: .whitespacesAndNewlines), to.trimmingCharacters(in: .whitespacesAndNewlines)
    )
    guard !from.isEmpty, !to.isEmpty, from != to else { return nil }
    return [Replacement(from: from, to: to)] + rows.filter { $0.from.lowercased() != from.lowercased() }
  }
}
