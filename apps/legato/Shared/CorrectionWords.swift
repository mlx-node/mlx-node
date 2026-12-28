import LegatoKit
import SwiftUI

nonisolated extension Correction.Kind {
  var tone: Tone {
    switch self {
    case .mistake, .spelling: .danger
    case .clarity: .info
    case .ownWord: .violet
    }
  }

  var name: String {
    switch self {
    case .mistake: "Mistake"
    case .spelling: "Spelling"
    case .clarity: "Clearer wording"
    case .ownWord: "Your own word"
    }
  }
}

nonisolated extension Correction {
  /// Two sentences with the same words have the same ``id``.
  var place: String { "\(id)@\(range.location)" }

  /// The changed words that can be names: each one can go to the words that nothing changes.
  var keptWords: [String] {
    guard kind != .ownWord else { return [] }
    var words: [String] = []
    for edit in edits {
      let word = edit.original.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
      let new = edit.replacement.split { $0.isWhitespace || $0.isPunctuation && $0 != "'" && $0 != "’" && $0 != "-" }
      guard (2...40).contains(word.count), !word.contains(where: \.isWhitespace), word.contains(where: \.isLetter),
        // The word itself stays when only another one comes in beside it.
        !words.contains(word), !new.contains(where: { $0 == word })
      else { continue }
      words.append(word)
    }
    return words
  }
}
