import LegatoKeys
import LegatoKit

/// The words that this device knows, in the place of the lists of iOS.
struct DeviceSpelling: SpellingSource {
  private static let known: Set<String> = [
    "a", "all", "and", "cat", "good", "it", "make", "saw", "see", "shorter", "the", "tomorrow", "you",
  ]
  private static let guesses = ["mkae": "make", "shoretr": "shorter", "teh": "the", "yuo": "you"]
  private static let endings = ["tom": "tomorrow"]

  let language = "en_US"

  init(_ layout: LegatoKeys.Letters, english: EnglishVariant) {}

  func follow(_ text: String) {}
  func warmUp() {}
  func isKnown(_ word: String) -> Bool { Self.known.contains(word.lowercased()) }
  func guesses(for word: String) -> [String] { Self.guesses[word.lowercased()].map { [$0] } ?? [] }
  func completions(for part: String) -> [String] { Self.endings[part.lowercased()].map { [$0] } ?? [] }
}

/// The real one writes to the app group.
enum KeyboardNote {
  static func write() {}
}
