import LegatoKeys
import LegatoKit
import NaturalLanguage
import UIKit

/// The spelling lists of iOS.
final class DeviceSpelling: SpellingSource {
  private let checker = UITextChecker()
  /// The language of the guesses first. A word that one of them knows is right.
  private var languages: [String]
  private let own: [String]

  init(_ layout: LegatoKeys.Letters, english: EnglishVariant) {
    let known = UITextChecker.availableLanguages
    let first =
      switch layout {
      case .qwerty: Self.english(english, known)
      case .qwertz: ["de_DE"]
      case .azerty: ["fr_FR"]
      case .spanish: ["es_ES"]
      }
    let others = Locale.preferredLanguages.compactMap { tag -> String? in
      let locale = Locale(identifier: tag)
      // The list for Chinese says that each Latin word is right.
      let full = Locale.Language(identifier: locale.language.maximalIdentifier)
      guard full.script == .latin, let code = full.languageCode?.identifier else { return nil }
      let name = "\(code)_\(locale.region?.identifier ?? "")"
      return known.contains(name) ? name : known.first { $0 == code || $0.hasPrefix(code + "_") }
    }
    // Who writes German on the English keys, and has German first in iOS, gets German guesses first.
    let isOther = layout == .qwerty && others.first?.hasPrefix("en") == false
    own = (isOther ? others + first : first + others).reduce(into: []) {
      if known.contains($1), !$0.contains($1) { $0.append($1) }
    }
    languages = own
  }

  private static func english(_ variant: EnglishVariant, _ known: [String]) -> [String] {
    switch variant {
    case .american: ["en_US"]
    case .british: ["en_GB"]
    case .canadian: ["en_CA"]
    case .australian: ["en_AU"]
    case .indian: ["en_IN"]
    // "color" and "colour" are both right.
    case .any: Locale.current.region?.identifier == "GB" ? ["en_GB", "en_US"] : ["en_US", "en_GB"]
    }
  }

  /// The language of the guesses, such as "en_US".
  var language: String { languages.first ?? "en_US" }

  /// A person who writes in two languages gets the guesses of the one that this text is in.
  func follow(_ text: String) {
    guard own.count > 1, text.count >= 24 else { return languages = own }
    let recognizer = NLLanguageRecognizer()
    recognizer.languageConstraints = own.map { NLLanguage(String($0.prefix(2))) }
    recognizer.processString(text)
    guard let code = recognizer.dominantLanguage?.rawValue, !language.hasPrefix(code),
      let first = own.first(where: { $0.hasPrefix(code) })
    else { return }
    languages = [first] + own.filter { $0 != first }
  }

  /// iOS reads its lists at the first question, and the first letter of a person would wait for that.
  func warmUp() {
    _ = isKnown("a")
    _ = completions(for: "a")
    _ = guesses(for: "teh")
  }

  func isKnown(_ word: String) -> Bool {
    let range = NSRange(location: 0, length: word.utf16.count)
    return languages.contains {
      checker.rangeOfMisspelledWord(in: word, range: range, startingAt: 0, wrap: false, language: $0).location
        == NSNotFound
    }
  }

  func guesses(for word: String) -> [String] {
    checker.guesses(
      forWordRange: NSRange(location: 0, length: word.utf16.count), in: word, language: language) ?? []
  }

  func completions(for part: String) -> [String] {
    checker.completions(
      forPartialWordRange: NSRange(location: 0, length: part.utf16.count), in: part, language: language) ?? []
  }
}
