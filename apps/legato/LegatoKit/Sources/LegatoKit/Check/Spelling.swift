import Foundation

#if canImport(UIKit)
  import UIKit
#elseif os(macOS)
  import AppKit
#endif

struct WordFix: Sendable, Equatable {
  /// In UTF-16 units.
  var range: NSRange
  var replacement: String
}

/// The words of a sentence that the device does not know.
@MainActor
protocol SpellChecking: AnyObject {
  /// `language` is a BCP 47 tag.
  func fixes(_ text: String, language: String, english: EnglishVariant) -> [WordFix]
}

/// Finds nothing, for a test and for `legato-lab`.
@MainActor
final class NoSpelling: SpellChecking {
  func fixes(_ text: String, language: String, english: EnglishVariant) -> [WordFix] { [] }
}

enum Spelling {
  /// Two words that people write as one. The list of iOS offers "alto" for "alot".
  private static let twoWords = [
    "alot": "a lot", "aswell": "as well", "atleast": "at least", "infact": "in fact", "incase": "in case",
    "eachother": "each other", "noone": "no one", "everytime": "every time", "abit": "a bit", "alittle": "a little",
    "thankyou": "thank you",
  ]

  /// What the device finds in `text`: first the words above, then those that `list` does not know.
  @MainActor
  static func fixes(_ text: String, language: String, english: EnglishVariant, list: any SpellChecking) -> [WordFix] {
    var own: [WordFix] = []
    if Languages.isSame(language, "en") {
      var place = 0
      for token in WordDiff.tokens(text) {
        let range = NSRange(location: place, length: token.utf16.count)
        place = NSMaxRange(range)
        guard let words = twoWords[token.lowercased()] else { continue }
        let isCapital = token.first?.isUppercase == true
        let replacement = isCapital ? words.prefix(1).uppercased() + words.dropFirst() : words
        own.append(WordFix(range: range, replacement: replacement))
      }
    }
    return own
      + list.fixes(text, language: language, english: english).filter { fix in
        !own.contains { NSIntersectionRange($0.range, fix.range).length > 0 }
      }
  }

  /// `fixes` without the words that a list cannot judge: names, short forms, code, and the word that the person types.
  static func filtered(_ fixes: [WordFix], in sentence: Sentence, keep: [String]) -> [WordFix] {
    let text = sentence.text
    let kept = Fixed.places(of: keep + Fixed.parts(text), in: text)
    return fixes.filter { fix in
      guard let range = Range(fix.range, in: text), range.lowerBound < range.upperBound,
        fix.replacement != text[range]
      else { return false }
      let word = text[range]
      if word.count < 3 || word.contains(where: \.isNumber) || word.dropFirst().contains(where: \.isUppercase) {
        return false
      }
      // A capital letter inside a sentence is a name.
      if word.first?.isUppercase == true, range.lowerBound != text.startIndex { return false }
      if sentence.isLast, sentence.isOpen, range.upperBound == text.endIndex { return false }
      return !kept.contains { NSIntersectionRange($0, fix.range).length > 0 }
    }
  }

  static func applied(_ fixes: [WordFix], to text: String) -> String {
    var result = text
    for fix in fixes.sorted(by: { $0.range.location > $1.range.location }) {
      if let range = Range(fix.range, in: result) { result.replaceSubrange(range, with: fix.replacement) }
    }
    return result
  }
}

extension WordList {
  /// The places in `text` with something that the person always writes by mistake, and what stands there instead.
  func ownFixes(in text: String) -> [WordFix] {
    var fixes: [WordFix] = []
    let fixed = Fixed.places(of: Fixed.parts(text), in: text)
    for replacement in replacements {
      let from = replacement.from.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !from.isEmpty, from != replacement.to else { continue }
      // Where the new text stands already: "Kind regards" for "regards".
      let done = places(of: replacement.to.trimmingCharacters(in: .whitespacesAndNewlines), in: text)
        .map { NSRange($0, in: text) }
      for found in places(of: from, in: text) where Fixed.isWhole(found, in: text) && Fixed.isAlone(found, in: text) {
        let range = NSRange(found, in: text)
        func isTouched(_ other: NSRange) -> Bool { NSIntersectionRange(other, range).length > 0 }
        // Only a longer one: "@@" can stand for an address, and "GitHub" for "github".
        if fixes.contains(where: { isTouched($0.range) })
          || (fixed + done).contains(where: { $0.length > range.length && isTouched($0) })
        {
          continue
        }
        // "Omw" at the start of a sentence is "On my way".
        let isCapital = text[found].first?.isUppercase == true && from.first?.isLowercase == true
        let to = isCapital ? replacement.to.prefix(1).uppercased() + replacement.to.dropFirst() : replacement.to
        if text[found] != to { fixes.append(WordFix(range: range, replacement: to)) }
      }
    }
    return fixes
  }

  private func places(of words: String, in text: String) -> [Range<String.Index>] {
    var places: [Range<String.Index>] = []
    var rest = text.startIndex..<text.endIndex
    while !words.isEmpty, let found = text.range(of: words, options: .caseInsensitive, range: rest) {
      places.append(found)
      rest = found.upperBound..<text.endIndex
    }
    return places
  }
}

/// The spelling lists of the system.
@MainActor
final class SystemSpelling: SpellChecking {
  func fixes(_ text: String, language: String, english: EnglishVariant) -> [WordFix] {
    let lists = lists(language, english)
    guard let first = lists.first else { return [] }
    var fixes: [WordFix] = []
    let end = text.utf16.count
    var start = 0
    while start < end {
      let wrong = wrongWord(in: text, from: start, language: first)
      guard wrong.location != NSNotFound, wrong.length > 0, wrong.location >= start else { break }
      start = NSMaxRange(wrong)
      // With no variant picked, a word that is right in one of them is right.
      let isKnown = lists.dropFirst().contains { isRight(wrong, in: text, language: $0) }
      if !isKnown, let guess = guess(for: wrong, in: text, language: first) {
        fixes.append(WordFix(range: wrong, replacement: guess))
      }
    }
    return fixes
  }

  /// The lists for a language, the one for the guesses first.
  private func lists(_ language: String, _ english: EnglishVariant) -> [String] {
    let available = availableLists
    if Languages.isSame(language, "en") {
      let wanted =
        switch english {
        case .any: [Self.american, "en_GB"]
        case .american: [Self.american]
        case .british: ["en_GB"]
        case .canadian: ["en_CA"]
        case .australian: ["en_AU"]
        case .indian: ["en_IN"]
        }
      let found = wanted.filter(available.contains)
      return found.isEmpty ? available.filter { $0.hasPrefix("en") }.prefix(1).map { $0 } : found
    }
    let code = Languages.base(language)
    return available.filter { $0 == code || $0.hasPrefix(code + "_") }
  }

  #if canImport(UIKit)
    private static let american = "en_US"
    private let checker = UITextChecker()
    private var availableLists: [String] { UITextChecker.availableLanguages }

    private func wrongWord(in text: String, from start: Int, language: String) -> NSRange {
      checker.rangeOfMisspelledWord(
        in: text, range: NSRange(location: 0, length: text.utf16.count), startingAt: start, wrap: false,
        language: language)
    }

    private func isRight(_ word: NSRange, in text: String, language: String) -> Bool {
      checker.rangeOfMisspelledWord(
        in: text, range: word, startingAt: word.location, wrap: false, language: language
      ).location == NSNotFound
    }

    private func guess(for word: NSRange, in text: String, language: String) -> String? {
      checker.guesses(forWordRange: word, in: text, language: language)?.first
    }
  #elseif os(macOS)
    private static let american = "en"
    private var checker: NSSpellChecker { .shared }
    private var availableLists: [String] { checker.availableLanguages }

    private func wrongWord(in text: String, from start: Int, language: String) -> NSRange {
      checker.checkSpelling(
        of: text, startingAt: start, language: language, wrap: false, inSpellDocumentWithTag: 0, wordCount: nil)
    }

    /// The word alone: a check that starts at a word in the middle of a text skips that word.
    private func isRight(_ word: NSRange, in text: String, language: String) -> Bool {
      let alone = (text as NSString).substring(with: word)
      return wrongWord(in: alone, from: 0, language: language).location == NSNotFound
    }

    private func guess(for word: NSRange, in text: String, language: String) -> String? {
      checker.guesses(forWordRange: word, in: text, language: language, inSpellDocumentWithTag: 0)?.first
    }
  #endif
}
