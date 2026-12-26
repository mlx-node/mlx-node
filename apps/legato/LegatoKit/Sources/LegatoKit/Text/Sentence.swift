import Foundation
import NaturalLanguage

/// One sentence of a text.
struct Sentence: Sendable, Hashable {
  /// Without the space around it and without its list mark, in UTF-16 units of the text.
  var range: NSRange
  var text: String
  /// The mark before an item of a list, such as `- ` or `2. `.
  var mark = ""
  /// The first one after a line break.
  var startsLine = false
  /// Nothing but space comes after it.
  var isLast = false

  /// Ends without a period or another closing sign: the person can still be typing it, or it is an item of a list.
  var isOpen: Bool {
    guard let last = text.last(where: { !Script.isClosing($0) }) else { return true }
    return !Script.isEndOfSentence(last)
  }

  static func split(_ text: String) -> [Sentence] {
    var sentences: [Sentence] = []
    let tokenizer = NLTokenizer(unit: .sentence)
    for line in text.split(whereSeparator: \.isNewline) {
      let mark = listMark(line)
      let content = line[mark.endIndex...]
      guard content.contains(where: { !$0.isWhitespace }) else { continue }
      let string = String(content)
      tokenizer.string = string
      var pieces: [Range<String.Index>] = []
      tokenizer.enumerateTokens(in: string.startIndex..<string.endIndex) { range, _ in
        var range = range
        while let last = pieces.last, last.upperBound == range.lowerBound, let sign = string[last].last,
          opening.contains(sign)
        {
          range = string.index(before: last.upperBound)..<range.upperBound
          pieces.removeLast()
          if last.lowerBound < range.lowerBound { pieces.append(last.lowerBound..<range.lowerBound) }
        }
        if let last = pieces.last, isOne(string[last], string[range], in: string) {
          pieces[pieces.count - 1] = last.lowerBound..<range.upperBound
        } else {
          pieces.append(range)
        }
        return true
      }
      if pieces.isEmpty { pieces = [string.startIndex..<string.endIndex] }
      let base = text.utf16.distance(from: text.startIndex, to: content.startIndex)
      var isFirst = true
      for piece in pieces {
        guard let core = trimmed(string[piece]) else { continue }
        var range = NSRange(core.startIndex..<core.endIndex, in: string)
        range.location += base
        sentences.append(
          Sentence(range: range, text: String(core), mark: isFirst ? String(mark) : "", startsLine: isFirst))
        isFirst = false
      }
    }
    if !sentences.isEmpty { sentences[sentences.count - 1].isLast = true }
    return sentences
  }

  /// `- `, `* `, `• `, `[ ] `, `3. `, `b) `, and the space before it.
  static func listMark(_ line: Substring) -> Substring {
    let start = line.drop(while: \.isWhitespace)
    let words = start.prefix { !$0.isWhitespace }
    let rest = start[words.endIndex...]
    guard !words.isEmpty, rest.first?.isWhitespace == true else { return line[..<line.startIndex] }
    let isBullet = ["-", "*", "•", "–", "—", "+", "◦", "‣", "·", "☐", "☑"].contains(String(words))
    let isNumber =
      words.count <= 4 && (words.last == "." || words.last == ")")
      && (words.dropLast().allSatisfy(\.isWholeNumber)
        || (words.count == 2 && words.last == ")" && words.first?.isLetter == true))
      && words.count > 1
    guard isBullet || isNumber else { return line[..<line.startIndex] }
    return line[..<rest.drop(while: \.isWhitespace).startIndex]
  }

  /// `！「`: the tokenizer leaves the sign with the sentence before. Not `„` and `«`, and only without a space after
  /// it: in German, `“` closes a quote.
  private static let opening: Set<Character> = ["“", "‘", "「", "『", "（", "《", "【", "〈"]

  /// The tokenizer cut one sentence in two.
  private static func isOne(_ piece: Substring, _ next: Substring, in text: String) -> Bool {
    endsInNumber(piece) || endsInShortForm(piece, before: next) || isInsideWord(next.startIndex, text)
      || goesOn(piece, next)
  }

  private static let shortForms: Set<String> = [
    "st", "sen", "gov", "gen", "rep", "sr", "jr", "sra", "srta", "dra", "mme", "mlle", "hr", "fr", "ft", "inc", "ltd",
    "co", "corp", "hon", "ave", "blvd", "approx", "bzw",
  ]
  /// Short forms only before a number: "I said no."
  private static let numberForms: Set<String> = ["no", "fig", "vol", "art", "tel", "oct", "ca"]

  /// `St. Louis`, `J. Rowling`, `Fig. 2`.
  private static func endsInShortForm(_ piece: Substring, before next: Substring) -> Bool {
    guard let last = piece.split(whereSeparator: \.isWhitespace).last, last.last == "." else { return false }
    let word = last.dropLast().drop { !$0.isLetter && !$0.isNumber }.lowercased()
    if word.count == 1 { return !word.contains(where: Script.hasNoSpaces) }
    return shortForms.contains(word) || (numberForms.contains(word) && next.first?.isNumber == true)
  }

  /// `"Did you eat?" my brother asked.`
  private static func goesOn(_ piece: Substring, _ next: Substring) -> Bool {
    guard let last = piece.last(where: { !$0.isWhitespace }), Script.isClosing(last) || last == "“" else {
      return false
    }
    return next.first { !$0.isWhitespace }?.isLowercase == true
  }

  /// `am 3. ` and `1. `: the tokenizer ends a sentence after these.
  private static func endsInNumber(_ piece: Substring) -> Bool {
    let words = piece.split(whereSeparator: \.isWhitespace)
    guard let last = words.last, last.last == ".", (2...3).contains(last.count) else { return false }
    return last.dropLast().allSatisfy(\.isWholeNumber)
  }

  /// The `?` of a link ends no sentence.
  private static func isInsideWord(_ place: String.Index, _ text: String) -> Bool {
    guard place > text.startIndex, place < text.endIndex else { return false }
    let before = text[text.index(before: place)]
    return before.isASCII && !before.isWhitespace && text[place].isASCII && !text[place].isWhitespace
  }

  private static func trimmed(_ text: Substring) -> Substring? {
    guard let first = text.firstIndex(where: { !$0.isWhitespace }),
      let last = text.lastIndex(where: { !$0.isWhitespace })
    else { return nil }
    return text[first...last]
  }
}
