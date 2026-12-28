import Foundation

/// The parts of a sentence that no check changes.
enum Fixed {
  /// Links, addresses, names with `@`, tags with `#`, paths, and code between backticks, as they stand in the text.
  static func parts(_ text: String) -> [String] {
    var parts: [String] = []
    let pieces = text.split(separator: "`", omittingEmptySubsequences: false)
    for (index, piece) in pieces.enumerated() {
      if index % 2 == 1, index + 1 < pieces.count {
        parts.append("`\(piece)`")
        continue
      }
      for word in piece.split(whereSeparator: \.isWhitespace) {
        let bare = word.trimmingSuffix { ".,;:!?。，；：！？".contains($0) || Script.isClosing($0) }
          .drop { "([{<\"'“‘「（".contains($0) }
        if isLink(bare) { parts.append(String(bare)) }
      }
    }
    return parts
  }

  private static func isLink(_ word: Substring) -> Bool {
    if word.contains("://") || word.hasPrefix("www.") { return true }
    if word.hasPrefix("@") || word.hasPrefix("#") { return word.count > 1 }
    if word.contains("@") { return word.contains(".") }
    // `example.com/docs` and `src/main.ts`, and not `and/or`.
    guard word.contains("/"), !word.contains(where: Script.hasNoSpaces) else { return false }
    return word.contains(".") || word.hasPrefix("/") || word.hasPrefix("~")
  }

  /// The places of `words` in `text`, written exactly like that and as whole words. In UTF-16 units.
  static func places(of words: [String], in text: String) -> [NSRange] {
    var places: [NSRange] = []
    for word in words where !word.isEmpty {
      var rest = text.startIndex..<text.endIndex
      while let found = text.range(of: word, options: .literal, range: rest) {
        if isWhole(found, in: text) { places.append(NSRange(found, in: text)) }
        rest = found.upperBound..<text.endIndex
      }
    }
    return places
  }

  /// No letter goes on before or after `range`. In a script without spaces every place is a word.
  static func isWhole(_ range: Range<String.Index>, in text: String) -> Bool {
    func isOpen(_ inside: Character?, _ outside: Character?) -> Bool {
      guard let inside, let outside, inside.isLetter || inside.isNumber, outside.isLetter || outside.isNumber else {
        return true
      }
      return Script.hasNoSpaces(inside) || Script.hasNoSpaces(outside)
    }
    let before = range.lowerBound > text.startIndex ? text[text.index(before: range.lowerBound)] : nil
    let after = range.upperBound < text.endIndex ? text[range.upperBound] : nil
    return isOpen(text[range].first, before) && isOpen(text[range].last, after)
  }

  /// Not a part of `U.S.`, `R&D`, `u-turn` or `don't`. In `u've`, the `u` is a word.
  static func isAlone(_ range: Range<String.Index>, in text: String) -> Bool {
    func isLetter(_ character: Character?) -> Bool { character.map { $0.isLetter || $0.isNumber } ?? false }
    let before = text[..<range.lowerBound].suffix(2)
    let after = text[range.upperBound...].prefix(2)
    if before.count == 2, let sign = before.last, ".&-/@_'’".contains(sign), isLetter(before.first) { return false }
    if after.count == 2, let sign = after.first, ".&-/@_".contains(sign), isLetter(after.last) { return false }
    return true
  }

  static func digits(_ text: String) -> [Int] {
    text.compactMap { Script.isEastAsian($0) ? nil : $0.wholeNumberValue }
  }
}

extension Substring {
  func trimmingSuffix(while drops: (Character) -> Bool) -> Substring {
    var end = endIndex
    while end > startIndex, drops(self[index(before: end)]) { end = index(before: end) }
    return self[..<end]
  }
}
