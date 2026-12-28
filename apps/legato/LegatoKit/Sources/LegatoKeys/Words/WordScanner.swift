/// Finds words in the text around the cursor.
public enum WordScanner {
  /// The word that the cursor stands after, without the quote or bracket before it. Signs such as "@", "/" and "." stay
  /// in it, because they say that it is no word of a sentence.
  public static func current(in before: String) -> String {
    String(before.reversed().prefix { !separates($0) }.reversed().drop { "'’‘".contains($0) })
  }

  /// The text up to the word of ``current(in:)``.
  public static func text(before word: String, in before: String) -> String { String(before.dropLast(word.count)) }

  static func separates(_ sign: Character) -> Bool {
    sign.isWhitespace || "—–-…()[]{}\"“”„«»‹›,;:!?¿¡".contains(sign) || isIdeograph(sign)
  }

  /// A sign that ends a word, so a correction can happen.
  public static func endsWord(_ text: String) -> Bool {
    guard text.count == 1, let sign = text.first else { return false }
    return sign.isWhitespace || ".,!?;:)".contains(sign)
  }

  /// How many characters a delete by word removes: the space at the end and the word before it.
  public static func lengthOfLastWord(in before: String) -> Int {
    let signs = Array(before.reversed())
    guard let first = signs.first else { return 0 }
    if first.isNewline { return 1 }
    let space = signs.prefix { $0.isWhitespace && !$0.isNewline }.count
    let rest = signs.dropFirst(space)
    guard let last = rest.first, !last.isNewline else { return space }
    if isIdeograph(last) { return space + 1 }
    let isWord = last.isLetter || last.isNumber
    let word = rest.prefix { sign in
      !sign.isWhitespace && !isIdeograph(sign) && (sign.isLetter || sign.isNumber || "'’".contains(sign)) == isWord
    }
    return space + max(1, word.count)
  }

  /// The words of a text, for a line such as "34 words". Chinese and Japanese have no space, so each sign counts.
  public static func count(_ text: String) -> (words: Int, ideographs: Int) {
    var words = 0
    var ideographs = 0
    var isInWord = false
    for sign in text {
      if isIdeograph(sign) {
        ideographs += 1
        isInWord = false
      } else if sign.isLetter || sign.isNumber {
        if !isInWord { words += 1 }
        isInWord = true
      } else if sign.isWhitespace || "—–/".contains(sign) {
        isInWord = false
      }
    }
    return (words, ideographs)
  }

  /// Chinese signs and kana. Korean has spaces between its words.
  static func isIdeograph(_ sign: Character) -> Bool {
    guard let scalar = sign.unicodeScalars.first?.value else { return false }
    return switch scalar {
    case 0x3040...0x30FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0x20000...0x323AF: true
    default: false
    }
  }
}
