import Foundation

/// What the pipeline must know about one character. Small tables, because the system tells no script of a character.
enum Script {
  /// Chinese characters and kana.
  static func isEastAsian(_ character: Character) -> Bool {
    guard let scalar = character.unicodeScalars.first else { return false }
    return switch scalar.value {
    case 0x2E80...0x2FDF, 0x3005...0x3007, 0x3040...0x30FF, 0x31F0...0x31FF, 0x3400...0x4DBF, 0x4E00...0x9FFF,
      0xF900...0xFAFF, 0xFF66...0xFF9F, 0x20000...0x3FFFF:
      true
    default: false
    }
  }

  static func isKana(_ character: Character) -> Bool {
    guard let value = character.unicodeScalars.first?.value else { return false }
    return (0x3040...0x30FF).contains(value) || (0xFF66...0xFF9F).contains(value)
  }

  /// Thai, Lao, Khmer, Burmese: words without spaces between them.
  private static func isUnspaced(_ value: UInt32) -> Bool {
    (0x0E00...0x0EFF).contains(value) || (0x1000...0x109F).contains(value) || (0x1780...0x17FF).contains(value)
  }

  /// A script that has no spaces between its words, so a change is best shown by character.
  static func hasNoSpaces(_ character: Character) -> Bool {
    if isEastAsian(character) { return true }
    return character.unicodeScalars.first.map { isUnspaced($0.value) } ?? false
  }

  /// A name for the script of a letter, or nil for a digit, a sign or a space.
  static func family(_ character: Character) -> String? {
    guard character.isLetter, let value = character.unicodeScalars.first?.value else { return nil }
    if isEastAsian(character) { return "han" }
    return switch value {
    case 0...0x024F, 0x1E00...0x1EFF: "latin"
    case 0x0370...0x03FF, 0x1F00...0x1FFF: "greek"
    case 0x0400...0x052F: "cyrillic"
    case 0x0590...0x05FF: "hebrew"
    case 0x0600...0x06FF, 0x0750...0x077F: "arabic"
    case 0x0900...0x0DFF: "indic"
    case 0x1100...0x11FF, 0x3130...0x318F, 0xAC00...0xD7AF: "hangul"
    default: isUnspaced(value) ? "southeast" : "other"
    }
  }

  static func families(_ text: some StringProtocol) -> Set<String> { Set(text.compactMap(family)) }

  static func isEndOfSentence(_ character: Character) -> Bool { ".!?。！？…؟।".contains(character) }
  static func isClosing(_ character: Character) -> Bool { "\"'”’»)]）」』】›".contains(character) }
}
