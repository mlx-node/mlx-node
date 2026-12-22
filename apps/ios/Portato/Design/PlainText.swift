import Foundation
import PortatoKit

/// Text of the agent, made safe to show.
nonisolated enum PlainText {
  /// Every character that can hide or reorder what is shown becomes its code (`\u{202E}`); tab and new line stay.
  /// The same rule as `visibleText` in `packages/dashboard/ui/src/lib/work-tools.ts`.
  static func visible(_ text: String) -> String {
    guard text.unicodeScalars.contains(where: isHidden) else { return text }
    var out = ""
    for scalar in text.unicodeScalars {
      if isHidden(scalar) {
        let code = String(scalar.value, radix: 16, uppercase: true)
        out += "\\u{" + String(repeating: "0", count: max(0, 4 - code.count)) + code + "}"
      } else {
        out.unicodeScalars.append(scalar)
      }
    }
    return out
  }

  /// Words of the person and of Personal: sentences, not a command or an address. Emoji and special spaces stay. What
  /// the computer takes out of such text (`cleanText` in `packages/dashboard/src/chat/web/normalize.ts`) goes here too,
  /// for example the marks that turn the direction around. Anything else that nobody can see is a code.
  static func words(_ text: String) -> String {
    guard text.unicodeScalars.contains(where: isHidden) else { return text }
    var out = "", isFlag = false
    for scalar in text.unicodeScalars {
      switch scalar.value {
      case 0..<0x09, 0x0B..<0x20, 0x7F..<0xA0, 0x061C, 0x200B, 0x200E, 0x200F, 0x202A...0x202E, 0x2066...0x2069, 0xFEFF:
        continue
      case 0xA0, 0xAD, 0x2000...0x200A, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFE0E, 0xFE0F:
        out.unicodeScalars.append(scalar)
      // The flags of England, Scotland and Wales are a black flag and letters of this kind.
      case 0xE0020...0xE007F where isFlag: out.unicodeScalars.append(scalar)
      default:
        out += visible(String(scalar))
        isFlag = scalar.value == 0x1F3F4
      }
    }
    return out
  }

  /// ``words(_:)`` as one line.
  static func wordsLine(_ text: String) -> String {
    words(text.split(whereSeparator: \.isWhitespace).joined(separator: " "))
  }

  /// One line, for a title or a label.
  static func oneLine(_ text: String) -> String {
    visible(text.split(whereSeparator: \.isWhitespace).joined(separator: " "))
  }

  /// One line for the title of a view. Its signs look as in the view, so the mark that makes an emoji stays.
  static func viewTitle(_ text: String) -> String {
    let line = text.split(whereSeparator: \.isWhitespace).joined(separator: " "), emoji: Unicode.Scalar = "\u{FE0F}"
    let parts = line.unicodeScalars.split(separator: emoji, omittingEmptySubsequences: false)
    return UiSigns.text(parts.map { visible(String($0)) }.joined(separator: String(emoji)))
  }

  static func firstLine(_ text: String) -> String {
    oneLine(String(text.prefix { !$0.isNewline }))
  }

  /// A short path that stays on one line: a line can otherwise break after a slash.
  static func unbroken(_ path: String) -> String { path.replacing("/", with: "/\u{2060}") }

  static func cutMiddle(_ text: String, to limit: Int) -> String {
    guard text.count > limit, limit > 8 else { return text }
    let tail = limit / 3
    return text.prefix(limit - tail - 1) + "…" + text.suffix(tail)
  }

  /// `path` inside `folder`, or as it is.
  static func relative(_ path: String, to folder: String?) -> String {
    guard var root = folder, !root.isEmpty, path.hasPrefix("/") else { return path }
    while root.count > 1, root.hasSuffix("/") { root.removeLast() }
    if path == root { return "." }
    return path.hasPrefix(root + "/") ? String(path.dropFirst(root.count + 1)) : path
  }

  static func lastPart(_ path: String) -> String {
    path.split(separator: "/").last.map(String.init) ?? path
  }

  private static func isHidden(_ scalar: Unicode.Scalar) -> Bool {
    switch scalar.value {
    case 0x09, 0x0A: false
    case 0..<0x20, 0x7F...0xA0, 0x00AD, 0x034F, 0x061C, 0x115F, 0x1160, 0x3164, 0xFFA0, 0x2800, 0x180B...0x180F,
      0x2000...0x200F, 0x2028...0x202F, 0x205F...0x206F, 0x3000, 0xFEFF, 0xFE00...0xFE0F, 0xFFF9...0xFFFB,
      0xE0000...0xE007F, 0xE0100...0xE01EF:
      true
    default: false
    }
  }
}
