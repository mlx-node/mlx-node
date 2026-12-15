import Foundation
import SwiftUI

/// Bold, italic, code and links inside a block.
nonisolated enum MarkdownInline {
  private static let schemes: Set<String> = ["https", "http", "mailto"]

  static func parse(_ text: String) -> AttributedString {
    let options = AttributedString.MarkdownParsingOptions(
      allowsExtendedAttributes: false, interpretedSyntax: .inlineOnlyPreservingWhitespace,
      failurePolicy: .returnPartiallyParsedIfPossible)
    guard var out = try? AttributedString(markdown: text, options: options) else { return AttributedString(text) }
    for run in out.runs {
      if let link = run.link, !opens(link) { out[run.range].link = nil }
      if run.link.map(opens) == true { out[run.range].underlineStyle = .single }
      // A picture's address is never loaded. It is a link, or only its words.
      if let image = run.imageURL, opens(image) { out[run.range].link = image }
      if run.inlinePresentationIntent?.contains(.code) == true {
        out[run.range].swiftUI.backgroundColor = Theme.muted
        out[run.range].swiftUI.font = .code(.subheadline)
      }
    }
    return out
  }

  static func opens(_ url: URL) -> Bool { url.scheme.map { schemes.contains($0.lowercased()) } ?? false }

  /// A last line of marks only, such as `**` or `1.`: what it becomes is not known yet.
  static func isHalfMark(_ line: Substring) -> Bool {
    let text = line.trimmed
    guard !text.isEmpty else { return false }
    if text.allSatisfy({ "#-*_`~>+=".contains($0) }) { return text.count < 4 }
    let digits = text.prefix(while: \.isNumber)
    return !digits.isEmpty && digits.count < 4 && ["", ".", ")"].contains(text.dropFirst(digits.count))
  }

  /// Closes the marks that are still open at the end of a text that grows, so that they do not show for a moment.
  static func close(_ text: Substring) -> String {
    var text = Array(text.trimmed)
    var open: [(mark: Character, count: Int)] = []
    var bracket: Int?
    var index = 0
    while index < text.count {
      let character = text[index]
      switch character {
      case "\\": index += 2
      case "`":
        let count = run(text, index)
        guard let end = closing(text, index + count, count) else {
          if index + count == text.count {
            text.removeLast(count)
          } else {
            while text.last == "`" { text.removeLast() }
            text.append(contentsOf: String(repeating: "`", count: count))
          }
          return finish(text, open, bracket)
        }
        index = end
      case "*", "_", "~":
        let count = run(text, index)
        let before = index > 0 ? text[index - 1] : " "
        let after = index + count < text.count ? text[index + count] : " "
        if index + count == text.count, before.isWhitespace || index == 0 {
          text.removeLast(count)
          return finish(text, open, bracket)
        }
        let isWord = character == "_" && before.isLetter && after.isLetter
        if !isWord, !(character == "~" && count == 1) {
          if !before.isWhitespace, let last = open.last, last.mark == character, last.count <= count {
            open.removeLast()
          } else if !after.isWhitespace {
            open.append((character, min(count, 3)))
          }
        }
        index += count
      case "[":
        bracket = index
        index += 1
      case "]":
        if index + 1 == text.count {
          index += 1
        } else if text[index + 1] == "(" {
          guard let end = text[index...].firstIndex(of: ")") else {
            text.removeSubrange(index...)
            return finish(text, open, bracket)
          }
          bracket = nil
          index = end + 1
        } else {
          bracket = nil
          index += 1
        }
      default: index += 1
      }
    }
    return finish(text, open, bracket)
  }

  private static func finish(_ text: [Character], _ open: [(mark: Character, count: Int)], _ bracket: Int?) -> String {
    var text = text
    if let bracket, text.indices.contains(bracket) {
      if text.last == "]" { text.removeLast() }
      text.remove(at: bracket)
    }
    while let last = text.last, last.isWhitespace { text.removeLast() }
    for (mark, count) in open.reversed() {
      // Half of a closing mark came already.
      var written = 0
      while written < count, text.last == mark {
        text.removeLast()
        written += 1
      }
      text.append(contentsOf: String(repeating: mark, count: count))
    }
    return String(text)
  }

  private static func run(_ text: [Character], _ start: Int) -> Int {
    var end = start
    while end < text.count, text[end] == text[start] { end += 1 }
    return end - start
  }

  private static func closing(_ text: [Character], _ start: Int, _ count: Int) -> Int? {
    var index = start
    while index < text.count {
      guard text[index] == "`" else {
        index += 1
        continue
      }
      let found = run(text, index)
      if found == count { return index + found }
      index += found
    }
    return nil
  }
}
