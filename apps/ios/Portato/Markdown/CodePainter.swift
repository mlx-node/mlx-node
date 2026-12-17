import PortatoKit
import SwiftUI

/// The colored text of one code block. While an answer grows, it colors only the new lines.
final class CodePainter {
  /// The desktop's limits. The rest stays plain.
  private static let maxLines = 2_000
  private static let maxLength = 200_000
  private static let maxLine = 2_000

  private var language: CodeLanguage?
  private var highlighter: CodeHighlighter?
  private var text = ""
  private var painted = AttributedString()
  /// The lines that are complete, and where the open one starts in UTF-8 bytes.
  private var done = AttributedString()
  private var lines = 0
  private var start = 0

  func paint(_ new: String, _ language: CodeLanguage?) -> AttributedString {
    if new == text, language == self.language { return painted }
    if language != self.language || !new.utf8.starts(with: text.utf8) {
      (done, lines, start) = (AttributedString(), 0, 0)
      highlighter = language.map { CodeHighlighter($0) }
    }
    self.language = language
    text = new
    guard highlighter != nil else {
      painted = AttributedString(new)
      return painted
    }
    var rest = Substring(new.utf8.dropFirst(start))
    while lines < Self.maxLines, start < Self.maxLength, let end = rest.utf8.firstIndex(of: 0x0A) {
      let next = rest.utf8.index(after: end)
      done += line(rest[..<end]) + AttributedString("\n")
      start += rest.utf8.distance(from: rest.startIndex, to: next)
      lines += 1
      rest = rest[next...]
    }
    let isOver = lines >= Self.maxLines || start >= Self.maxLength
    // The open line must not change what the next one starts with.
    let before = highlighter
    painted = done + (isOver ? AttributedString(String(rest)) : line(rest))
    highlighter = before
    return painted
  }

  private func line(_ text: Substring) -> AttributedString {
    guard text.utf8.count <= Self.maxLine, let spans = highlighter?.spans(text) else {
      return AttributedString(String(text))
    }
    return spans.reduce(into: AttributedString()) { line, span in
      var part = AttributedString(span.text)
      part.foregroundColor = Theme.code(span.role)
      line += part
    }
  }
}
