import Foundation

/// Takes away what a model puts around its answer: blank lines, tags such as `<text>`, a code fence, quotes. It works
/// on the answer so far and shows nothing that can still turn out to be such a mark. Other tags are the answer to an
/// action such as "Make it HTML".
struct AnswerCleaner {
  private static let fence = "```"
  private static let longestTag = 24
  /// Models make up names of their own, such as `<new_text>`, from these words.
  private static let wrappers: Set<String> = [
    "answer", "output", "reply", "response", "result", "rewrite", "rewritten", "text", "translation",
  ]
  private static let quotes: [Character: Character] = [
    "\"": "\"", "“": "”", "„": "“", "«": "»", "「": "」", "『": "』",
  ]

  private let source: String
  private let hasFence: Bool
  private let keepsQuotes: Bool

  /// `keepsQuotes`: the person can have asked for them.
  init(source: String, keepsQuotes: Bool = false) {
    self.keepsQuotes = keepsQuotes
    self.source = source.trimmingCharacters(in: .whitespacesAndNewlines)
    hasFence = self.source.hasPrefix(Self.fence)
  }

  /// `raw` is the whole answer so far.
  func clean(_ raw: String, isOver: Bool) -> String {
    var text = Substring(raw).drop(while: \.isWhitespace)
    var closing: [String] = []
    switch tag(at: text) {
    case .none: closing.append("</\(PromptText.tag)>")
    case .half: if !isOver { return "" }
    case .whole(let name):
      text = text.dropFirst(name.count + 2).drop(while: \.isWhitespace)
      closing.append("</\(name)>")
    }
    if !hasFence {
      if !isOver, Self.fence.hasPrefix(text) { return "" }
      if text.hasPrefix(Self.fence), Self.isOneBlock(text) {
        // The rest of the first line is the name of a language.
        guard let end = text.firstIndex(where: \.isNewline) else { return isOver ? String(text.dropFirst(3)) : "" }
        text = text[end...].drop(while: \.isWhitespace)
        closing.append(Self.fence)
      }
    }
    for mark in closing where !source.contains(mark) || mark == Self.fence { text = without(mark, at: text, isOver) }
    // A text that had quotes can come back with those of another language.
    let hasQuotes = source.first.map { Self.quotes[$0] != nil } ?? false
    if !hasQuotes, !keepsQuotes, let first = text.first, let last = Self.quotes[first] {
      text = unquoted(text, last, isOver)
    }
    return String(text.trimmingSuffix(while: \.isWhitespace))
  }

  /// Nothing comes after the block of code that `text` begins with. A fence with a language opens another one in it.
  private static func isOneBlock(_ text: Substring) -> Bool {
    let lines = text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline)
    var open = 0
    for (index, line) in lines.enumerated() where isFence(line) {
      let hasLanguage = line.contains { $0 != "`" && !$0.isWhitespace }
      open += index == 0 || hasLanguage ? 1 : -1
      if open == 0 { return lines[(index + 1)...].allSatisfy { $0.allSatisfy(\.isWhitespace) } }
    }
    return true
  }

  /// Markdown allows up to three spaces before it.
  private static func isFence(_ line: Substring) -> Bool {
    let bare = line.drop { $0 == " " }
    return bare.hasPrefix(fence) && line.count - bare.count < 4
  }

  private enum Tag { case none, half, whole(String) }

  /// A tag at the start that the source does not have.
  private func tag(at text: Substring) -> Tag {
    guard text.first == "<" else { return .none }
    let name = text.dropFirst().prefix { $0.isASCII && ($0.isLetter || $0 == "_" || $0 == "-") }
    guard name.count <= Self.longestTag, !source.contains("<\(name)") || name.isEmpty else { return .none }
    let next = text.dropFirst(name.count + 1).first
    if next == nil { return .half }
    let isWrapper = name.lowercased().split { "_-".contains($0) }.contains { Self.wrappers.contains(String($0)) }
    return next == ">" && isWrapper ? .whole(String(name)) : .none
  }

  /// `text` up to a closing mark that nothing follows, and also without the first half of one.
  private func without(_ mark: String, at text: Substring, _ isOver: Bool) -> Substring {
    let bare = text.trimmingSuffix(while: \.isWhitespace)
    if bare.hasSuffix(mark) { return bare.dropLast(mark.count).trimmingSuffix(while: \.isWhitespace) }
    if isOver { return text }
    for count in stride(from: mark.count - 1, through: 1, by: -1) where bare.hasSuffix(mark.prefix(count)) {
      return bare.dropLast(count)
    }
    return text
  }

  /// Quotes that hold the whole answer go. Quotes around a part of it stay.
  private func unquoted(_ text: Substring, _ last: Character, _ isOver: Bool) -> Substring {
    let inside = text.dropFirst()
    guard let end = inside.firstIndex(of: last) else { return isOver ? text : inside }
    let isAtEnd = inside[inside.index(after: end)...].allSatisfy(\.isWhitespace)
    return isAtEnd ? inside[..<end] : text
  }
}
