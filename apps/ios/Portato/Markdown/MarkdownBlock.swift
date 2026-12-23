import Foundation

/// One block of an answer, ready to draw.
nonisolated struct MarkdownBlock: Sendable, Equatable, Identifiable {
  enum Body: Sendable, Equatable {
    case paragraph(AttributedString)
    case heading(level: Int, AttributedString)
    /// `info`: the whole info string of its fence, which says whether it is a view.
    case code(language: String, text: String, info: String)
    case list([Item], isLoose: Bool)
    case quote([MarkdownBlock])
    case table(Table)
    case rule
  }
  struct Item: Sendable, Equatable {
    enum Marker: Sendable, Equatable { case bullet, number(Int), task(done: Bool) }
    var marker: Marker
    var blocks: [MarkdownBlock]
  }
  struct Table: Sendable, Equatable {
    enum Column: Sendable { case leading, center, trailing }
    var columns: [Column]
    var header: [AttributedString]
    var rows: [[AttributedString]]
  }
  let id: Int
  let body: Body
  /// The columns before its first line. A `ui` fence is a view only at the start of its line.
  var indent = 0
}

/// The parsed blocks of one entry. New text at the end parses only the last block again.
nonisolated struct MarkdownDocument {
  private(set) var blocks: [MarkdownBlock] = []
  private var text = ""
  private var isStreaming = false
  /// Where the last block starts, in UTF-8 bytes.
  private var tail = 0

  mutating func update(_ new: String, isStreaming streaming: Bool) {
    if new == text, streaming == isStreaming { return }
    let keeps = !blocks.isEmpty && new.utf8.count >= text.utf8.count && new.utf8.starts(with: text.utf8)
    let start = keeps ? tail : 0
    let stable = keeps ? Array(blocks.dropLast()) : []
    let parser = MarkdownParser(isStreaming: streaming)
    let part = new.utf8.dropFirst(start)
    let found = parser.parse(String(Substring(part)))
    blocks = stable + found.map {
      MarkdownBlock(id: stable.count + $0.block.id, body: $0.block.body, indent: $0.block.indent)
    }
    tail = start + (found.last?.offset ?? 0)
    text = new
    isStreaming = streaming
  }
}

/// Keeps every entry's parsed blocks while the conversation is open, so that a row that scrolls back does not parse.
final class MarkdownCache {
  private var documents: [Int: MarkdownDocument] = [:]

  func blocks(_ id: Int, _ text: String, isStreaming: Bool = false) -> [MarkdownBlock] {
    var document = documents.removeValue(forKey: id) ?? MarkdownDocument()
    document.update(text, isStreaming: isStreaming)
    documents[id] = document
    return document.blocks
  }
}
