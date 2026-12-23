import Foundation

/// A small block parser for the Markdown that models write. Inline marks go to `AttributedString`.
nonisolated struct MarkdownParser {
  /// The text can stop in the middle of a mark. Its last line is then shown without half written marks.
  var isStreaming = false

  func parse(_ text: String) -> [(block: MarkdownBlock, offset: Int)] {
    var offsets: [Int] = []
    var lines: [Substring] = []
    var offset = 0
    for line in text.utf8.split(separator: 0x0A, omittingEmptySubsequences: false) {
      offsets.append(offset)
      offset += line.count + 1
      lines.append(Substring(line.last == 0x0D ? line.dropLast() : line))
    }
    if isStreaming, let last = lines.last, MarkdownInline.isHalfMark(last) { lines.removeLast() }
    return blocks(lines, isOpen: isStreaming).map { ($0.block, offsets[$0.line]) }
  }

  private typealias Found = (block: MarkdownBlock, line: Int)

  private func blocks(_ lines: [Substring], isOpen: Bool) -> [Found] {
    var found: [Found] = []
    var index = 0
    let end = lines.lastIndex { !$0.isBlank }.map { $0 + 1 } ?? 0
    while index < end {
      if lines[index].isBlank {
        index += 1
        continue
      }
      let start = index
      let body = block(lines, &index, end, isOpen: isOpen)
      found.append((MarkdownBlock(id: found.count, body: body, indent: lines[start].indent), start))
    }
    return found
  }

  private func block(_ lines: [Substring], _ index: inout Int, _ end: Int, isOpen: Bool) -> MarkdownBlock.Body {
    let line = lines[index]
    if let fence = Fence(line) { return code(lines, &index, end, fence) }
    if let (level, title) = heading(line) {
      index += 1
      return .heading(level: level, inline(title, isOpen: isOpen && index == end))
    }
    if isRule(line) {
      index += 1
      return .rule
    }
    if line.trimmed.hasPrefix(">") { return quote(lines, &index, end, isOpen: isOpen) }
    if let marker = ListMarker(line) { return list(lines, &index, end, marker, isOpen: isOpen) }
    if let table = table(lines, &index, end, isOpen: isOpen) { return table }
    if line.indent >= 4 { return indentedCode(lines, &index, end) }
    return paragraph(lines, &index, end, isOpen: isOpen)
  }

  // MARK: Code

  struct Fence {
    let mark: Character
    let count: Int
    let indent: Int
    let info: String

    /// The host's rules: at most 3 spaces before the marks.
    init?(_ line: Substring) {
      let spaces = line.prefix { $0 == " " }.count
      let text = line.dropFirst(spaces)
      guard spaces <= 3, let mark = text.first, mark == "`" || mark == "~" else { return nil }
      count = text.prefix { $0 == mark }.count
      let info = text.dropFirst(count).trimmed
      guard count >= 3, !(mark == "`" && info.contains("`")) else { return nil }
      self.mark = mark
      self.info = String(info)
      indent = spaces
    }

    /// At most 3 spaces, at least as many marks as the opener, then only spaces or tabs.
    func closes(_ line: Substring) -> Bool {
      let spaces = line.prefix { $0 == " " }.count
      let text = line.dropFirst(spaces)
      let run = text.prefix { $0 == mark }.count
      return spaces <= 3 && run >= count && text.dropFirst(run).allSatisfy { $0 == " " || $0 == "\t" }
    }
  }

  private func code(_ lines: [Substring], _ index: inout Int, _ end: Int, _ fence: Fence) -> MarkdownBlock.Body {
    index += 1
    var text: [Substring] = []
    while index < end, !fence.closes(lines[index]) {
      text.append(lines[index].dropIndent(fence.indent))
      index += 1
    }
    index = min(index + 1, end)
    let language = fence.info.prefix { !$0.isWhitespace && $0 != "{" }
    return .code(language: String(language), text: text.joined(separator: "\n"), info: fence.info)
  }

  private func indentedCode(_ lines: [Substring], _ index: inout Int, _ end: Int) -> MarkdownBlock.Body {
    var text: [Substring] = []
    while index < end, lines[index].isBlank || lines[index].indent >= 4 {
      text.append(lines[index].dropIndent(4))
      index += 1
    }
    while text.last?.isBlank == true { text.removeLast() }
    return .code(language: "", text: text.joined(separator: "\n"), info: "")
  }

  // MARK: Headings, rules and paragraphs

  private func heading(_ line: Substring) -> (Int, Substring)? {
    let text = line.trimmed
    let level = text.prefix { $0 == "#" }.count
    let rest = text.dropFirst(level)
    guard (1...6).contains(level), rest.isEmpty || rest.first == " " || rest.first == "\t" else { return nil }
    var title = rest.trimmed
    while title.last == "#" { title = title.dropLast() }
    return (level, title.trimmed)
  }

  private func isRule(_ line: Substring) -> Bool {
    let marks = line.filter { !$0.isWhitespace }
    guard let mark = marks.first, marks.count >= 3, "-*_".contains(mark) else { return false }
    return marks.allSatisfy { $0 == mark }
  }

  private func paragraph(_ lines: [Substring], _ index: inout Int, _ end: Int, isOpen: Bool) -> MarkdownBlock.Body {
    var text = ""
    let first = index
    while index < end, !lines[index].isBlank {
      let line = lines[index]
      if index > first {
        let marks = line.trimmed
        if let mark = marks.first, mark == "=" || mark == "-", marks.allSatisfy({ $0 == mark }) {
          index += 1
          return .heading(level: mark == "=" ? 1 : 2, inline(Substring(text), isOpen: false))
        }
        if Fence(line) != nil || heading(line) != nil || isRule(line) || marks.hasPrefix(">")
          || ListMarker(line) != nil
        {
          break
        }
        text += lines[index - 1].hasSuffix("  ") || lines[index - 1].hasSuffix("\\") ? "\n" : " "
      }
      text += line.hasSuffix("\\") ? line.dropLast().trimmed : line.trimmed
      index += 1
    }
    return .paragraph(inline(Substring(text), isOpen: isOpen && index == end))
  }

  private func quote(_ lines: [Substring], _ index: inout Int, _ end: Int, isOpen: Bool) -> MarkdownBlock.Body {
    var inner: [Substring] = []
    while index < end, !lines[index].isBlank {
      var text = lines[index].trimmed
      if text.hasPrefix(">") {
        text = text.dropFirst()
        if text.hasPrefix(" ") { text = text.dropFirst() }
      } else if Fence(text) != nil || ListMarker(text) != nil || heading(text) != nil {
        break
      }
      inner.append(text)
      index += 1
    }
    return .quote(blocks(inner, isOpen: isOpen && index == end).map(\.block))
  }

  // MARK: Lists

  struct ListMarker {
    let indent: Int
    /// The column where the item's text starts.
    let offset: Int
    let number: Int?
    let rest: Substring

    init?(_ line: Substring) {
      indent = line.indent
      let text = line.trimmed
      let digits = text.prefix { $0.isASCII && $0.isNumber }
      var width = 1
      if digits.isEmpty {
        guard let mark = text.first, "-*+".contains(mark) else { return nil }
        number = nil
      } else {
        let mark = text.dropFirst(digits.count).first
        guard digits.count <= 9, mark == "." || mark == ")", let value = Int(digits) else { return nil }
        number = value
        width = digits.count + 1
      }
      let after = text.dropFirst(width)
      guard after.isEmpty || after.first == " " || after.first == "\t" else { return nil }
      rest = after.trimmed
      offset = indent + width + 1
    }
  }

  private func list(
    _ lines: [Substring], _ index: inout Int, _ end: Int, _ first: ListMarker, isOpen: Bool
  ) -> MarkdownBlock.Body {
    var items: [MarkdownBlock.Item] = []
    var isLoose = false
    while index < end, let marker = ListMarker(lines[index]), marker.indent < first.indent + 2,
      (marker.number == nil) == (first.number == nil), !isRule(lines[index])
    {
      var inner: [Substring] = [marker.rest]
      index += 1
      while index < end {
        let line = lines[index]
        if line.isBlank {
          let next = lines[index..<end].firstIndex { !$0.isBlank } ?? end
          guard next < end, lines[next].indent >= min(marker.offset, marker.indent + 2) else { break }
          inner.append(contentsOf: lines[index..<next].map { _ in "" })
          index = next
          isLoose = isLoose || ListMarker(lines[next]) == nil
          continue
        }
        let isNested = line.indent >= marker.offset || (line.indent >= marker.indent + 2 && ListMarker(line) != nil)
        if !isNested, ListMarker(line) != nil || Fence(line) != nil || heading(line) != nil || isRule(line) { break }
        inner.append(isNested ? line.dropIndent(marker.offset) : line.trimmed)
        index += 1
      }
      let isLast = index == end
      items.append(item(marker, inner, isOpen: isOpen && isLast))
      if index < end, lines[index].isBlank {
        let next = lines[index..<end].firstIndex { !$0.isBlank } ?? end
        guard next < end, let more = ListMarker(lines[next]), more.indent < first.indent + 2,
          (more.number == nil) == (first.number == nil)
        else { break }
        isLoose = true
        index = next
      }
    }
    return .list(items, isLoose: isLoose)
  }

  private func item(_ marker: ListMarker, _ lines: [Substring], isOpen: Bool) -> MarkdownBlock.Item {
    var lines = lines
    var kind: MarkdownBlock.Item.Marker = marker.number.map { .number($0) } ?? .bullet
    for (mark, done) in [("[ ] ", false), ("[x] ", true), ("[X] ", true)] where lines[0].hasPrefix(mark) {
      kind = .task(done: done)
      lines[0] = lines[0].dropFirst(4)
      break
    }
    return MarkdownBlock.Item(marker: kind, blocks: blocks(lines, isOpen: isOpen).map(\.block))
  }

  // MARK: Tables

  private func table(_ lines: [Substring], _ index: inout Int, _ end: Int, isOpen: Bool) -> MarkdownBlock.Body? {
    guard lines[index].contains("|") else { return nil }
    let header = cells(lines[index])
    let columns = index + 1 < end ? alignments(lines[index + 1]) : nil
    if columns == nil {
      // A table that arrives now: its header is complete before the line that makes it a table.
      let left = end - index
      guard isOpen, lines[index].trimmed.hasPrefix("|"),
        left == 1 || (left == 2 && lines[index + 1].allSatisfy { "|:- \t".contains($0) })
      else { return nil }
      index = end
      return .table(.init(columns: header.map { _ in .leading }, header: header.map { inline($0) }, rows: []))
    }
    guard let columns, columns.count == header.count else { return nil }
    index += 2
    var rows: [[AttributedString]] = []
    while index < end, !lines[index].isBlank, lines[index].contains("|") {
      let row = cells(lines[index])
      let isLast = isOpen && index + 1 == end
      rows.append(
        columns.indices.map { row.indices.contains($0) ? inline(row[$0], isOpen: isLast) : AttributedString() })
      index += 1
    }
    return .table(.init(columns: columns, header: header.map { inline($0) }, rows: rows))
  }

  private func cells(_ line: Substring) -> [Substring] {
    var text = line.trimmed
    if text.hasPrefix("|") { text = text.dropFirst() }
    var cells: [Substring] = []
    var start = text.startIndex
    var isCode = false
    var isEscaped = false
    for index in text.indices {
      let character = text[index]
      if isEscaped {
        isEscaped = false
      } else if character == "\\" {
        isEscaped = true
      } else if character == "`" {
        isCode.toggle()
      } else if character == "|", !isCode {
        cells.append(text[start..<index].trimmed)
        start = text.index(after: index)
      }
    }
    let rest = text[start...].trimmed
    if !rest.isEmpty { cells.append(rest) }
    return cells
  }

  private func alignments(_ line: Substring) -> [MarkdownBlock.Table.Column]? {
    let parts = cells(line)
    guard line.contains("-"), !parts.isEmpty else { return nil }
    var columns: [MarkdownBlock.Table.Column] = []
    for part in parts {
      let marks = part.drop { $0 == ":" }
      guard marks.contains("-"), marks.allSatisfy({ $0 == "-" || $0 == ":" }) else { return nil }
      let (left, right) = (part.hasPrefix(":"), part.hasSuffix(":"))
      columns.append(right ? (left ? .center : .trailing) : .leading)
    }
    return columns
  }

  private func inline(_ text: Substring, isOpen: Bool = false) -> AttributedString {
    MarkdownInline.parse(isOpen ? MarkdownInline.close(text) : String(text))
  }
}

nonisolated extension Substring {
  var trimmed: Substring {
    var text = self
    while let first = text.first, first == " " || first == "\t" { text = text.dropFirst() }
    while let last = text.last, last == " " || last == "\t" { text = text.dropLast() }
    return text
  }
  var isBlank: Bool { allSatisfy(\.isWhitespace) }
  var indent: Int {
    var width = 0
    for character in self {
      if character == " " { width += 1 } else if character == "\t" { width += 4 } else { break }
    }
    return width
  }
  /// Without at most `width` columns of indentation.
  func dropIndent(_ width: Int) -> Substring {
    var text = self
    var left = width
    while left > 0, let first = text.first, first == " " || first == "\t" {
      text = text.dropFirst()
      left -= first == "\t" ? 4 : 1
    }
    return text
  }
}
