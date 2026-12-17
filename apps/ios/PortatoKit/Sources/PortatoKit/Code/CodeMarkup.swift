/// HTML, XML, the tags of JSX, CSS and Markdown.
extension CodeHighlighter {
  enum StylePart: Sendable { case start, selector, value }

  mutating func markup() {
    while !line.isDone {
      switch frames.last {
      case .comment(let open, let close, let depth): comment(open, close, depth)
      case .string(let quote): string(quote)
      case .tag(let name): tag(name)
      case .embedded(let close, let inner): embedded(close, inner)
      default: markupText()
      }
    }
  }

  private mutating func markupText() {
    if line.starts("<!--") {
      line.take(4, .comment)
      frames.append(.comment(open: nil, close: "-->", depth: 1))
    } else if line.starts("<![CDATA[") {
      line.take(9, .mark)
      frames.append(.embedded(close: "]]>", nil))
    } else if line.current == "<", ["/", "!", "?"].contains(line.peek(1)) || line.peek(1).isWordStart {
      startTag(line.peek(1).isWordStart ? 1 : 2)
    } else if line.current == "&", line.peek(1).isWord || line.peek(1) == "#" {
      let length = line.length(from: 1) { $0.isWord || $0 == "#" } + 1
      line.take(line.peek(length) == ";" ? length + 1 : 1, line.peek(length) == ";" ? .number : .plain)
    } else {
      line.take(1 + line.length(from: 1) { $0 != "<" && $0 != "&" }, .plain)
    }
  }

  private mutating func startTag(_ marks: Int) {
    let name = line.word(from: marks, line.length(from: marks, while: \.isTagName))
    line.take(marks, .mark)
    line.take(while: \.isTagName, .function)
    frames.append(.tag(marks == 1 ? name.lowercased() : ""))
  }

  mutating func tag(_ name: String) {
    let next = line.current, isJsx = language != .html && language != .xml
    if next.isSpace {
      line.take(while: \.isSpace, .plain)
    } else if line.starts("/>") {
      line.take(2, .mark)
      frames.removeLast()
      isAfterValue = true
    } else if next == ">" {
      line.take(1, .mark)
      frames.removeLast()
      isAfterValue = true
      if isJsx {
        frames.append(.children)
      } else if language == .html, name == "script" || name == "style" {
        frames.append(.embedded(close: "</\(name)", CodeHighlighter(name == "script" ? .javascript : .css)))
      }
    } else if next == "\"" || next == "'" {
      open(Quote(close: String(next), escape: nil, spansLines: true), length: 1)
    } else if next == "{", isJsx {
      openHole(1, close: "}", .mark)
    } else if next.isWordStart {
      line.take(while: \.isTagName, .number)
    } else if next == "=", !isJsx, !"\"' >".unicodeScalars.contains(line.peek(1)) {
      line.take(1, .mark)
      line.take(while: { !$0.isSpace && $0 != ">" }, .string)
    } else {
      line.take(1, .mark)
    }
  }

  /// A tag of JSX. `<T,>` and `<T extends` are the types of a function.
  mutating func openTag() -> Bool {
    if line.peek(1) == ">" {
      line.take(2, .mark)
      frames.append(.children)
      return true
    }
    guard line.peek(1).isWordStart else { return false }
    let length = line.length(from: 1, while: \.isTagName) + 1
    if line.next(after: length) == "," || line.starts(" extends ", at: length) { return false }
    startTag(1)
    return true
  }

  mutating func children() {
    if line.starts("</") {
      line.take(2, .mark)
      line.take(while: \.isTagName, .function)
      line.take(while: \.isSpace, .plain)
      if !line.isDone, line.current == ">" { line.take(1, .mark) }
      frames.removeLast()
      isAfterValue = true
    } else if line.current == "{" {
      openHole(1, close: "}", .mark)
    } else if line.current != "<" || !openTag() {
      line.take(1 + line.length(from: 1) { $0 != "<" && $0 != "{" }, .plain)
    }
  }

  /// The text up to `close` in its own language.
  private mutating func embedded(_ close: String, _ inner: CodeHighlighter?) {
    let length = line.length(until: close), isEnd = line.at + length < line.count
    if var inner {
      line.append(inner.spans(line.word(length)))
      frames[frames.count - 1] = .embedded(close: close, inner)
    } else {
      line.take(length, .plain)
      if isEnd { line.take(close.count, .mark) }
    }
    if isEnd { frames.removeLast() }
  }

  // MARK: CSS

  mutating func style() {
    while !line.isDone {
      let next = line.current
      if case .comment(let open, let close, let depth) = frames.last {
        comment(open, close, depth)
      } else if case .string(let quote) = frames.last {
        string(quote)
      } else if next.isSpace {
        line.take(while: \.isSpace, .plain)
      } else if line.starts("/*") {
        line.take(2, .comment)
        frames.append(.comment(open: nil, close: "*/", depth: 1))
      } else if next == "\"" || next == "'" {
        open(Quote(close: String(next)), length: 1)
      } else if next == "{" || next == "}" || next == ";" {
        line.take(1, .mark)
        stylePart = .start
      } else if next == "@" {
        line.take(1 + line.length(from: 1, while: \.isStyleName), .keyword)
        stylePart = .value
      } else {
        if stylePart == .start { stylePart = startsSelector ? .selector : .value }
        if stylePart == .selector { selector(next) } else { styleValue(next) }
      }
    }
  }

  /// A rule has a brace, and a property has a colon. A selector can also go on after a comma.
  private var startsSelector: Bool {
    let length = line.length { $0 != "{" && $0 != ";" && $0 != "}" }, end = line.peek(length)
    if end == "{" { return true }
    if end == ";" || end == "}" { return false }
    let text = line.word(length)
    return !text.contains(":") || text.last { !$0.isWhitespace } == ","
  }

  private mutating func selector(_ next: Scalar) {
    if next == "." || next == "#" || next == ":" {
      line.take(line.length { $0 == next }, .number)
      line.take(while: \.isStyleName, .number)
    } else if next == "[" {
      line.take(1, .mark)
      line.take(while: \.isStyleName, .number)
    } else if next.isDigit {
      line.take(while: { $0.isDigit || $0 == "." || $0 == "%" }, .number)
    } else if next.isStyleName || next == "*" || next == "&" {
      line.take(1, .function)
      line.take(while: \.isStyleName, .function)
    } else {
      line.take(1, .mark)
    }
  }

  private mutating func styleValue(_ next: Scalar) {
    let isNumber = next.isDigit || ((next == "." || next == "-" || next == "+") && line.peek(1).isDigit)
    if isNumber {
      line.take(1, .number)
      line.take(while: { $0.isWord || $0 == "." || $0 == "%" }, .number)
    } else if next == "#" {
      line.take(1 + line.length(from: 1, while: \.isWord), .number)
    } else if next == "!" {
      line.take(1 + line.length(from: 1, while: \.isWord), .keyword)
    } else if next.isStyleName {
      let length = line.length(while: \.isStyleName), name = line.word(length)
      if name.hasPrefix("--") { return line.take(length, .plain) }
      if name == "and" || name == "not" || name == "or" { return line.take(length, .keyword) }
      let isFunction = line.peek(length) == "(" || line.next(after: length) == ":"
      line.take(length, isFunction ? .function : .number)
    } else {
      line.take(1, .mark)
    }
  }

  // MARK: Markdown

  mutating func markdown() {
    let space = line.length(while: \.isSpace)
    if case .embedded(let close, var inner) = frames.last {
      let marks = line.length(from: space) { $0 == close.unicodeScalars.first }
      if line.starts(close, at: space), space + marks == line.count {
        frames.removeLast()
        return line.takeRest(.mark)
      }
      guard inner != nil else { return line.takeRest(.plain) }
      line.append(inner?.spans(line.word(line.count)) ?? [])
      frames[frames.count - 1] = .embedded(close: close, inner)
      return
    }
    line.take(space, .plain)
    guard !line.isDone else { return }
    let next = line.current, count = line.length { $0 == next }
    if (next == "`" || next == "~") && count >= 3 {
      let close = line.word(count)
      line.take(count, .mark)
      let info = line.word(line.count)
      line.takeRest(.plain)
      // Markdown in Markdown stays plain. Else each open fence would read all the lines after it once more.
      let inner = CodeLanguage(fence: info).flatMap { $0 == .markdown ? nil : CodeHighlighter($0) }
      frames.append(.embedded(close: close, inner))
      return
    }
    if next == "#", count <= 6, line.peek(count).isSpace { return line.takeRest(.keyword) }
    if next == "-" || next == "*", count >= 3, count == line.count - line.at { return line.takeRest(.mark) }
    let digits = line.length(while: \.isDigit)
    if next == ">" || ("-*+".unicodeScalars.contains(next) && line.peek(1).isSpace) {
      line.take(1, .mark)
    } else if digits > 0, line.peek(digits) == ".", line.peek(digits + 1).isSpace {
      line.take(digits + 1, .mark)
    }
    while !line.isDone { markdownText() }
  }

  private mutating func markdownText() {
    switch line.current {
    case "`":
      let count = line.length { $0 == "`" }, mark = String(repeating: "`", count: count)
      var end = count
      while line.at + end < line.count, !line.starts(mark, at: end) { end += 1 }
      if line.at + end < line.count { line.take(end + count, .string) } else { line.take(count, .plain) }
    case "[":
      let text = line.length { $0 != "]" }
      if line.peek(text + 1) == "(" {
        line.take(1, .mark)
        line.take(text - 1, .string)
        line.take(2, .mark)
        line.take(while: { $0 != ")" }, .function)
        line.take(1, .mark)
      } else {
        line.take(1, .plain)
      }
    case "*" where line.peek(1) == "*", "_" where line.peek(1) == "_": line.take(2, .mark)
    default: line.take(1 + line.length(from: 1) { $0 != "`" && $0 != "[" && $0 != "*" && $0 != "_" }, .plain)
    }
  }
}

extension Unicode.Scalar {
  fileprivate var isTagName: Bool { isWord || self == "-" || self == ":" || self == "." }
  fileprivate var isStyleName: Bool { isWord || self == "-" }
}
