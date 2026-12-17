/// What a piece of code is. Each role is one hue of the desktop's palette (`ui/src/lib/code-theme.ts`), where several
/// kinds share a hue: a constant is a ``number``, a key or a tag is a ``function``, an operator is a ``mark``.
public enum CodeRole: Sendable, CaseIterable {
  case plain, comment, keyword, string, number, function, type, regexp, mark, added, removed
}

public struct CodeSpan: Sendable, Equatable {
  public var role: CodeRole
  public var text: String
}

/// Colors code line by line. It keeps what a line leaves open, such as a comment or a string, for the next one.
/// It knows the words and the marks of a language, not its grammar, so a rare construct can get another color.
public struct CodeHighlighter: Sendable {
  typealias Scalar = Unicode.Scalar

  /// What is open where the next character stands, the innermost last.
  enum Frame: Sendable {
    /// With an `open`, comments nest.
    case comment(open: String?, close: String, depth: Int)
    case string(Quote)
    /// Code inside a string or a tag.
    case hole(close: Scalar, depth: Int, role: CodeRole)
    /// Between `<name` and `>`.
    case tag(String)
    /// Between two tags of JSX.
    case children
    /// Another language until a line has `close`.
    indirect case embedded(close: String, CodeHighlighter?)
    case heredoc(word: String, hasTabs: Bool, expands: Bool)
    /// A block of YAML text: all lines that are further in.
    case indented(Int)
  }

  struct Quote: Sendable {
    var close: String
    var escape: Scalar? = "\\"
    var spansLines = false
    var hole: String?
    /// `$name` is a variable.
    var hasNames = false
    var role = CodeRole.string
  }

  let language: CodeLanguage
  let grammar: Grammar?
  var line = Line([])
  var frames: [Frame] = []
  /// The role of the name after a word such as `func` or `class`.
  var expected: CodeRole?
  /// The last thing was a value, so a slash divides and an angle bracket compares.
  var isAfterValue = false
  /// For each open bracket, whether it is an object whose names are keys.
  var objects: [Bool] = []
  var lastMark: Scalar = "\0"
  var isTypeAlias = false
  /// In Go, `a pkg.Name` and `*pkg.Name` are types, and `value.Name` is a field.
  var isTypePath = false
  var isClassLine = false
  /// The next word of a shell line is a command.
  var isCommand = true
  /// The last line ended with a backslash.
  var isContinued = false
  var heredoc: Frame?
  var styleDepth = 0
  var stylePart = StylePart.start

  public init(_ language: CodeLanguage) {
    self.language = language
    grammar = Grammar.of(language)
  }

  /// The next line, without its line feed.
  public mutating func spans(_ text: some StringProtocol) -> [CodeSpan] {
    line = Line(Array(text.unicodeScalars))
    read()
    return line.spans
  }

  mutating func read() {
    (expected, isAfterValue, isClassLine) = (nil, false, false)
    switch language {
    case .diff: diff()
    case .yaml: yaml()
    case .markdown: markdown()
    case .html, .xml: markup()
    case .css: style()
    case .shell: shellLine()
    case .console: session()
    case .make: make()
    case .docker: docker()
    case .ini, .toml: settings()
    default: while !line.isDone { step() }
    }
    endLine()
  }

  /// A string that has to end on its line ends here, with all that is open in it.
  private mutating func endLine() {
    if line.isContinued { return }
    let open = frames.firstIndex { if case .string(let quote) = $0 { !quote.spansLines } else { false } }
    if let open { frames.removeSubrange(open...) }
  }

  /// One piece of a language that has a ``Grammar``, or of what is open in it.
  mutating func step() {
    switch frames.last {
    case .comment(let open, let close, let depth): comment(open, close, depth)
    case .string(let quote): string(quote)
    case .tag(let name): tag(name)
    case .children: children()
    default: code()
    }
  }

  mutating func comment(_ open: String?, _ close: String, _ depth: Int) {
    while !line.isDone {
      if line.starts(close) {
        line.take(close.count, .comment)
        frames.removeLast()
        if depth > 1 { frames.append(.comment(open: open, close: close, depth: depth - 1)) }
        return
      }
      if let open, line.starts(open) {
        line.take(open.count, .comment)
        frames[frames.count - 1] = .comment(open: open, close: close, depth: depth + 1)
        return
      }
      line.take(1, .comment)
    }
  }

  mutating func string(_ quote: Quote) {
    while !line.isDone {
      if line.starts(quote.close) {
        line.take(quote.close.count, quote.role)
        frames.removeLast()
        isAfterValue = true
        return
      }
      if let hole = quote.hole, line.starts(hole) {
        if hole == "{", line.peek(1) == "{" {
          line.take(2, .number)
          continue
        }
        return openHole(hole.count, close: hole.hasSuffix("(") ? ")" : "}", .number)
      }
      if line.current == quote.escape {
        if line.at == line.count - 1 { line.isContinued = true }
        line.take(2, quote.role == .comment ? .comment : .number)
      } else if quote.hasNames, isShell, line.current == "$" {
        return dollar()
      } else if quote.hasNames, line.current == "$", line.peek(1).isWordStart {
        line.take(1, .mark)
        line.take(while: \.isWord, .plain)
      } else {
        line.take(1, quote.role)
      }
    }
  }

  mutating func open(_ quote: Quote, length: Int) {
    line.take(length, quote.role)
    frames.append(.string(quote))
  }

  mutating func openHole(_ length: Int, close: Scalar, _ role: CodeRole) {
    line.take(length, role)
    frames.append(.hole(close: close, depth: 0, role: role))
    objects.append(false)
    (isAfterValue, isCommand, lastMark) = (false, true, "(")
  }

  var isShell: Bool { [.shell, .console, .make, .docker].contains(language) }
}

/// One line and the place in it.
struct Line: Sendable {
  let text: [Unicode.Scalar]
  private(set) var at = 0
  private var ends: [(role: CodeRole, end: Int)] = []
  /// The line ends with an escape, so its string goes on.
  var isContinued = false

  init(_ text: [Unicode.Scalar]) { self.text = text }

  var count: Int { text.count }
  var isDone: Bool { at >= text.count }
  var current: Unicode.Scalar { text[at] }
  func peek(_ offset: Int) -> Unicode.Scalar {
    text.indices.contains(at + offset) ? text[at + offset] : "\0"
  }
  func starts(_ word: String, at offset: Int = 0) -> Bool {
    let start = at + offset, scalars = word.unicodeScalars
    return start >= 0 && start + scalars.count <= text.count && zip(scalars, text[start...]).allSatisfy(==)
  }
  /// The distance to the first character that fails.
  func length(from offset: Int = 0, while matches: (Unicode.Scalar) -> Bool) -> Int {
    var end = at + offset
    while end < text.count, matches(text[end]) { end += 1 }
    return end - at - offset
  }
  func word(from offset: Int = 0, _ length: Int) -> String {
    let start = min(at + offset, text.count)
    return String(String.UnicodeScalarView(text[start..<min(start + length, text.count)]))
  }
  /// The distance to a word, or to the end of the line.
  func length(until word: String) -> Int {
    var end = 0
    while at + end < text.count, !starts(word, at: end) { end += 1 }
    return end
  }
  /// The first character after spaces.
  func next(after offset: Int) -> Unicode.Scalar { peek(offset + length(from: offset, while: \.isSpace)) }
  var isBlankBefore: Bool { text[..<at].allSatisfy(\.isSpace) }

  mutating func take(_ length: Int, _ role: CodeRole) {
    let end = min(at + length, text.count)
    guard end > at else { return }
    at = end
    if let last = ends.last, last.role == role { ends[ends.count - 1].end = end } else { ends.append((role, end)) }
  }
  mutating func take(while matches: (Unicode.Scalar) -> Bool, _ role: CodeRole) {
    take(length(while: matches), role)
  }
  mutating func takeRest(_ role: CodeRole) { take(text.count - at, role) }
  mutating func append(_ spans: [CodeSpan]) {
    for span in spans { take(span.text.unicodeScalars.count, span.role) }
  }

  var spans: [CodeSpan] {
    var start = 0
    return ends.map { role, end in
      defer { start = end }
      return CodeSpan(role: role, text: String(String.UnicodeScalarView(text[start..<end])))
    }
  }
}

extension Unicode.Scalar {
  var isSpace: Bool { self == " " || self == "\t" || self == "\r" }
  var isDigit: Bool { ("0"..."9").contains(self) }
  var isUpper: Bool { ("A"..."Z").contains(self) }
  var isLower: Bool { ("a"..."z").contains(self) }
  var isWordStart: Bool { isUpper || isLower || self == "_" || value >= 0x80 }
  var isWord: Bool { isWordStart || isDigit }
}
