extension CodeHighlighter {
  /// One token of a language with a ``Grammar``.
  mutating func code() {
    guard let grammar else { return line.takeRest(.plain) }
    let next = line.current
    if next.isSpace { return line.take(while: \.isSpace, .plain) }
    if closesHole(next) { return }
    if let open = grammar.blockComment?.open, let close = grammar.blockComment?.close, line.starts(open) {
      line.take(open.count, .comment)
      frames.append(.comment(open: grammar.commentsNest ? open : nil, close: close, depth: 1))
      return
    }
    if let mark = grammar.lineComment, line.starts(mark) { return line.takeRest(.comment) }
    if openString() { return }
    let startsFraction = next == "." && line.peek(1).isDigit && line.peek(-1) != "."
    if next.isDigit || (startsFraction && !isAfterValue) { return number() }
    if next.isWordStart { return word(grammar) }
    if next == "@", let role = grammar.at, line.peek(1).isWordStart || line.peek(1) == "\"" {
      line.take(1, role)
      let isName = role == .function && language != .zig
      return line.take(while: { $0.isWord || (isName && $0 == ".") }, role)
    }
    if next == "#", grammar.hasDirectives { return directive() }
    if next == "-", language == .json || language == .jsonc, line.peek(1).isDigit { return line.take(1, .number) }
    if next == "-", language == .powershell, line.peek(-1).isSpace, Self.powerShellMarks.contains(dashed) {
      return line.take(1 + dashed.count, .mark)
    }
    if next == "$", language == .powershell || language == .cmake { return dollar() }
    if next == "/", grammar.hasRegex, !isAfterValue, let length = regexLength() {
      line.take(length, .regexp)
      isAfterValue = true
      return
    }
    if next == "<", grammar.hasTags, !isAfterValue, openTag() { return }
    mark(next)
  }

  private static let powerShellMarks: Set<String> = [
    "eq", "ne", "gt", "ge", "lt", "le", "and", "or", "not", "like", "notlike", "match", "notmatch", "contains", "in",
    "notin", "is", "as", "replace", "split", "join", "f",
  ]
  private var dashed: String { line.word(from: 1, line.length(from: 1, while: \.isWord)).lowercased() }

  /// Counts the brackets of a hole, and ends it at its own.
  mutating func closesHole(_ next: Scalar) -> Bool {
    guard case .hole(let close, let depth, let role) = frames.last else { return false }
    let open: Scalar = close == ")" ? "(" : "{"
    if next == open { frames[frames.count - 1] = .hole(close: close, depth: depth + 1, role: role) }
    guard next == close else { return false }
    if depth > 0 {
      frames[frames.count - 1] = .hole(close: close, depth: depth - 1, role: role)
      return false
    }
    line.take(1, role)
    frames.removeLast()
    _ = objects.popLast()
    (isAfterValue, isCommand) = (true, false)
    return true
  }

  private mutating func mark(_ mark: Scalar) {
    switch mark {
    case "(", "[", "{":
      let isInObject = objects.last ?? false
      let follows = "=([,?&|".unicodeScalars.contains(lastMark) || (lastMark == ":" && isInObject)
      objects.append(mark == "{" && !isAfterValue && follows && !isTypeAlias)
      (isAfterValue, isTypeAlias) = (false, false)
    case ")", "]", "}":
      _ = objects.popLast()
      isAfterValue = true
    default: isAfterValue = false
    }
    if mark == ";" { isTypeAlias = false }
    if mark != "<", mark != "*" { expected = nil }
    lastMark = line.starts("=>") ? ">" : mark
    line.take(line.starts("=>") || line.starts("->") ? 2 : 1, .mark)
  }

  private mutating func number() {
    line.take(1, .number)
    while !line.isDone {
      let next = line.current, last = line.peek(-1)
      let isSign = (next == "+" || next == "-") && (last == "e" || last == "E") && line.peek(-2).isDigit
      let isPart = (next == "." && line.peek(1).isDigit) || (next == "'" && language == .cpp)
      guard next.isWord || isPart || isSign else { break }
      line.take(1, .number)
    }
    isAfterValue = true
  }

  private mutating func word(_ grammar: Grammar) {
    let hasDashes = language == .powershell
    let length = line.length { $0.isWord || (hasDashes && $0 == "-") }
    let text = line.word(length), name = grammar.ignoresCase ? text.lowercased() : text
    let isMember = line.peek(-1) == "." && line.peek(-2) != "."
    if !isMember { isTypePath = isAfterValue || lastMark == "*" || lastMark == "]" }
    defer { lastMark = "\0" }

    if !isMember, language == .rust, line.peek(length) == "!", line.peek(length + 1) != "=" {
      line.take(length + 1, .function)
      isAfterValue = false
      return
    }
    let isKey = line.next(after: length) == ":" || (line.peek(length) == "?" && line.peek(length + 1) == ":")
    if grammar.hasObjects, objects.last == true, isKey, lastMark == "{" || lastMark == "," {
      return line.take(length, .function)
    }
    let isName =
      Self.softWords.contains(text) && !line.starts("(set)", at: -1)
      && ("(.,)".unicodeScalars.contains(line.peek(length)) || line.next(after: length) == "=")
    if !isMember, !isName, grammar.keywords.contains(name) {
      line.take(length, .keyword)
      isAfterValue = name == "this" || name == "self" || name == "super"
      if grammar.typeWords.contains(name) {
        expected = .type
        isClassLine = name == "class"
        if name == "type" { isTypeAlias = true }
      } else if grammar.functionWords.contains(name) {
        expected = .function
      }
      if name == "return" || name == "default" { lastMarkAfterWord() }
      return
    }
    let role = role(of: text, name, length, isMember: isMember, grammar)
    if expected != nil, line.next(after: length) != "." { expected = nil }
    line.take(length, role)
    isAfterValue = true
  }

  /// Keywords that are also the names of functions and variables.
  private static let softWords: Set<String> = [
    "as", "data", "filter", "from", "get", "is", "match", "of", "open", "select", "set", "type", "value", "where",
  ]

  /// A brace after these words opens an object.
  private mutating func lastMarkAfterWord() {
    guard line.next(after: 0) == "{", grammar?.hasObjects == true else { return }
    line.take(while: \.isSpace, .plain)
    lastMark = "="
    mark("{")
  }

  private func role(
    of text: String, _ name: String, _ length: Int, isMember: Bool, _ grammar: Grammar
  ) -> CodeRole {
    if let expected { return expected }
    if !isMember, grammar.constants.contains(name) { return .number }
    let next = line.peek(length), isCapital = text.first?.isUppercase == true
    if !isMember, grammar.types.contains(name) { return .type }
    if language == .rust, line.starts("::", at: length) || (next == "(" && isCapital) { return .type }
    if next == "(" || (language == .sql && line.next(after: length) == "(" && lastMark != ",") { return .function }
    if language == .powershell { return text.contains("-") ? .function : .plain }
    if language == .python { return isClassLine ? .type : .plain }
    if grammar.hasCapitalConstants, text.count > 1, text.allSatisfy({ $0.isUppercase || $0 == "_" || $0.isNumber }) {
      return .number
    }
    if grammar.hasCapitalTypes, isCapital {
      if isMember, language == .go, isTypePath { return .type }
      if isMember, [.go, .csharp, .javascript, .jsx, .typescript, .tsx].contains(language) { return .plain }
      if language == .csharp && isAfterValue || language == .go && line.isBlankBefore { return .plain }
      let isConstant = text.count > 1 && text.allSatisfy { $0.isUppercase || $0 == "_" || $0.isNumber }
      return isConstant ? .plain : .type
    }
    return .plain
  }

  /// `#include <a.h>`, `#if DEBUG`. Any other `#` is a mark.
  private mutating func directive() {
    let space = line.length(from: 1, while: \.isSpace)
    guard line.peek(1 + space).isLower else { return mark("#") }
    let name = line.word(from: 1 + space, line.length(from: 1 + space, while: \.isWord))
    line.take(1 + space + name.count, .keyword)
    if name == "include" || name == "import", line.next(after: 0) == "<" {
      line.take(while: \.isSpace, .plain)
      line.take(line.length { $0 != ">" } + 1, .string)
    } else if name == "define", line.next(after: 0).isWordStart {
      line.take(while: \.isSpace, .plain)
      line.take(while: \.isWord, .function)
    }
  }

  /// `$name`, `${name}` and `$(code)`.
  mutating func dollar() {
    if line.peek(1) == "(" {
      openHole(2, close: ")", .mark)
      if language == .make {
        let length = line.length(while: \.isWord)
        line.take(length, line.peek(length) == ")" ? .plain : .function)
        isCommand = false
      }
      return
    }
    line.take(1, .mark)
    let name = line.word(line.length(while: \.isWord)).lowercased()
    if language == .powershell, ["true", "false", "null"].contains(name) {
      line.take(name.count, .number)
    } else if !line.isDone, line.current == "{" {
      line.take(1, .mark)
      line.take(while: { $0 != "}" }, .plain)
      line.take(1, .mark)
    } else if !line.isDone, line.current.isWordStart {
      line.take(while: { $0.isWord || (language == .powershell && $0 == ":") }, .plain)
    } else if !line.isDone, line.current.isDigit || "@*#?$!-".unicodeScalars.contains(line.current) {
      line.take(1, .plain)
    }
    isAfterValue = true
  }

  /// A regular expression that ends on this line.
  private func regexLength() -> Int? {
    var at = 1, isInClass = false
    guard line.peek(1) != "/", line.peek(1) != "*" else { return nil }
    while line.at + at < line.count {
      switch line.peek(at) {
      case "\\": at += 1
      case "[": isInClass = true
      case "]": isInClass = false
      case "/" where !isInClass: return at + 1 + line.length(from: at + 1, while: \.isLower)
      default: break
      }
      at += 1
    }
    return nil
  }

  // MARK: Strings

  private mutating func openString() -> Bool {
    let next = line.current
    switch language {
    case .python: return openPython()
    case .rust: return openRust()
    case .json, .jsonc:
      guard next == "\"" || next == "'" else { return false }
      var end = 1
      while line.at + end < line.count, line.peek(end) != next { end += line.peek(end) == "\\" ? 2 : 1 }
      open(Quote(close: String(next), role: line.next(after: end + 1) == ":" ? .function : .string), length: 1)
    case .javascript, .jsx, .typescript, .tsx:
      if next == "`" {
        open(Quote(close: "`", spansLines: true, hole: "${"), length: 1)
      } else if next == "\"" || next == "'" {
        open(Quote(close: String(next), role: isObjectKey(next) ? .function : .string), length: 1)
      } else {
        return false
      }
    case .go:
      if next == "`" {
        open(Quote(close: "`", escape: nil, spansLines: true), length: 1)
      } else if next == "\"" || next == "'" {
        open(Quote(close: String(next)), length: 1)
      } else {
        return false
      }
    case .sql:
      if next == "'" {
        open(Quote(close: "'", escape: nil, spansLines: true), length: 1)
      } else if next == "\"" || next == "`" {
        open(Quote(close: String(next), escape: nil), length: 1)
      } else {
        return false
      }
    case .swift:
      let hashes = line.length { $0 == "#" }, tail = String(repeating: "#", count: hashes)
      guard line.peek(hashes) == "\"" else { return skips(hashes) }
      let isBlock = line.starts("\"\"\"", at: hashes), mark = isBlock ? "\"\"\"" : "\""
      open(
        Quote(close: mark + tail, escape: hashes == 0 ? "\\" : nil, spansLines: isBlock, hole: "\\\(tail)("),
        length: hashes + mark.count)
    case .kotlin:
      if line.starts("\"\"\"") {
        open(Quote(close: "\"\"\"", escape: nil, spansLines: true, hole: "${", hasNames: true), length: 3)
      } else if next == "\"" {
        open(Quote(close: "\"", hole: "${", hasNames: true), length: 1)
      } else {
        return openCharacter()
      }
    case .csharp: return openSharp()
    case .java:
      if line.starts("\"\"\"") {
        open(Quote(close: "\"\"\"", spansLines: true), length: 3)
      } else if next == "\"" {
        open(Quote(close: "\""), length: 1)
      } else {
        return openCharacter()
      }
    case .c, .cpp, .objc:
      let prefix = line.starts("u8") ? 2 : next == "L" || next == "u" || next == "U" || next == "@" ? 1 : 0
      let name = line.length(from: prefix + 2, while: \.isWord)
      if line.starts("R\"", at: prefix), line.peek(prefix + 2 + name) == "(" {
        let delimiter = line.word(from: prefix + 2, name)
        open(
          Quote(close: ")\(delimiter)\"", escape: nil, spansLines: true), length: prefix + delimiter.count + 3)
      } else if line.peek(prefix) == "\"" {
        open(Quote(close: "\""), length: prefix + 1)
      } else {
        return openCharacter()
      }
    case .zig:
      if line.starts("\\\\") {
        line.takeRest(.string)
      } else if next == "\"" {
        open(Quote(close: "\""), length: 1)
      } else {
        return openCharacter()
      }
    case .powershell:
      if line.starts("@\"") || line.starts("@'") {
        let mark = line.peek(1), hasCode = mark == "\""
        open(
          Quote(close: "\(mark)@", escape: nil, spansLines: true, hole: hasCode ? "$(" : nil, hasNames: hasCode),
          length: 2)
      } else if next == "\"" {
        open(Quote(close: "\"", escape: "`", spansLines: true, hole: "$(", hasNames: true), length: 1)
      } else if next == "'" {
        open(Quote(close: "'", escape: nil, spansLines: true), length: 1)
      } else {
        return false
      }
    case .cmake:
      guard next == "\"" else { return false }
      open(Quote(close: "\"", spansLines: true, hole: "${"), length: 1)
    default: return false
    }
    return true
  }

  /// Takes a long row of marks at once. To look at the row again from each mark would take seconds.
  private mutating func skips(_ length: Int) -> Bool {
    if length > 1 { line.take(length, .mark) }
    return length > 1
  }

  private mutating func openCharacter() -> Bool {
    guard line.current == "'" else { return false }
    open(Quote(close: "'"), length: 1)
    return true
  }

  /// `"key":` in an object.
  private func isObjectKey(_ mark: Scalar) -> Bool {
    guard objects.last == true, lastMark == "{" || lastMark == "," else { return false }
    return line.next(after: line.length(from: 1) { $0 != mark } + 2) == ":"
  }

  private mutating func openPython() -> Bool {
    let prefix = line.length { "rRbBfFuUtT".unicodeScalars.contains($0) }, mark = line.peek(prefix)
    guard prefix <= 2, mark == "\"" || mark == "'" else { return false }
    let isBlock = line.peek(prefix + 1) == mark && line.peek(prefix + 2) == mark
    let letters = line.word(prefix).lowercased()
    // A block that stands alone is the text that documents a function.
    let isNote = isBlock && line.isBlankBefore && frames.isEmpty && objects.isEmpty
    open(
      Quote(
        close: String(repeating: String(mark), count: isBlock ? 3 : 1), escape: letters.contains("r") ? nil : "\\",
        spansLines: isBlock, hole: letters.contains("f") || letters.contains("t") ? "{" : nil,
        role: isNote ? .comment : .string), length: prefix + (isBlock ? 3 : 1))
    return true
  }

  private mutating func openRust() -> Bool {
    let prefix = line.length { "brc".unicodeScalars.contains($0) }
    if line.word(prefix).hasSuffix("r") {
      let hashes = line.length(from: prefix) { $0 == "#" }
      guard line.peek(prefix + hashes) == "\"" else { return false }
      let close = "\"" + String(repeating: "#", count: hashes)
      open(Quote(close: close, escape: nil, spansLines: true), length: prefix + hashes + 1)
      return true
    }
    if prefix <= 1, line.peek(prefix) == "\"" {
      open(Quote(close: "\"", spansLines: true), length: prefix + 1)
      return true
    }
    guard line.current == "'" || line.starts("b'") else { return false }
    let mark = line.current == "'" ? 0 : 1
    if line.peek(mark + 1) == "\\" || line.peek(mark + 2) == "'" {
      open(Quote(close: "'"), length: mark + 1)
    } else {
      line.take(1 + line.length(from: 1, while: \.isWord), .type)
    }
    return true
  }

  private mutating func openSharp() -> Bool {
    let prefix = line.length { $0 == "$" || $0 == "@" }, letters = line.word(prefix)
    guard line.peek(prefix) == "\"" else { return prefix == 0 ? openCharacter() : skips(prefix) }
    let hole = letters.contains("$") ? "{" : nil
    if line.starts("\"\"\"", at: prefix) {
      open(Quote(close: "\"\"\"", escape: nil, spansLines: true, hole: hole), length: prefix + 3)
    } else {
      let isRaw = letters.contains("@")
      open(Quote(close: "\"", escape: isRaw ? nil : "\\", spansLines: isRaw, hole: hole), length: prefix + 1)
    }
    return true
  }
}
