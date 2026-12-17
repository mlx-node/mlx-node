/// Shells, the files that hold shell commands, and files of settings.
extension CodeHighlighter {
  mutating func shellLine() {
    if case .heredoc(let word, let hasTabs, let expands) = frames.last {
      let tabs = hasTabs ? line.length { $0 == "\t" } : 0
      if line.word(from: tabs, line.count) == word {
        frames.removeLast()
        return line.takeRest(.mark)
      }
      while !line.isDone {
        if expands, line.current == "$", line.peek(1).isWordStart || line.peek(1) == "{" { dollar() }
        line.take(while: { !expands || $0 != "$" }, .string)
        if !line.isDone, !(line.peek(1).isWordStart || line.peek(1) == "{") { line.take(1, .string) }
      }
      return
    }
    while !line.isDone { shell() }
    isContinued = line.peek(-1) == "\\"
    if !isContinued { isCommand = true }
    if let heredoc { frames.append(heredoc) }
    heredoc = nil
  }

  private mutating func shell() {
    if case .string(let quote) = frames.last { return string(quote) }
    let next = line.current
    if next.isSpace { return line.take(while: \.isSpace, .plain) }
    if closesHole(next) { return }
    switch next {
    case "#" where line.at == 0 || line.peek(-1).isSpace || line.peek(-1) == ";": line.takeRest(.comment)
    case "\\": line.take(2, .number)
    case "'", "\"":
      if line.peek(-1) != "=" { isCommand = false }
      let isExact = next == "'"
      open(Quote(close: String(next), escape: isExact ? nil : "\\", spansLines: true, hasNames: !isExact), length: 1)
    case "$" where line.peek(1) == "'":
      open(Quote(close: "'", spansLines: true), length: 2)
    case "$":
      let wasCommand = isCommand && line.peek(-1) == "="
      dollar()
      if case .hole = frames.last {} else { isCommand = wasCommand }
    case "<" where line.peek(1) == "<" && line.peek(2) != "<": startHeredoc()
    case "|", ";", "`", "&", "(", ")", "{", "}", "<", ">": shellMark(next)
    default: shellWord()
    }
  }

  private mutating func shellMark(_ mark: Scalar) {
    switch mark {
    case "(":
      isCommand = line.peek(-1) != "="
      objects.append(false)
    case ")":
      _ = objects.popLast()
      isCommand = true
    case "&": isCommand = line.peek(1) != ">" && line.peek(-1) != ">" && line.peek(-1) != "<"
    case "<", ">", "}": isCommand = false
    default: isCommand = true
    }
    line.take(1, .mark)
  }

  private mutating func startHeredoc() {
    let hasTabs = line.peek(2) == "-"
    line.take(hasTabs ? 3 : 2, .mark)
    line.take(while: \.isSpace, .plain)
    let quote = line.peek(0), isQuoted = quote == "'" || quote == "\""
    let word = line.word(from: isQuoted ? 1 : 0, line.length(from: isQuoted ? 1 : 0, while: \.isWord))
    line.take(word.unicodeScalars.count + (isQuoted ? 2 : 0), .mark)
    if !word.isEmpty { heredoc = .heredoc(word: word, hasTabs: hasTabs, expands: !isQuoted) }
  }

  private static let shellWords: Set<String> = [
    "if", "then", "else", "elif", "fi", "for", "while", "until", "do", "done", "case", "esac", "select", "function",
    "time", "return", "export", "local", "declare", "readonly", "typeset", "unset", "alias",
  ]

  private mutating func shellWord() {
    let length = max(1, line.length { !$0.isSpace && !"|&;()<>\"'$`\\".unicodeScalars.contains($0) })
    let text = line.word(length), name = line.length(while: \.isWord)
    if line.current.isWordStart, line.peek(name) == "=" || line.starts("+=", at: name) {
      line.take(name, .plain)
      line.take(line.peek(0) == "+" ? 2 : 1, .mark)
      return line.take(max(0, length - name - 1), .plain)
    }
    if expected == .keyword, text == "in" {
      expected = nil
      return line.take(length, .keyword)
    }
    if isCommand, Self.shellWords.contains(text) {
      if text == "for" || text == "case" || text == "select" { (expected, isCommand) = (.keyword, false) }
      if ["return", "export", "local", "declare", "readonly", "typeset", "unset"].contains(text) { isCommand = false }
      return line.take(length, .keyword)
    }
    if isCommand, text != "!", text != "[", text != "[[" {
      isCommand = false
      let isPattern = line.peek(length) == ")" && objects.isEmpty
      return line.take(length, isPattern ? .plain : .function)
    }
    if line.current == "-", length > 1 {
      let flag = line.length { $0.isWord || $0 == "-" }
      line.take(flag, .number)
      return line.take(length - flag, .plain)
    }
    if text != "!" { isCommand = false }
    if ["!", "[", "[[", "]", "]]", "=", "==", "!=", "=~"].contains(text) { return line.take(length, .mark) }
    line.take(length, line.length(while: \.isDigit) == length ? .number : .plain)
  }

  /// A prompt and a command, or the output of one.
  mutating func session() {
    guard frames.isEmpty, !isContinued else { return shellLine() }
    let start = line.length(while: \.isSpace), word = line.length(from: start) { !$0.isSpace }
    let text = line.word(from: start, word)
    let isPrompt = ["$", "%", "#", ">"].contains(text) || (text.contains("@") && "$%#".contains(text.last ?? " "))
    guard isPrompt else { return line.takeRest(.plain) }
    line.take(start + word, .mark)
    shellLine()
  }

  mutating func docker() {
    guard frames.isEmpty, !isContinued else { return shellLine() }
    line.take(while: \.isSpace, .plain)
    guard !line.isDone, line.current != "#" else { return line.takeRest(.comment) }
    let name = line.word(line.length(while: \.isWord)).uppercased()
    line.take(name.count, .keyword)
    isCommand = name == "RUN"
    if name == "FROM" {
      line.take(while: \.isSpace, .plain)
      line.take(while: { !$0.isSpace }, .plain)
      line.take(while: \.isSpace, .plain)
      if line.word(2).uppercased() == "AS" { line.take(2, .keyword) }
    }
    shellLine()
  }

  // MARK: Make

  private static let makeWords: Set<String> = [
    "ifeq", "ifneq", "ifdef", "ifndef", "else", "endif", "include", "-include", "define", "endef", "export", "override",
    "unexport", "vpath",
  ]

  mutating func make() {
    if !frames.isEmpty || isContinued { return shellLine() }
    if line.peek(0) == "\t" {
      line.take(while: \.isSpace, .plain)
      line.take(while: { $0 == "@" || $0 == "-" || $0 == "+" }, .mark)
      return shellLine()
    }
    line.take(while: \.isSpace, .plain)
    let word = line.length { !$0.isSpace && $0 != "(" }
    if Self.makeWords.contains(line.word(word)) { line.take(word, .keyword) }
    let left = line.length { $0 != "=" && $0 != ":" && $0 != "#" && $0 != "?" && $0 != "+" }, mark = line.peek(left)
    let isRule = mark == ":" && line.peek(left + 1) != "=" && !line.starts(":=", at: left + 1)
    if line.at + left < line.count, mark != "#", !line.word(left).contains("$") {
      line.take(left, isRule ? .function : .plain)
    }
    isCommand = false
    while !line.isDone {
      if case .string(let quote) = frames.last {
        string(quote)
      } else if closesHole(line.current) {
        continue
      } else if line.current == "$" {
        dollar()
      } else if line.current == "#", frames.isEmpty {
        line.takeRest(.comment)
      } else if "=:?+()|".unicodeScalars.contains(line.current) {
        line.take(1, .mark)
      } else {
        line.take(1 + line.length(from: 1) { !"$#=:?+()|".unicodeScalars.contains($0) }, .plain)
      }
    }
  }

  // MARK: INI and TOML

  mutating func settings() {
    let isToml = language == .toml
    if frames.isEmpty, objects.isEmpty {
      line.take(while: \.isSpace, .plain)
      guard !line.isDone else { return }
      if line.current == "#" || (line.current == ";" && !isToml) { return line.takeRest(.comment) }
      if line.current == "[" {
        line.take(while: { $0 == "[" }, .mark)
        line.take(while: { $0 != "]" }, .function)
        line.take(while: { $0 == "]" }, .mark)
      } else {
        line.take(while: { $0 != "=" && (isToml || $0 != ":") }, .function)
        line.take(1, .mark)
      }
    }
    while !line.isDone { setting(isToml) }
  }

  private mutating func setting(_ isToml: Bool) {
    if case .string(let quote) = frames.last { return string(quote) }
    let next = line.current
    if next == "\"" || next == "'" {
      let block = String(repeating: String(next), count: 3), isBlock = isToml && line.starts(block)
      let close = isBlock ? block : String(next)
      return open(Quote(close: close, escape: next == "'" ? nil : "\\", spansLines: isBlock), length: close.count)
    }
    guard isToml else { return line.take(1 + line.length(from: 1) { $0 != "\"" }, .plain) }
    if next == "#" { return line.takeRest(.comment) }
    if next.isWord {
      let length = line.length { $0.isWord || $0 == "-" || $0 == "." || $0 == ":" }, text = line.word(length)
      let isValue = next.isDigit || ["true", "false", "inf", "nan"].contains(text)
      return line.take(length, line.next(after: length) == "=" ? .function : isValue ? .number : .plain)
    }
    if next == "[" || next == "{" { objects.append(false) }
    if next == "]" || next == "}" { _ = objects.popLast() }
    line.take(1, next.isSpace ? .plain : .mark)
  }

  // MARK: YAML

  mutating func yaml() {
    let space = line.length(while: \.isSpace)
    if case .indented(let column) = frames.last {
      if space == line.count || space > column { return line.takeRest(.string) }
      frames.removeLast()
    }
    if line.starts("---") || line.starts("...") { line.take(3, .mark) }
    var column = space
    while !line.isDone {
      if case .string(let quote) = frames.last {
        string(quote)
        continue
      }
      let next = line.current, isLast = line.at == line.count - 1
      if next.isSpace {
        line.take(while: \.isSpace, .plain)
      } else if next == "#", line.at == 0 || line.peek(-1).isSpace {
        line.takeRest(.comment)
      } else if next == "-" || next == "?", line.peek(1).isSpace || isLast {
        column = line.at
        line.take(1, .mark)
      } else if next == "|" || next == ">", objects.isEmpty {
        line.take(while: { !$0.isSpace }, .keyword)
        frames.append(.indented(column))
      } else if "[]{},:".unicodeScalars.contains(next) {
        if next == "[" || next == "{" { objects.append(false) }
        if next == "]" || next == "}" { _ = objects.popLast() }
        line.take(1, .mark)
      } else if next == "&" || next == "*" || next == "!" {
        line.take(while: { !$0.isSpace && $0 != "," && $0 != "]" && $0 != "}" }, .type)
      } else if next == "\"" || next == "'" {
        let end = line.length(from: 1) { $0 != next } + 2, isKey = line.peek(end) == ":"
        if isKey { column = line.at }
        let escape: Scalar? = next == "'" ? nil : "\\", role = isKey ? CodeRole.function : .string
        open(Quote(close: String(next), escape: escape, spansLines: true, role: role), length: 1)
      } else {
        yamlWord(&column)
      }
    }
  }

  private mutating func yamlWord(_ column: inout Int) {
    var length = 0, isKey = false
    while line.at + length < line.count {
      let next = line.peek(length), after = line.at + length + 1
      if next == ":", after >= line.count || line.peek(length + 1).isSpace {
        isKey = true
        break
      }
      if next == "#", length > 0, line.peek(length - 1).isSpace { break }
      if !objects.isEmpty, next == "," || next == "]" || next == "}" { break }
      length += 1
    }
    while length > 1, line.peek(length - 1).isSpace { length -= 1 }
    if isKey { column = line.at }
    let text = line.word(length)
    let isNumber = Double(text) != nil && text.unicodeScalars.contains(where: \.isDigit)
    let isConstant = isNumber || ["true", "false", "null", "~", "yes", "no", "on", "off"].contains(text.lowercased())
    line.take(max(1, length), isKey ? .function : isConstant ? .number : .string)
  }

  // MARK: Diff

  mutating func diff() {
    let heads = ["+++ ", "--- ", "diff ", "index ", "new file", "deleted file", "similarity ", "rename "]
    if heads.contains(where: { line.starts($0) }) { return line.takeRest(.comment) }
    switch line.peek(0) {
    case "@": line.takeRest(.keyword)
    case "+", ">": line.takeRest(.added)
    case "-", "<": line.takeRest(.removed)
    default: line.takeRest(.plain)
    }
  }
}
