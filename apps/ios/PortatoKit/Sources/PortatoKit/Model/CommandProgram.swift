/// The program that a shell command line runs. Only the first word of the first pipeline counts.
/// The rules are those of `packages/dashboard/ui/src/lib/command-program.ts`.
public enum CommandProgram {
  private struct Word {
    /// Without its quotes and escapes.
    var text: String
    var raw: String
  }

  private static let wrappers: Set<String> = ["env", "sudo", "time"]

  /// `/usr/bin/git` is `git`. Nil when the line has no first word.
  public static func name(_ line: String) -> String? {
    let line = Array(line.unicodeScalars)
    var at: Int? = 0
    while let from = at {
      let (words, chains, next) = segment(line, from)
      let program = program(words)
      guard program == "cd", chains, let next else { return program.flatMap(base) }
      at = next
    }
    return nil
  }

  /// The mark that a command row shows for the program; nil for the terminal glyph.
  public static func brand(_ program: String) -> String? {
    var name = program
    let lower = program.lowercased()
    for end in [".exe", ".cmd", ".bat"] where lower.hasSuffix(end) && lower.count > end.count {
      name = String(lower.dropLast(end.count))
    }
    return switch name {
    case "gh": "github"
    case "firecrawl": "firecrawl"
    case "git": "git"
    case "node", "nodejs": "nodejs"
    case "npm", "npx": "npm"
    case "docker", "docker-compose": "docker"
    case "cargo": "rust"
    case "vite": "vite"
    case "vp": "viteplus"
    case "vitest": "vitest"
    case "oxlint", "oxfmt", "oxnode": "oxc"
    case "bun", "bunx": "bun"
    case "xcodebuild", "xcrun", "xcode-select": "xcode"
    case "powershell", "pwsh": "powershell"
    case "wsl", "wslg": "wsl"
    default: isPython(name) ? "python" : nil
    }
  }

  private static func isPython(_ name: String) -> Bool {
    guard name.hasPrefix("python") else { return false }
    let version = name.dropFirst(6).unicodeScalars
    guard let first = version.first else { return true }
    return isDigit(first) && version.allSatisfy { isDigit($0) || $0 == "." }
  }

  private static func isDigit(_ scalar: Unicode.Scalar) -> Bool { ("0"..."9").contains(scalar) }
  private static func isNameStart(_ scalar: Unicode.Scalar) -> Bool {
    scalar == "_" || ("A"..."Z").contains(scalar) || ("a"..."z").contains(scalar)
  }

  /// `NAME=value`: a variable for the command.
  private static func isAssignment(_ raw: String) -> Bool {
    let name = raw.unicodeScalars.prefix { $0 != "=" }
    guard let first = name.first, name.endIndex != raw.unicodeScalars.endIndex, isNameStart(first) else { return false }
    return name.allSatisfy { isNameStart($0) || isDigit($0) }
  }

  private static func program(_ words: [Word]) -> String? {
    var isWrapped = false
    for word in words {
      if isAssignment(word.raw) || (isWrapped && word.text.hasPrefix("-")) { continue }
      if wrappers.contains(word.text) {
        isWrapped = true
        continue
      }
      return word.text
    }
    return nil
  }

  private static func base(_ path: String) -> String? {
    path.split(omittingEmptySubsequences: false) { $0 == "/" || $0 == "\\" }.last.flatMap {
      $0.isEmpty ? nil : String($0)
    }
  }

  /// The words up to the first `|`, `||`, `;`, `&`, `&&` or line break outside quotes. `chains`: the next part runs
  /// after this one.
  private static func segment(_ line: [Unicode.Scalar], _ from: Int) -> (words: [Word], chains: Bool, next: Int?) {
    var words: [Word] = []
    var text = String.UnicodeScalarView()
    var start: Int?
    func string(_ part: some Sequence<Unicode.Scalar>) -> String {
      var view = String.UnicodeScalarView()
      view.append(contentsOf: part)
      return String(view)
    }
    func finish(_ end: Int) {
      if let start { words.append(Word(text: String(text), raw: string(line[start..<min(end, line.count)]))) }
      text = .init()
      start = nil
    }
    func at(_ index: Int) -> Unicode.Scalar? { line.indices.contains(index) ? line[index] : nil }
    func end(_ index: Int, _ chains: Bool, _ next: Int) -> ([Word], Bool, Int?) {
      finish(index)
      return (words, chains, next < line.count ? next : nil)
    }
    var i = from
    while i < line.count {
      let ch = line[i]
      switch ch {
      case "'":
        start = start ?? i
        let stop = line[(i + 1)...].firstIndex(of: "'") ?? line.count
        text.append(contentsOf: line[(i + 1)..<stop])
        i = stop + 1
        continue
      case "\"":
        start = start ?? i
        i += 1
        while i < line.count, line[i] != "\"" {
          if line[i] == "\\", let next = at(i + 1), ["\"", "\\", "$", "`", "\n"].contains(next) {
            if next != "\n" { text.append(next) }
            i += 2
          } else {
            text.append(line[i])
            i += 1
          }
        }
        i += 1
        continue
      case "\\":
        if let next = at(i + 1), next != "\n" {
          start = start ?? i
          text.append(next)
        }
        i += 2
        continue
      case "\n", ";": return end(i, true, i + 1)
      case "|": return end(i, false, at(i + 1) == "|" ? i + 2 : i + 1)
      case "&":
        if at(i + 1) == "&" { return end(i, true, i + 2) }
        // `2>&1` and `&>file` are redirections.
        if at(i - 1) != ">", at(i - 1) != "<", at(i + 1) != ">" { return end(i, false, i + 1) }
      case " ", "\t":
        finish(i)
        i += 1
        continue
      default: break
      }
      start = start ?? i
      text.append(ch)
      i += 1
    }
    return end(line.count, false, line.count)
  }
}
