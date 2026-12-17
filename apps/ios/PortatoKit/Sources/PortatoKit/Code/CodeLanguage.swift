/// The language of a code block. The names and the words of a fence are those of the desktop
/// (`packages/dashboard/ui/src/lib/code-lang.ts`).
public enum CodeLanguage: Sendable, Equatable, CaseIterable {
  case python, typescript, tsx, javascript, jsx, shell, console, json, jsonc, yaml, toml, rust, go, diff, sql, css, html
  case c, cpp, objc, swift, java, kotlin, csharp, markdown, xml, docker, make, cmake, powershell, ini, zig

  public var name: String {
    switch self {
    case .python: "Python"
    case .typescript: "TypeScript"
    case .tsx: "TSX"
    case .javascript: "JavaScript"
    case .jsx: "JSX"
    case .shell: "Shell"
    case .console: "Shell session"
    case .json, .jsonc: "JSON"
    case .yaml: "YAML"
    case .toml: "TOML"
    case .rust: "Rust"
    case .go: "Go"
    case .diff: "Diff"
    case .sql: "SQL"
    case .css: "CSS"
    case .html: "HTML"
    case .c: "C"
    case .cpp: "C++"
    case .objc: "Objective-C"
    case .swift: "Swift"
    case .java: "Java"
    case .kotlin: "Kotlin"
    case .csharp: "C#"
    case .markdown: "Markdown"
    case .xml: "XML"
    case .docker: "Dockerfile"
    case .make: "Makefile"
    case .cmake: "CMake"
    case .powershell: "PowerShell"
    case .ini: "INI"
    case .zig: "Zig"
    }
  }

  /// Reads the first word of the text after a fence: `py title="a.py"`, `ts {1,3}`, `rust,ignore`, `{.python}`.
  /// A word that runs into another character, such as `main.py`, names no language.
  public init?(fence: String) {
    var rest = Substring(fence).drop { $0.isWhitespace }
    if rest.first == "{" { rest = rest.dropFirst().drop { $0.isWhitespace } }
    if rest.first == "." { rest = rest.dropFirst() }
    let word = rest.prefix { ($0.isASCII && ($0.isLetter || $0.isNumber)) || "+#-_".contains($0) }
    if let next = rest.dropFirst(word.count).first, !next.isWhitespace, !"{},:=;".contains(next) { return nil }
    guard let language = Self.words[word.lowercased()] else { return nil }
    self = language
  }

  private static let words: [String: CodeLanguage] = [
    "python": .python, "py": .python, "python3": .python, "py3": .python,
    "typescript": .typescript, "ts": .typescript, "mts": .typescript, "cts": .typescript, "tsx": .tsx,
    "javascript": .javascript, "js": .javascript, "mjs": .javascript, "cjs": .javascript, "jsx": .jsx,
    "shell": .shell, "sh": .shell, "bash": .shell, "zsh": .shell, "shellscript": .shell,
    "console": .console, "shellsession": .console, "shell-session": .console, "sh-session": .console,
    "json": .json, "jsonl": .json, "ndjson": .json, "jsonc": .jsonc, "json5": .jsonc,
    "yaml": .yaml, "yml": .yaml, "toml": .toml, "rust": .rust, "rs": .rust, "go": .go, "golang": .go,
    "diff": .diff, "patch": .diff,
    "sql": .sql, "sqlite": .sql, "mysql": .sql, "postgres": .sql, "postgresql": .sql,
    "css": .css, "html": .html, "htm": .html, "c": .c, "h": .c,
    "cpp": .cpp, "c++": .cpp, "cc": .cpp, "cxx": .cpp, "hpp": .cpp, "hxx": .cpp,
    "objc": .objc, "objective-c": .objc, "objectivec": .objc, "objective-c++": .objc, "objc++": .objc, "objcpp": .objc,
    "mm": .objc, "swift": .swift, "java": .java, "kotlin": .kotlin, "kt": .kotlin, "kts": .kotlin,
    "csharp": .csharp, "cs": .csharp, "c#": .csharp, "markdown": .markdown, "md": .markdown,
    "xml": .xml, "svg": .xml, "plist": .xml, "dockerfile": .docker, "docker": .docker,
    "makefile": .make, "make": .make, "mk": .make, "cmake": .cmake,
    "powershell": .powershell, "pwsh": .powershell, "ps1": .powershell, "ini": .ini, "cfg": .ini, "zig": .zig,
  ]
}
