import Foundation
import Testing

@testable import PortatoKit

struct CodeTests {
  /// `role:text` for each piece that has a color.
  private func colors(_ language: CodeLanguage, _ text: String) -> [String] {
    var highlighter = CodeHighlighter(language)
    return text.split(separator: "\n", omittingEmptySubsequences: false).flatMap { line in
      highlighter.spans(line).filter { $0.role != .plain && $0.role != .mark }.map { "\($0.role):\($0.text)" }
    }
  }

  @Test func theFirstWordOfAFenceNamesTheLanguage() {
    for (fence, language) in [
      ("py title=\"a.py\"", CodeLanguage.python), ("ts {1,3}", .typescript), ("js:line-numbers", .javascript),
      ("rust,ignore", .rust), ("  Python  ", .python), ("{.python .numberLines}", .python), ("C++", .cpp), ("c#", .csharp),
      ("shell-session", .console),
    ] { #expect(CodeLanguage(fence: fence) == language, "\(fence)") }
    for fence in ["", "main.py", "py/x", "\"python\"", "mermaid"] {
      #expect(CodeLanguage(fence: fence) == nil, "\(fence)")
    }
  }

  @Test func aStringAndACommentGoOnOverLines() {
    #expect(
      colors(.python, "def run():\n  \"\"\"Says it.\n  def no\n  \"\"\"\n  return f\"{len(a)} b\"") == [
        "keyword:def", "function:run", "comment:\"\"\"Says it.", "comment:  def no", "comment:  \"\"\"", "keyword:return",
        "string:f\"", "number:{", "function:len", "number:}", "string: b\"",
      ])
    #expect(
      colors(.rust, "/* a /* b */\nfn */ fn go<'a>()") == [
        "comment:/* a /* b */", "comment:fn */", "keyword:fn", "function:go", "type:'a",
      ])
    #expect(colors(.c, "char* a = \"open\nint b;") == ["type:char", "string:\"open", "type:int"])
  }

  @Test func aSlashIsARegexOnlyWhereAValueCanStart() {
    #expect(colors(.javascript, "a = b / c / d") == [])
    #expect(colors(.javascript, "a = /[/]b/g") == ["regexp:/[/]b/g"])
  }

  @Test func tagsHoldCodeAndCodeHoldsTags() {
    #expect(
      colors(.tsx, "return (\n<a b=\"c\">it's {x ? <B /> : 1}</a>\n);\nlet n = 2") == [
        "keyword:return", "function:a", "number:b", "string:\"c\"", "function:B", "number:1", "function:a", "keyword:let",
        "number:2",
      ])
    #expect(
      colors(.html, "<style>\na { b: 1px }\n</style>\n<p>a</p>") == [
        "function:style", "function:a", "function:b", "number:1px", "function:style", "function:p", "function:p",
      ])
  }

  @Test func aShellLineStartsWithACommand() {
    #expect(
      colors(.shell, "A=1 make all && echo \"$(date)\" | cat <<EOF\nmake $A\nEOF\nls -la # no") == [
        "function:make", "function:echo", "string:\"", "function:date", "string:\"", "function:cat", "string:make ",
        "function:ls", "number:-la", "comment:# no",
      ])
    #expect(colors(.console, "$ ls\nls") == ["function:ls"])
  }

  @Test func aBlockOfYamlEndsWithItsIndent() {
    #expect(
      colors(.yaml, "a:\n  - run: |\n      b: c\n    d: 1") == [
        "function:a", "function:run", "keyword:|", "string:      b: c", "function:d", "number:1",
      ])
  }

  @Test(arguments: CodeLanguage.allCases) func noTextIsLost(_ language: CodeLanguage) {
    let pieces = [
      "\"", "'", "`", "${", "$(", "}", ")", "<a", ">", "</", "/*", "*/", "\\", "#", "<<A", "é👩‍👧", "\t", "\r", "a:", "= 1",
      "\n",
    ]
    var highlighter = CodeHighlighter(language)
    for step in 1..<pieces.count {
      let text = (0..<120).map { pieces[($0 * step + $0 / 7) % pieces.count] }.joined()
      for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
        #expect(highlighter.spans(line).map(\.text).joined() == line)
      }
    }
  }
}
