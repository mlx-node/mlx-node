import Testing

@testable import LegatoKit

struct CleanerTests {
  /// What a person sees while `answer` comes one character at a time, and at the end.
  private func shown(
    _ answer: String, for source: String = "Hello there", keepsQuotes: Bool = false
  ) -> (steps: [String], last: String) {
    let cleaner = AnswerCleaner(source: source, keepsQuotes: keepsQuotes)
    var steps: [String] = []
    for count in 1...max(1, answer.count) { steps.append(cleaner.clean(String(answer.prefix(count)), isOver: false)) }
    return (steps, cleaner.clean(answer, isOver: true))
  }

  @Test(arguments: [
    ("\n\n  Hi you", "Hi you"), ("<text>\nHi you\n</text>", "Hi you"), ("Hi you\n</text>", "Hi you"),
    ("<new_text>\nHi you\n</new_text>", "Hi you"), ("<Answer>Hi you</Answer>", "Hi you"), ("```text\nHi you\n```", "Hi you"), ("```\nHi you\n```\n", "Hi you"),
    ("\"Hi you\"", "Hi you"), ("“Hi you”", "Hi you"), ("Hi you \n", "Hi you"),
  ])
  func takesAwayWhatStandsAround(_ answer: String, _ clean: String) {
    let (steps, last) = shown(answer)
    #expect(last == clean)
    for step in steps { #expect(clean.hasPrefix(step), "showed \(step)") }
  }

  @Test func quotesAroundAPartStay() {
    #expect(shown("\"Yes\" is what she said").last == "\"Yes\" is what she said")
    #expect(shown("He said \"yes\"").last == "He said \"yes\"")
  }

  @Test func whatTheTextHadStays() {
    #expect(shown("\"Hi you\"", for: "\"Hello there\"").last == "\"Hi you\"")
    #expect(shown("```\nlet a = 1\n```", for: "```\nlet a=1\n```").last == "```\nlet a = 1\n```")
    #expect(shown("<b>Hi</b>", for: "<b>Hello</b>").last == "<b>Hi</b>")
    #expect(shown("use <text> here", for: "Use <text> here").last == "use <text> here")
  }

  /// "Write the command for this and explain it".
  @Test func codeWithWordsAfterItKeepsItsFences() {
    for answer in [
      "```bash\nls -la\n```\n\nThis lists all files.", "```\none\n```\n```\ntwo\n```",
      "```js\nlet a = 1\n```\nand more", "```sh\nls -la\n  ```\n\nThis lists all files.",
      "```py\nx = 'a\n    ```json'\n```\n\nThis sets x.",
    ] { #expect(shown(answer).last == answer) }
    // One block around the whole answer, with another one in it.
    #expect(shown("```markdown\n# T\n```js\nx\n```\nmore\n```").last == "# T\n```js\nx\n```\nmore")
    #expect(shown("```\nHi you").last == "Hi you")
  }

  /// "Make it HTML", and "Put it in quotes".
  @Test func whatTheActionAskedForStays() {
    for answer in ["<p>Hi you</p>", "<p>Hi</p>\n<p>you</p>", "<ul>\n<li>Hi</li>\n</ul>", "<note>Hi you</note>"] {
      #expect(shown(answer).last == answer)
      #expect(shown("```html\n\(answer)\n```").last == answer)
    }
    #expect(shown("\"Hi you\"", keepsQuotes: true).last == "\"Hi you\"")
  }

  /// The marks of another language are no marks that the model added.
  @Test(arguments: [
    ("\"See you tomorrow\"", "“明天见”"), ("\"See you tomorrow\"", "„Bis morgen“"), ("“See you tomorrow”", "「また明日」"),
    ("“See you tomorrow”", "« À demain »"),
  ])
  func aTranslationKeepsItsQuotes(_ source: String, _ answer: String) {
    #expect(shown(answer, for: source).last == answer)
  }

  @Test func aSmallerSignIsNoTag() {
    #expect(shown("<3 you too").last == "<3 you too")
    #expect(shown("< 5 minutes").last == "< 5 minutes")
    #expect(shown("5 < 7 is right").last == "5 < 7 is right")
  }
}
