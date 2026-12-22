import Foundation
import Testing

@testable import PortatoKit

@Suite struct UiSourceTests {
  @Test func stripKeepsOtherFencesAndPlainText() {
    let text = """
      Here is the plan.

      ```ui
      <Card title="Plan">
        <Text>Hi</Text>
      </Card>
      ```

      And the code:

      ```swift
      let a = 1
      ```

      ~~~ui-request
      {intent: "compare"}
      ~~~
      Pack a jacket.
      """
    #expect(
      UiSource.strip(text) == """
        Here is the plan.

        And the code:

        ```swift
        let a = 1
        ```

        Pack a jacket.
        """)
  }

  @Test func aTextWithoutViewsStaysAsItIs() {
    for text in ["", "Plain words.\n", "```python\nprint(1)\n```\n\n\n", "> ```ui\n> <Card/>\n> ```", "    ```ui\n    <Card/>"] {
      #expect(UiSource.strip(text) == text)
    }
  }

  @Test func onlyFencesAtTheTopCount() {
    // Inside another fence, a ui fence is code that the person reads.
    let nested = "````md\n```ui\n<Card/>\n```\n````\n"
    #expect(UiSource.strip(nested) == nested)
    // The host reads `{.ui}` as a view, as the page does.
    #expect(UiSource.strip("```{.ui}\n<Card/>\n```\nB") == "B")
    #expect(UiSource.strip("A\n```ui title\n<Card/>\n```\nB") == "A\n\nB")
    #expect(UiSource.strip("```UI\n<Card/>\n```\nAfter") == "After")
    #expect(UiSource.strip("```uikit\n<Card/>\n```") == "```uikit\n<Card/>\n```")
    #expect(UiSource.strip("```ui`x\n<Card/>\n```") == "```ui`x\n<Card/>\n```")
  }

  @Test func aFenceWithoutCloserRunsToTheEnd() {
    #expect(UiSource.strip("Look:\n\n```ui\n<Card title=\"A\">\n  <Text>half") == "Look:")
    #expect(UiSource.strip("```ui\n<Card/>\n``\nstill inside\n````\nafter") == "after")
  }

  @Test func theSeventeenthFenceStaysCode() {
    let one = "```ui\n<Badge>x</Badge>\n```"
    let text = Array(repeating: one, count: 17).joined(separator: "\n\n")
    #expect(UiSource.strip(text) == one)
  }

  @Test func bidiControlsDoNotHideAFence() {
    #expect(UiSource.strip("A\n\n```u\u{202E}i\n<Card/>\n```\n\nB") == "A\n\nB")
  }

  @Test func windowsLineEndsStillFindTheFence() {
    #expect(UiSource.strip("A\r\n\r\n```ui\r\n<Card/>\r\n```\r\n\r\nB\r\nC") == "A\n\nB\nC")
  }

  @Test func fenceWordReadsAsThePage() {
    #expect(UiSource.fenceWord("ui") == "ui")
    #expect(UiSource.fenceWord("  UI-Request ") == "ui-request")
    #expect(UiSource.fenceWord("{.ui .wide}") == "ui")
    #expect(UiSource.fenceWord("ui{1,3}") == "ui")
    #expect(UiSource.fenceWord("ui.x") == nil)
    #expect(UiSource.fenceWord("") == nil)
    #expect(UiSource.fenceWord(String(repeating: "a", count: 17)) == nil)
    #expect(UiSource.kind(info: "ui-request") == .pass && UiSource.kind(info: "ui") == .inline)
  }

  private static func fence(_ kind: String, _ head: String) -> UiFenceState? {
    UiFenceMeta(["kind": .string(kind), "status": "settled", "head": .string(head), "roots": [], "errors": []])
      .map { UiFenceState(f: 0, meta: $0) }
  }

  @Test func codeBlocksFindTheirFencesByHead() throws {
    let fences = try [
      #require(Self.fence("inline", "<Card title=\"Trip\">")),
      #require(Self.fence("inline", "<Choice prompt=\"How")),
      #require(Self.fence("pass", "{intent: \"compare the hotels by ")),
    ]
    let blocks = [
      UiSource.CodeBlock(place: 1, info: "ui", text: "<Card title=\"Trip\">\n  <Stat/>"),
      UiSource.CodeBlock(place: 2, info: "swift", text: "let a = 1"),
      UiSource.CodeBlock(place: 4, info: "ui-request", text: "{intent: \"compare the hotels by price\"}"),
    ]
    // The phone did not parse the Choice fence as a top-level block: it is skipped.
    #expect(UiSource.align(blocks, fences) == [1: 0, 4: 2])
    // A fence still streaming has a shorter text than its head, or the other way round.
    let streaming = [UiSource.CodeBlock(place: 0, info: "UI", text: "<Card ti")]
    #expect(UiSource.align(streaming, fences) == [0: 0])
    // A block with no fence of its kind stays code.
    let other = [UiSource.CodeBlock(place: 0, info: "ui-request", text: "<Card title=\"Trip\">")]
    #expect(UiSource.align(other, fences).isEmpty)
  }

  /// Only a fence whose opener starts the line is a view: the host does not count an indented one.
  @Test func anIndentedFenceIsCode() throws {
    let head = "<Card title=\"Two plans side by side\">"
    let fences = try [#require(Self.fence("inline", String(head.prefix(32))))]
    let blocks = [
      UiSource.CodeBlock(place: 1, info: "ui", text: head + "\n  <Text>Old</Text>", indent: 3),
      UiSource.CodeBlock(place: 3, info: "ui", text: head + "\n  <Text>New</Text>"),
    ]
    #expect(UiSource.align(blocks, fences) == [3: 0])
    let text = "A\n\n   ```ui\n<Card/>\n   ```\n\nB"
    #expect(UiSource.strip(text) == text)
    #expect(UiSource.strip("- A\n```ui\n<Card/>\n```\nB") == "- A\n\nB")
  }

  /// A line of marks with 4 spaces before it does not close a fence: the example below stays code, and the view after
  /// it is the one that the host builds.
  @Test func anIndentedCloserDoesNotClose() {
    let example = "````markdown\n    ````\n```ui\n<Card title=\"Trip to Tokyo, five days\">\n```\n````"
    let view = "```ui\n<Card title=\"Trip to Tokyo, five days\">\n  <Text>Day one</Text>\n</Card>\n```"
    #expect(UiSource.strip("Like this:\n\n\(example)\n\nHere:\n\n\(view)\n") == "Like this:\n\n\(example)\n\nHere:")
    #expect(UiSource.strip("```ui\n<Card/>\n\t```\n```\nB") == "B")
  }

  /// The first word of the info string, as the host and the page read it.
  @Test func theFenceWordIsTheHosts() {
    let words = [
      "{.ui}", " { .ui }", "ui,foo", "ui:x", "ui;x", "ui=1", "UI", "\tui title", "uix", "ui-request", ".ui", "ui.x",
    ]
    #expect(words.map { UiSource.kind(info: $0) } == [.inline, .inline, .inline, .inline, .inline, .inline, .inline,
      .inline, nil, .pass, .inline, nil])
    #expect(UiSource.kind(info: String(repeating: "u", count: 17)) == nil)
  }

  /// A `{.ui}` fence is a view: it keeps its own tree, and the plain fence after it with the same head keeps the next.
  @Test func aFenceWithAttributesIsAView() throws {
    let head = "<Card title=\"Trip to Tokyo, five\">"
    let fences = try [#require(Self.fence("inline", head)), #require(Self.fence("inline", head))]
    let blocks = [
      UiSource.CodeBlock(place: 1, info: "{.ui}", text: head),
      UiSource.CodeBlock(place: 3, info: "ui", text: head),
    ]
    #expect(UiSource.align(blocks, fences) == [1: 0, 3: 1])
  }

  /// A code block without a fence stays code, and the blocks after it still find theirs.
  @Test func aBlockWithoutFenceSkipsOnlyItself() throws {
    let fences = try [#require(Self.fence("inline", "<Card title=\"Trip\">"))]
    let blocks = [
      UiSource.CodeBlock(place: 1, info: "ui", text: "<Stack>\n  <Text>Example</Text>"),
      UiSource.CodeBlock(place: 2, info: "ui", text: "<Card title=\"Trip\">\n  <Stat/>"),
    ]
    #expect(UiSource.align(blocks, fences) == [2: 0])
  }
}
