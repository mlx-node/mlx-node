import Testing

@testable import LegatoKit

struct CheckAnswerTests {
  private let sentences = ["One.", "a | b are here", "Three."]

  /// The answer in pieces of each size gives the same entries.
  private func read(_ answer: String, _ format: AnswerFormat) throws -> [CheckEntry] {
    var all: [[CheckEntry]] = []
    for size in [1, 3, 7, max(1, answer.count)] {
      var reader = CheckAnswerReader(format, sentences: sentences)
      var entries: [CheckEntry] = []
      var rest = answer[...]
      while !rest.isEmpty {
        entries += reader.add(String(rest.prefix(size)))
        rest = rest.dropFirst(size)
      }
      entries += try reader.end()
      all.append(entries)
    }
    #expect(all.allSatisfy { $0 == all[0] })
    return all[0]
  }

  @Test func readsLines() throws {
    #expect(
      try read("1 | Uno. | A \"quote\" in it\n[3] | Tres. | why | more", .lines) == [
        CheckEntry(number: 1, kind: .mistake, corrected: "Uno.", reason: "A \"quote\" in it"),
        CheckEntry(number: 3, kind: .mistake, corrected: "Tres.", reason: "why | more"),
      ])
  }

  @Test func readsTheKind() throws {
    #expect(try read("1 | clarity | Uno. | long", .lines).first?.kind == .clarity)
  }

  @Test func aSentenceCanHaveABar() throws {
    let entry = try #require(try read("2 | a | b is here | agreement", .lines).first)
    #expect(entry.corrected == "a | b is here")
    #expect(entry.reason == "agreement")
  }

  @Test(arguments: ["OK", "ok.", "```\nOK\n```"])
  func nothingToFix(_ answer: String) throws { #expect(try read(answer, .lines).isEmpty) }

  @Test(arguments: [
    "9 | Nine. | no such sentence", "0 | Zero. | no", "Here is a poem about the sea.", "OK\nHere is a poem.", "", "\n",
    "```\n```", "---",
  ])
  func otherWordsAndNothingAreNoAnswer(_ answer: String) {
    #expect(throws: WritingProblem.badAnswer) { try read(answer, .lines) }
  }

  @Test func readsAnObjectAsSoonAsItIsWhole() throws {
    var reader = CheckAnswerReader(.schema, sentences: sentences)
    #expect(reader.add(#"{"fixes":[{"n":1,"corrected":"A \"}\" b","reason":"x"#).isEmpty)
    #expect(reader.add(#""},{"n":3"#) == [CheckEntry(number: 1, kind: .mistake, corrected: "A \"}\" b", reason: "x")])
    #expect(throws: WritingProblem.badAnswer) { try reader.end() }
  }

  @Test func readsTheWholeSchema() throws {
    let answer = #"{"fixes":[{"n":2,"kind":"clarity","corrected":"é你","reason":""}]}"#
    #expect(try read(answer, .schema) == [CheckEntry(number: 2, kind: .clarity, corrected: "é你", reason: "")])
    #expect(try read(#"{"fixes":[]}"#, .schema).isEmpty)
  }
}
