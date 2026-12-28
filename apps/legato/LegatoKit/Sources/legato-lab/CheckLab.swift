import Foundation
import LegatoKit

struct CheckCase: Decodable, Identifiable {
  var id: String
  var text: String
  /// Each must be in the corrected text. `|` separates alternatives.
  var must: [String]?
  var mustNot: [String]?
  /// Nothing may change.
  var clean: Bool?
  /// The words that the person wants to keep.
  var keep: [String]?
  var level: CheckLevel?
  var english: EnglishVariant?
  var rules: String?

  func problems(_ corrected: String) -> [String] {
    if clean == true { return corrected == text ? [] : ["false alarm: \(corrected)"] }
    let missing = (must ?? []).filter { !$0.split(separator: "|").contains { corrected.contains($0) } }
    let left = (mustNot ?? []).filter(corrected.contains)
    return missing.map { "missing: \($0)" } + left.map { "still there: \($0)" }
  }
}

@MainActor
struct CheckLab {
  var engine: LabEngine
  var options: Options

  func run() async throws -> Bool {
    let cases: [CheckCase] = try options.cases("check.json")
    var times = Times()
    var right = 0
    var alarms = 0
    for test in cases {
      let start = ContinuousClock.now
      var problems: [String]
      var result: CheckResult?
      do {
        result = try await engine.check(
          test.text, level: test.level ?? .standard, english: test.english ?? .any, rules: test.rules ?? "",
          keep: test.keep ?? [])
        problems = result.map { test.problems($0.corrected) + broken($0) } ?? ["no result"]
      } catch {
        problems = ["error: \(error)"]
      }
      times.add(.now - start)
      if problems.isEmpty { right += 1 } else if test.clean == true { alarms += 1 }
      if !problems.isEmpty || options.isVerbose { show(test, problems, result) }
    }
    let clean = cases.count { $0.clean == true }
    print("== \(right) of \(cases.count) right, \(alarms) false alarms on \(clean) clean texts, \(times.words)")
    return right == cases.count
  }

  private func show(_ test: CheckCase, _ problems: [String], _ result: CheckResult?) {
    print("\(problems.isEmpty ? "✓" : "✗") \(test.id)")
    for problem in problems { print("    \(problem)") }
    if options.isRaw { print("    raw: \(engine.raw)") }
    for correction in result?.corrections ?? [] {
      print("    \(correction.kind): \(correction.corrected)")
      for edit in correction.edits { print("        \(edit.original) → \(edit.replacement)") }
      print("        \(correction.reason)")
    }
  }

  /// What must hold for every answer: the edits are in the text, in order, and give the corrected sentences.
  private func broken(_ result: CheckResult) -> [String] {
    var problems: [String] = []
    let text = result.text as NSString
    var end = 0
    for correction in result.corrections {
      if text.substring(with: correction.range) != correction.original { problems.append("wrong range") }
      let kept = correction.pieces.filter { $0.change != .removed }.map(\.text).joined()
      if kept != correction.corrected { problems.append("the pieces are not the corrected sentence") }
      for edit in correction.edits {
        if edit.range.location < end || text.substring(with: edit.range) != edit.original {
          problems.append("wrong edit: \(edit.original)")
        }
        end = NSMaxRange(edit.range)
      }
    }
    return problems
  }
}
