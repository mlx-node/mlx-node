import Foundation
import LegatoKit

struct RewriteCase: Decodable, Identifiable {
  var id: String
  var text: String
  /// The built-in actions to run. Nil: all but Translate, Write from notes and How it sounds.
  var actions: [String]?
  /// Words that no answer may lose, such as a name. `|` separates alternatives.
  var must: [String]?
  /// Words that say that the model answered the text or added something.
  var mustNot: [String]?
  var translateTo: String?
  /// The language of a translation.
  var language: String?
}

@MainActor
struct RewriteLab {
  var engine: LabEngine
  var options: Options

  private static let standard = ["improve", "shorten", "friendly", "formal", "confident", "simple"]
  private static let preambles = [
    "here is", "here's", "sure", "certainly", "of course", "hier ist", "voici", "好的", "note:", "<",
  ]

  func run() async throws -> Bool {
    let cases: [RewriteCase] = try options.cases("rewrite.json")
    var times = Times()
    var right = 0
    var count = 0
    for test in cases {
      for name in test.actions ?? Self.standard {
        guard let builtin = WritingAction.Builtin(rawValue: name) else { continue }
        count += 1
        let start = ContinuousClock.now
        var answer = ""
        var problems: [String]
        do {
          let action = WritingAction.standard(builtin)
          answer = try await engine.run(action, on: test.text, not: [], translateTo: test.translateTo)
          problems = self.problems(test, builtin, answer)
        } catch {
          problems = ["error: \(error)"]
        }
        let time = ContinuousClock.now - start
        times.add(time)
        if problems.isEmpty { right += 1 }
        print("\(problems.isEmpty ? "✓" : "✗") \(test.id) / \(name)  \(Times.text(time / .seconds(1)))")
        for problem in problems { print("    !! \(problem)") }
        for line in answer.split(separator: "\n", omittingEmptySubsequences: false) { print("    \(line)") }
      }
    }
    print("== \(right) of \(count) right, \(times.words)")
    return right == count
  }

  private static func numbers(in text: String) -> Set<Int> {
    Set(text.split { !("0"..."9").contains($0) }.compactMap { Int($0) })
  }

  private func problems(_ test: RewriteCase, _ action: WritingAction.Builtin, _ answer: String) -> [String] {
    var problems: [String] = []
    let lower = answer.lowercased()
    let source = test.text.lowercased()
    if let words = Self.preambles.first(where: { lower.hasPrefix($0) && !source.hasPrefix($0) }) {
      problems.append("preamble: \(words)")
    }
    for word in test.mustNot ?? [] where lower.contains(word.lowercased()) { problems.append("added: \(word)") }
    if action == .tone {
      if answer.split(separator: " ").count > 60 { problems.append("too long") }
      return problems
    }
    for word in test.must ?? [] where !word.split(separator: "|").contains(where: { answer.contains($0) }) {
      problems.append("lost: \(word)")
    }
    for link in LabEngine.fixedParts(of: test.text) where !answer.contains(link) { problems.append("lost: \(link)") }
    if action != .write, action != .translate {
      // "3 risks" can come back as "three risks".
      let old = Self.numbers(in: test.text)
      let new = Self.numbers(in: answer)
      let lost = old.subtracting(new).filter { $0 > 12 }
      let added = new.subtracting(old)
      if !lost.isEmpty { problems.append("lost numbers: \(lost.sorted())") }
      if !added.isEmpty { problems.append("new numbers: \(added.sorted())") }
    }
    let wanted = action == .translate ? test.language : LabEngine.language(of: test.text)
    if let wanted, let own = LabEngine.language(of: answer), own != wanted {
      problems.append("language: \(own), not \(wanted)")
    }
    if action == .shorten, test.text.count > 60, answer.count >= test.text.count { problems.append("not shorter") }
    let asks: (String) -> Bool = { $0.contains("?") || $0.contains("？") }
    // "Can you" can become "please" when a text gets more direct.
    if asks(source), !asks(lower), action != .translate, action != .confident {
      problems.append("the question is gone")
    }
    return problems
  }
}
