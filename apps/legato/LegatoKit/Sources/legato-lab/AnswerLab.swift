import Foundation
import LegatoKit

/// A text to translate, to explain or to define.
struct AnswerCase: Decodable, Identifiable {
  var id: String
  var text: String
  /// Nil: the ones of the command.
  var actions: [String]?
  /// The instruction of an own action that shows a note, in the place of ``actions``.
  var own: String?
  /// A copy of this built-in action, in the place of ``actions``.
  var copyOf: String?
  /// Each must be in the answer, in any case of the letters. `|` separates alternatives.
  var must: [String]?
  /// Words that say that the model answered the text, or took a word for another one.
  var mustNot: [String]?
  var translateTo: String?
  var translateBack: String?
  /// The language that the person picked for the text.
  var from: String?
  var explainIn: String?
  /// The language of a translation, or the one that an own instruction names.
  var language: String?
  /// The text is from a picture, with the line breaks of the picture.
  var picture: Bool?
  /// The most lines of the answer, for a text from a picture. Without it, the answer has the lines of the text.
  var maxLines: Int?
  var maxWords: Int?
  var minLength: Int?
  /// The number of lines that the instruction asks for.
  var points: Int?

  /// What to run, by its name.
  func runs(_ standard: String) -> [(name: String, action: WritingAction)] {
    if let own { return [("own", WritingAction(name: "own", instruction: own, result: .note))] }
    if let copyOf, let builtin = WritingAction.Builtin(rawValue: copyOf) {
      var copy = WritingAction.standard(builtin)
      copy.id = "copy"
      return [("copy of \(copyOf)", copy)]
    }
    return (actions ?? [standard]).compactMap { name in
      WritingAction.Builtin(rawValue: name).map { (name, .standard($0)) }
    }
  }
}

/// `legato-lab translate` and `legato-lab read`. It finds what a program can find. Read the answers for the rest.
@MainActor
struct AnswerLab {
  var engine: LabEngine
  var options: Options

  func run() async throws -> Bool {
    let isRead = options.command == "read"
    let cases: [AnswerCase] = try options.cases(isRead ? "read.json" : "translate.json")
    var times = Times()
    var right = 0
    var count = 0
    for test in cases {
      for (name, action) in test.runs(isRead ? "explain" : "translate") {
        count += 1
        let start = ContinuousClock.now
        var answer = ""
        var problems: [String]
        do {
          answer = try await engine.run(
            action, on: test.text, not: [], translateTo: test.translateTo,
            translateBack: test.translateBack, explainIn: test.explainIn,
            options: RunOptions(from: test.from, isFromPicture: test.picture ?? false))
          problems = AnswerChecks(test: test, action: action.builtin, answer: answer).problems
        } catch {
          problems = ["error: \(error)"]
        }
        let time = ContinuousClock.now - start
        times.add(time)
        if problems.isEmpty { right += 1 }
        print("\(problems.isEmpty ? "✓" : "✗") \(test.id) / \(name)  \(Times.text(time / .seconds(1)))")
        for problem in problems { print("    !! \(problem)") }
        if options.isVerbose { print("    > \(test.text.replacing("\n", with: "\n    > "))") }
        for line in answer.split(separator: "\n", omittingEmptySubsequences: false) { print("    \(line)") }
      }
    }
    print("== \(right) of \(count) right, \(times.words)")
    return right == count
  }
}

@MainActor
struct AnswerChecks {
  var test: AnswerCase
  /// Nil: an own action, or a copy.
  var action: WritingAction.Builtin?
  var answer: String

  private static let preambles = [
    "here is", "here's", "sure", "certainly", "of course", "this text", "the text means", "explanation", "definition",
    "translation", "hier ist", "voici", "好的", "当然", "这段文字", "这句话的意思是", "このテキスト", "<",
  ]
  private static let marks = ["**", "__", "```", "##", "| ", "• "]

  var problems: [String] {
    var problems: [String] = []
    let (lower, source) = (answer.lowercased(), test.text.lowercased())
    for word in test.must ?? [] where !word.split(separator: "|").contains(where: { lower.contains($0.lowercased()) }) {
      problems.append("missing: \(word)")
    }
    for word in test.mustNot ?? [] where lower.contains(word.lowercased()) { problems.append("has: \(word)") }
    if let words = Self.preambles.first(where: { lower.hasPrefix($0) && !source.hasPrefix($0) }) {
      problems.append("preamble: \(words)")
    }
    for mark in Self.marks where answer.contains(mark) && !test.text.contains(mark) { problems.append("mark: \(mark)") }
    if let least = test.minLength, answer.count < least { problems.append("too short") }
    let words = Self.words(answer)
    if let most = test.maxWords, words > most { problems.append("too long: \(words) words") }
    problems += action == .translate ? ofTranslation() : ofReading(words)
    return problems
  }

  private func ofTranslation() -> [String] {
    var problems: [String] = []
    if let wanted = test.language { problems += language(wanted, of: answer) }
    for part in LabEngine.fixedParts(of: test.text) where !answer.contains(part) { problems.append("lost: \(part)") }
    // A clock can go from 15:20 to 3:20, and a small number can be a word.
    let lost = Self.numbers(test.text).subtracting(Self.numbers(answer)).filter { $0 > 31 }
    let added = Self.numbers(answer).subtracting(Self.numbers(test.text)).filter { $0 > 31 }
    if !lost.isEmpty { problems.append("lost numbers: \(lost.sorted())") }
    // 四十 can become 40.
    let hasNumerals = test.text.contains { "一二三四五六七八九十百千".contains($0) }
    if !added.isEmpty, !hasNumerals { problems.append("new numbers: \(added.sorted())") }
    let (lines, wanted) = (Self.lines(answer), Self.lines(test.text))
    if let most = test.maxLines {
      if lines > most { problems.append("\(lines) lines, more than \(most)") }
    } else if lines != wanted {
      problems.append("\(lines) lines, not \(wanted)")
    }
    let ratio = Double(Self.words(answer)) / Double(max(1, Self.words(test.text)))
    if Self.words(test.text) > 5, !(0.4...2.5).contains(ratio) { problems.append("length: \(ratio)") }
    return problems
  }

  private func ofReading(_ words: Int) -> [String] {
    let lines = answer.split(whereSeparator: \.isNewline).map { String($0.drop(while: \.isWhitespace)) }
    // The other lines of a definition have two languages.
    let meaning = action == .define && lines.count > 1 ? lines[1] : answer
    var problems = language(test.language ?? test.explainIn ?? "en", of: meaning)
    if words > (action == .define ? 75 : 100) { problems.append("too long: \(words) words") }
    let marks = ["- ", "* ", "1. ", "# "]
    if let points = test.points {
      if lines.count != points { problems.append("\(lines.count) lines, not \(points)") }
    } else if lines.contains(where: { line in marks.contains(where: line.hasPrefix) }) {
      problems.append("a list")
    }
    if answer.last == "?" { problems.append("a question at the end") }
    if action == .define, lines.count > 4 { problems.append("\(lines.count) lines") }
    return problems
  }

  /// The recognizer is no use for a few letters. For them, one letter of a script of the language is enough.
  private func language(_ wanted: String, of answer: String) -> [String] {
    if answer.filter(\.isLetter).count >= 24 {
      guard let own = LabEngine.language(of: answer), own != wanted, !(own.hasPrefix("zh") && wanted == "ja") else {
        return []
      }
      // Both scripts write a short Chinese text the same way.
      return ["language: \(own), not \(wanted)"]
    }
    return LabEngine.isScript(of: wanted, in: answer) ? [] : ["script: not \(wanted)"]
  }

  static func lines(_ text: String) -> Int {
    text.split(whereSeparator: \.isNewline).count { $0.contains { !$0.isWhitespace } }
  }

  static func numbers(_ text: String) -> Set<Int> {
    Set(text.split { !("0"..."9").contains($0) }.compactMap { Int($0) })
  }

  /// Words, where two characters of Chinese or Japanese count as about one.
  static func words(_ text: String) -> Int {
    var words = 0.0
    for word in text.split(whereSeparator: \.isWhitespace) {
      let east = word.count(where: LabEngine.isEastAsian)
      words += Double(east) * 0.55 + (east < word.count(where: \.isLetter) || east == 0 ? 1 : 0)
    }
    return Int(words.rounded())
  }
}
