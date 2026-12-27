import Foundation

/// Checks a text sentence by sentence and remembers each one. The memory lives as long as this object, and nothing of
/// it goes to a file.
@MainActor
final class Checker {
  private struct Key: Hashable, Sendable {
    var sentence: String
    var rules: CheckRules
    var model: String
  }
  private struct Verdict {
    /// Nil: the sentence is right.
    var corrected: String?
    var kind = Correction.Kind.mistake
    var reason = ""
    var age: Int
  }
  /// What the device finds in a sentence.
  private struct Local: Sendable {
    var text: String
    /// With the person's own replacements. The model gets this one.
    var prepared: String
    var spelled: String
  }

  private struct Job: Sendable {
    var sentences: [Sentence]
    var locals: [Local]
    var keys: [Key]
    var rules: CheckRules
    /// Gives the person what is known so far. True: this is all.
    var tell: @MainActor (Bool) -> Void
  }
  /// The windows that no request has yet.
  @MainActor private final class Rest {
    private var windows: ArraySlice<CheckWindow>
    init(_ windows: [CheckWindow]) { self.windows = windows[...] }
    func next() -> CheckWindow? { windows.popFirst() }
  }
  private struct Spelled: Hashable {
    var sentence: String
    var language: String
    var english: EnglishVariant
  }

  private static let maxVerdicts = 2000

  private let spelling: any SpellChecking
  private var spelled: [Spelled: [WordFix]] = [:]
  private var languages: [String: String?] = [:]
  private var verdicts: [Key: Verdict] = [:]
  private var age = 0
  private var dismissed: Set<String> = []

  init(spelling: any SpellChecking) { self.spelling = spelling }

  func dismiss(_ correction: Correction) { dismissed.insert(correction.baseId) }

  /// `model` nil: only the device looks, and `problem` says why.
  func check(
    _ text: String, rules: CheckRules, words: WordList, model: (any TextModel)?, problem: WritingProblem?
  ) -> AsyncThrowingStream<CheckResult, any Error> {
    AsyncThrowingStream { sink in
      let task = Task {
        do {
          try await run(text, rules: rules, words: words, model: model, problem: problem) { sink.yield($0) }
          sink.finish()
        } catch {
          sink.finish(throwing: error)
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }

  private func run(
    _ text: String, rules: CheckRules, words: WordList, model: (any TextModel)?, problem: WritingProblem?,
    tell: @escaping @MainActor (CheckResult) -> Void
  ) async throws {
    let sentences = Sentence.split(text)
    let whole = Languages.detect(text)
    var found: [Local] = []
    for sentence in sentences {
      found.append(local(sentence, rules: rules, words: words, language: whole))
      // To guess a word takes the system 10 ms and more, and the app must go on between two sentences.
      await Task.yield()
      try Task.checkCancellation()
    }
    let locals = found
    let name = model?.name(for: .check) ?? ""
    let keys = locals.map { Key(sentence: $0.prepared, rules: rules, model: name) }

    let job = Job(sentences: sentences, locals: locals, keys: keys, rules: rules) { isComplete in
      tell(CheckResult(text: text, corrections: self.corrections(sentences, locals, keys), isComplete: isComplete))
    }
    let missing = sentences.indices.filter { verdicts[keys[$0]] == nil && Self.hasWords(sentences[$0].text) }
    if missing.isEmpty { return job.tell(true) }
    job.tell(false)
    guard let model else { throw problem ?? .notSetUp }

    // The same sentence twice in a text is one question.
    var seen: Set<Key> = []
    let asked = missing.filter { seen.insert(keys[$0]).inserted }
    let windows = CheckWindow.windows(for: asked, lengths: sentences.map(\.text.count))
    let rest = Rest(windows)
    try await withThrowingTaskGroup(of: Void.self) { group in
      for _ in 0..<min(max(1, model.width), windows.count) {
        group.addTask { while let window = await rest.next() { try await self.ask(window, job, model) } }
      }
      try await group.waitForAll()
    }
    try Task.checkCancellation()
    job.tell(true)
  }

  /// One request. A correction counts as soon as it comes, so an answer that is stopped half way still saved work. The
  /// model can answer in any order, so only a whole answer says that the other sentences are right.
  private func ask(_ window: CheckWindow, _ job: Job, _ model: any TextModel) async throws {
    let (sentences, locals, keys, rules) = (job.sentences, job.locals, job.keys, job.rules)
    let texts = window.places.map { sentences[$0].mark + locals[$0].prepared }
    // Told of a variant, a model can turn a German sentence into English.
    let hasEnglish = window.asked.contains {
      Languages.isSame(language(of: locals[window.places[$0 - 1]].prepared) ?? "en", "en")
    }
    var prompt = Prompt(
      task: .check, system: CheckPrompt.system(rules, format: model.format),
      user: CheckPrompt.user(texts, asked: window.asked, keep: rules.keep, english: hasEnglish ? rules.english : .any),
      schema: model.format == .schema ? CheckPrompt.answerSchema(rules.level) : nil,
      outputTokens: min(8192, 512 + texts.reduce(0) { $0 + $1.utf8.count }),
      // The same sentence must not be right now and wrong a moment later.
      temperature: 0)
    let guards = Guards(keep: rules.keep, hasOwnRules: !rules.rules.isEmpty)
    func take(_ entries: [CheckEntry]) {
      for entry in entries where window.asked.contains(entry.number) {
        let place = window.places[entry.number - 1]
        var sentence = sentences[place]
        sentence.text = locals[place].prepared
        let kind = rules.level == .thorough ? entry.kind : .mistake
        guard let corrected = guards.corrected(sentence, entry.corrected, kind: kind) else { continue }
        keep(Verdict(corrected: corrected, kind: kind, reason: entry.reason, age: 0), for: keys[place])
        job.tell(false)
      }
    }
    func read() async throws -> CheckAnswerReader {
      var reader = CheckAnswerReader(model.format, sentences: texts)
      for try await piece in model.answer(prompt) { take(reader.add(piece)) }
      try Task.checkCancellation()
      return reader
    }
    var reader = try await read()
    if reader.isEmpty {
      // Now and then a model stops right after its thinking. At 0 the same question can get the same nothing.
      prompt.temperature = 0.3
      reader = try await read()
    }
    take(try reader.end())
    for number in window.asked {
      let key = keys[window.places[number - 1]]
      if verdicts[key] == nil { keep(Verdict(age: 0), for: key) }
    }
  }

  private func keep(_ verdict: Verdict, for key: Key) {
    var verdict = verdict
    age += 1
    verdict.age = age
    verdicts[key] = verdict
    if verdicts.count > Self.maxVerdicts {
      let oldest = age - Self.maxVerdicts / 2
      verdicts = verdicts.filter { $0.value.age > oldest }
    }
  }

  private static func hasWords(_ sentence: String) -> Bool {
    let links = Fixed.parts(sentence)
    let rest = links.reduce(sentence) { $0.replacing($1, with: " ") }
    var letters = 0
    for character in rest where character.isLetter { letters += Script.isEastAsian(character) ? 2 : 1 }
    return letters >= 3
  }

  // MARK: The device

  /// To find the language takes most of the time of a check in which no sentence is new.
  private func language(of sentence: String) -> String? {
    if let known = languages[sentence] { return known }
    if languages.count >= Self.maxVerdicts { languages = [:] }
    let found = Languages.detect(sentence)
    languages.updateValue(found, forKey: sentence)
    return found
  }

  private func local(_ sentence: Sentence, rules: CheckRules, words: WordList, language: String?) -> Local {
    let prepared = Spelling.applied(words.ownFixes(in: sentence.text), to: sentence.text)
    var sentence = sentence
    let text = sentence.text
    sentence.text = prepared
    let own = prepared.count >= 24 ? self.language(of: prepared) ?? language : language
    guard let own else { return Local(text: text, prepared: prepared, spelled: prepared) }
    let key = Spelled(sentence: prepared, language: own, english: rules.english)
    if spelled[key] == nil {
      if spelled.count >= Self.maxVerdicts { spelled = [:] }
      spelled[key] = Spelling.fixes(prepared, language: own, english: rules.english, list: spelling)
    }
    let fixes = Spelling.filtered(spelled[key] ?? [], in: sentence, keep: rules.keep)
    return Local(text: text, prepared: prepared, spelled: Spelling.applied(fixes, to: prepared))
  }

  private func corrections(_ sentences: [Sentence], _ locals: [Local], _ keys: [Key]) -> [Correction] {
    var seen: [String: Int] = [:]
    return sentences.indices.compactMap { index in
      let local = locals[index]
      let corrected: String
      let kind: Correction.Kind
      var reason = ""
      if let verdict = verdicts[keys[index]] {
        corrected = verdict.corrected ?? local.prepared
        kind = verdict.corrected == nil ? .ownWord : verdict.kind
        reason = verdict.reason
      } else {
        corrected = local.spelled
        kind = local.spelled == local.prepared ? .ownWord : .spelling
      }
      guard corrected != local.text else { return nil }
      var correction = Correction(sentence: sentences[index], corrected: corrected, kind: kind, reason: reason)
      guard !dismissed.contains(correction.id) else { return nil }
      let count = seen[correction.id, default: 0] + 1
      seen[correction.id] = count
      // Two cards of one list need two ids.
      if count > 1 { correction.id += "#\(count)" }
      return correction
    }
  }
}
