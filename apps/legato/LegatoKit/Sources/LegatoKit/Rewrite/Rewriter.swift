import Foundation

/// Runs one action on one text.
enum Rewriter {
  static func run(
    _ action: WritingAction, on text: String, not earlier: [String], settings: WritingSettings,
    options: RunOptions = RunOptions(), model: any TextModel, device: [String] = Locale.preferredLanguages
  ) -> AsyncThrowingStream<String, any Error> {
    let prompt = Prompt(
      task: .rewrite, system: RewritePrompt.system(action, settings: settings, device: device),
      user: RewritePrompt.user(
        action, text: text, earlier: earlier, settings: settings, options: options, device: device),
      outputTokens: min(16_000, 1024 + text.utf8.count),
      // The first answer stays close to the text, and a definition has no room for a surprise. After "Try again" the
      // person wants another one.
      temperature: earlier.isEmpty ? action.isForReading ? 0 : 0.3 : nil)
    let cleaner = AnswerCleaner(source: text, keepsQuotes: action.builtin == nil)
    // Seen on a phone: the model said its whole question again, and "Replace" put it into the message.
    let asked = RewritePrompt.task(in: prompt.user)
    let isQuestion = { @Sendable (answer: String) in answer.contains(asked) && !text.contains(asked) }
    return AsyncThrowingStream { sink in
      let task = Task {
        do {
          var clean = ""
          var prompt = prompt
          // Now and then a model stops right after its thinking, without a word. The next try has one.
          for _ in 1...2 where clean.isEmpty {
            var raw = ""
            for try await piece in model.answer(prompt) {
              raw += piece
              let next = cleaner.clean(raw, isOver: false)
              if isQuestion(next) { break }
              if next != clean {
                clean = next
                sink.yield(clean)
              }
            }
            try Task.checkCancellation()
            let last = cleaner.clean(raw, isOver: true)
            if isQuestion(last) {
              clean = ""
              sink.yield("")
            } else {
              if last != clean, !last.isEmpty { sink.yield(last) }
              clean = last
            }
            // At 0 the same question can get the same nothing.
            if prompt.temperature == 0 { prompt.temperature = 0.3 }
          }
          if clean.isEmpty { throw WritingProblem.badAnswer }
          sink.finish()
        } catch {
          sink.finish(throwing: error)
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }
}
