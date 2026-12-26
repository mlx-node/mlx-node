import LegatoKit

/// One example of the first run: a text, what is picked for it, and the answer.
enum Show: CaseIterable {
  case translate, explain, improve

  var action: WritingAction.Builtin {
    switch self {
    case .translate: .translate
    case .explain: .explain
    case .improve: .improve
    }
  }

  var name: String { WritingAction.standard(action).shownName }

  /// `isGerman`: the person reads German, so the text to translate is an English one.
  func text(isGerman: Bool) -> String {
    switch self {
    case .translate: isGerman ? Self.english : Self.german
    case .explain: "We will cross that bridge when we come to it."
    case .improve: "Sorry for late answer, I have seen your mail only this morning."
    }
  }

  func answer(isGerman: Bool) -> String {
    switch self {
    case .translate: isGerman ? Self.german : Self.english
    case .explain:
      """
      An idiom. The writer does not want to think about a problem before it is really there. It sounds relaxed, and \
      it ends the topic for now.
      """
    case .improve: "Sorry for the late answer. I only saw your email this morning."
    }
  }

  private static let german = "Nimm einen warmen Mantel mit, auf dem Oberdeck weht ein starker Wind."
  private static let english = "Take a warm coat with you. There is a strong wind on the upper deck."
}

/// Has the answers of ``Show`` and asks nobody.
@MainActor
final class ShowEngine: WritingEngine {
  private let isGerman: Bool
  private let pace: Duration

  init(isGerman: Bool, pace: Duration) { (self.isGerman, self.pace) = (isGerman, pace) }

  var problem: WritingProblem? { nil }
  func problem(of pick: EnginePick?) -> WritingProblem? { nil }
  func source(of pick: EnginePick?, isCheck: Bool) -> AnswerSource? { AnswerSource(provider: .portato) }
  func models(of provider: Provider) async throws -> [ModelInfo] { [] }
  func test(key: String, for provider: Provider) async throws {}
  func warmUp() {}
  func dismiss(_ correction: Correction) {}
  func check(_ text: String) -> AsyncThrowingStream<CheckResult, any Error> { AsyncThrowingStream { $0.finish() } }

  func run(_ action: WritingAction, on text: String, not earlier: [String], with options: RunOptions)
    -> AsyncThrowingStream<String, any Error>
  {
    let show = Show.allCases.first { $0.action == action.builtin } ?? .improve
    let words = show.answer(isGerman: isGerman).split(separator: " ")
    let pace = pace
    return AsyncThrowingStream { sink in
      let work = Task {
        try? await Task.sleep(for: pace * 12)
        for count in words.indices {
          sink.yield(words[...count].joined(separator: " "))
          if pace > .zero { try? await Task.sleep(for: pace) }
        }
        sink.finish()
      }
      sink.onTermination = { _ in work.cancel() }
    }
  }
}

extension DeskModel {
  /// This app for the examples. Its settings are in memory, so what the person set does not change them.
  func show(isGerman: Bool, pace: Duration) -> DeskModel {
    let store = SettingsStore(file: nil)
    store.settings.provider = .portato
    store.settings.hostId = LocalPortato.hostId
    store.settings.translateTo = isGerman ? "de" : "en"
    store.settings.translateBack = isGerman ? "en" : "de"
    return DeskModel(
      store: store, keys: .memory(), vault: vault, engine: ShowEngine(isGerman: isGerman, pace: pace), desk: desk)
  }
}
