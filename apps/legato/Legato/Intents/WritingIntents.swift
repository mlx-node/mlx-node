import AppIntents
import LegatoKit

/// An action of the person, for Shortcuts and Siri.
struct ActionEntity: AppEntity {
  static let typeDisplayRepresentation: TypeDisplayRepresentation = "Action"
  static let defaultQuery = ActionQuery()

  let id: String
  @Property(title: "Name") var name: String
  let symbol: String

  init(_ action: WritingAction) {
    id = action.id
    symbol = action.symbol
    name = action.shownName
  }

  var displayRepresentation: DisplayRepresentation {
    DisplayRepresentation(title: "\(name)", image: .init(systemName: symbol))
  }
}

struct ActionQuery: EntityStringQuery {
  @Dependency private var app: AppModel

  func entities(for ids: [ActionEntity.ID]) async throws -> [ActionEntity] {
    await all { ids.contains($0.id) }
  }

  func entities(matching text: String) async throws -> [ActionEntity] {
    await all { $0.isOffered && $0.name.localizedStandardContains(text) }
  }

  func suggestedEntities() async throws -> [ActionEntity] { await all(\.isOffered) }

  private func all(_ isFitting: @MainActor (WritingAction) -> Bool) async -> [ActionEntity] {
    let app = app
    return await MainActor.run {
      app.store.reload()
      return app.settings.actions.filter(isFitting).map(ActionEntity.init)
    }
  }
}

/// What Siri and Shortcuts say when the model gave no answer.
struct IntentProblem: Error, CustomLocalizedStringResourceConvertible {
  let problem: WritingProblem
  var localizedStringResource: LocalizedStringResource { "\(problem.title). \(problem.advice)" }
}

/// iOS ends an intent after about 30 s, and then the person reads words of the system that help nobody.
@MainActor
private func inTime<Answer: Sendable>(_ work: @escaping @MainActor () async throws -> Answer) async throws -> Answer {
  do {
    return try await withThrowingTaskGroup(of: Answer.self) { group in
      defer { group.cancelAll() }
      group.addTask { try await work() }
      group.addTask {
        try await Task.sleep(for: .seconds(25))
        throw WritingProblem.timeout
      }
      guard let answer = try await group.next() else { throw WritingProblem.timeout }
      return answer
    }
  } catch {
    throw IntentProblem(problem: WritingProblem(error))
  }
}

struct CheckTextIntent: AppIntent {
  static let title: LocalizedStringResource = "Check text"
  static let description = IntentDescription("Fixes the mistakes in a text and gives the new text back.")
  static let supportedModes: IntentModes = .background

  @Parameter(title: "Text", inputOptions: .init(multiline: true)) var text: String
  @Dependency private var app: AppModel

  static var parameterSummary: some ParameterSummary { Summary("Check \(\.$text)") }

  /// The text is the dialog too: a tap in Shortcuts and Siri show nothing else.
  @MainActor
  func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
    app.refresh()
    let (engine, text) = (app.engine, text)
    let corrections = try await inTime {
      var corrections: [Correction] = []
      for try await result in engine.check(text) { corrections = result.corrections }
      return corrections
    }
    let fixed = TextFixes.apply(corrections.flatMap(\.edits), to: text) ?? text
    return .result(value: fixed, dialog: "\(fixed)")
  }
}

struct RewriteTextIntent: AppIntent {
  static let title: LocalizedStringResource = "Rewrite text"
  static let description = IntentDescription("Runs one of your actions on a text and gives the new text back.")
  static let supportedModes: IntentModes = .background

  @Parameter(title: "Action") var action: ActionEntity
  @Parameter(title: "Text", inputOptions: .init(multiline: true)) var text: String
  @Dependency private var app: AppModel

  static var parameterSummary: some ParameterSummary { Summary("Run \(\.$action) on \(\.$text)") }

  @MainActor
  func perform() async throws -> some IntentResult & ReturnsValue<String> & ProvidesDialog {
    app.refresh()
    guard let action = app.settings.actions.first(where: { $0.id == action.id }) else {
      throw AppIntentError.Unrecoverable.entityNotFound
    }
    let (engine, text) = (app.engine, text)
    let answer = try await inTime {
      var answer = ""
      for try await text in engine.run(action, on: text, not: []) { answer = text }
      return answer
    }
    return .result(value: answer, dialog: "\(answer)")
  }
}

struct LegatoShortcuts: AppShortcutsProvider {
  static var appShortcuts: [AppShortcut] {
    AppShortcut(
      intent: CheckTextIntent(),
      phrases: ["Check a text with \(.applicationName)", "Check my text in \(.applicationName)"],
      shortTitle: "Check text", systemImageName: "text.magnifyingglass")
    AppShortcut(
      intent: RewriteTextIntent(),
      phrases: ["Rewrite a text with \(.applicationName)", "\(\.$action) with \(.applicationName)"],
      shortTitle: "Rewrite text", systemImageName: "wand.and.stars")
  }
}
