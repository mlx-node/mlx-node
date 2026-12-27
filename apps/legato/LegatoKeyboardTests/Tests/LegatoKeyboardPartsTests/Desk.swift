import FakeUIKit
import LegatoKeys
import LegatoKit
import Testing

@testable import LegatoKeyboardParts

/// The keyboard on a page. A wait ends when something is so, and its limit is only for a test that fails.
struct Desk {
  let page: Page
  let model: KeyboardModel

  init(
    _ fields: String..., app: Page.Habit, field: Field = Field(), capitals: Capitalization = .sentences,
    checksWhileTyping: Bool = false, problem: WritingProblem? = nil
  ) {
    let store = SettingsStore(file: nil)
    store.settings.checksWhileTyping = checksWhileTyping
    page = Page(fields, app)
    model = KeyboardModel(document: page, engine: PreviewWritingEngine(problem: problem, pace: .zero), store: store)
    model.appear(field, capitals, asksForQuotes: false, hasFullAccess: true)
    page.onNews = { [weak model] in model?.documentChanged() }
  }

  /// All keys in one moment, so there is no pause between them on a slow machine.
  func type(_ keys: String) {
    for key in keys { key.isNewline ? model.enter() : model.type(String(key)) }
  }

  /// The last key was a second ago.
  func pause() { model.trail.warm(at: .now - .seconds(1)) }

  /// A word that the bar offers for the last letters, when the app has them.
  func word(_ text: String, at place: SourceLocation = #_sourceLocation) async throws -> WordSuggestions.Candidate {
    let find = { model.words.candidates.first { $0.text == text } }
    await wait(at: place) { page.isResting && find() != nil }
    return try #require(find(), sourceLocation: place)
  }

  /// Until the keyboard and the app have nothing more to do.
  func rest(at place: SourceLocation = #_sourceLocation) async {
    var quiet = 0
    await wait(at: place) {
      let isQuiet = page.isResting && !model.document.isBusy && model.proofWork == nil
      quiet = isQuiet ? quiet + 1 : 0
      return quiet > 2
    }
  }
}

func wait(at place: SourceLocation = #_sourceLocation, until condition: () -> Bool) async {
  let end = ContinuousClock.now + .seconds(20)
  repeat {
    try? await Task.sleep(for: .milliseconds(2))
    if condition() { return }
  } while ContinuousClock.now < end
  Issue.record("It did not come", sourceLocation: place)
}

/// VoiceOver runs in `work` and in the tasks that it starts.
func withVoiceOver(_ isOn: Bool, _ work: () async throws -> Void) async rethrows {
  try await UIAccessibility.$isVoiceOverRunning.withValue(isOn, operation: work)
}
