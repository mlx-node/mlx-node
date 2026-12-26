import LegatoKit
import Observation

/// The action that a person writes now. Nothing of it counts before Save, and it stays while they look at another page.
@MainActor @Observable
final class ActionDraft {
  var action: WritingAction? {
    didSet { if action == nil { start = nil } }
  }
  /// As it was when the page opened.
  private(set) var start: WritingAction?
  /// The person wants to leave with changes, so the page asks first.
  var asks = false
  /// Closes the window after the answer.
  @ObservationIgnored private var close: (() -> Void)?

  var isChanged: Bool { action != start }

  func open(_ action: WritingAction) {
    start = action
    self.action = action
  }

  /// A template has words in it that are not saved yet. An empty action has nothing to lose.
  func begin(_ action: WritingAction) {
    start = WritingAction(id: action.id, name: "", symbol: action.symbol, instruction: "")
    self.action = action
  }

  /// True: nothing is lost, and the page is closed. `then` runs also later, after the person answered.
  @discardableResult
  func leave(then close: (() -> Void)? = nil) -> Bool {
    guard isChanged else {
      action = nil
      return true
    }
    self.close = close
    asks = true
    return false
  }

  func save(in app: DeskModel) {
    guard let action, action.isWhole else { return }
    app.settings.save(action)
    discard()
  }

  func discard() {
    action = nil
    close?()
    close = nil
  }

  func stay() { close = nil }
}
