import AppKit
import LegatoDesk
import LegatoKit
import SwiftUI

/// The pill beside a new selection. It never takes the keys.
final class PillController {
  /// The person picked an action. The frame is the one of the pill.
  var onPick: (_ text: DeskText, _ choice: ActionChoice.ID, _ pill: CGRect) -> Void = { _, _, _ in }

  private let app: DeskModel
  private var window: DeskPanel?
  private var wait: Task<Void, Never>?

  init(app: DeskModel) { self.app = app }

  /// Shows the pill for `text` after the delay of the settings.
  func offer(_ text: DeskText) {
    close()
    let choices = ActionChoice.pill(app.settings, for: text.text)
    guard !choices.isEmpty else { return }
    let pause = app.settings.mac.pillDelay
    wait = Task { [weak self] in
      if pause > 0 { try? await Task.sleep(for: .seconds(pause)) }
      if !Task.isCancelled { self?.show(text, choices) }
    }
  }

  func close() {
    wait?.cancel()
    wait = nil
    window?.leave()
    window = nil
  }

  private func show(_ text: DeskText, _ choices: [ActionChoice]) {
    let pointer = NSEvent.mouseLocation
    guard let screen = NSScreen.with(text.frame ?? CGRect(origin: pointer, size: .zero)) else { return }
    let view = PillView(choices: choices, source: text.app) { [weak self] in
      self?.close()
    } pick: { [weak self] choice in
      guard let self, let place = window?.frame else { return }
      close()
      onPick(text, choice.id, place)
    }
    let window = DeskPanel(takesKeys: false, glass: PillView.radius, content: view.desk(app))
    window.setAccessibilityLabel("Legato")
    window.rise(
      to: PillPlace.frame(
        of: window.wantedSize, selection: text.frame, pointer: pointer, in: screen.visibleFrame.insetBy(dx: 4, dy: 4)))
    self.window = window
  }
}
