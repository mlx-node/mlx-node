import AppKit
import LegatoDesk
import LegatoKit
import SwiftUI

/// An action that a person picked in the pill, and where the pill stands. The panel grows out of it.
struct PillPick {
  let choice: ActionChoice
  /// All that stand in the pill.
  let choices: [ActionChoice]
  /// The pill on the screen.
  let frame: CGRect
  /// The icon and the name of the choice, from the top of the pill. Nil: it was in the menu.
  let label: CGRect?
}

/// The pill beside a new selection. It never takes the keys.
final class PillController {
  var onPick: (_ text: DeskText, _ pick: PillPick) -> Void = { _, _ in }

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
    MenuCenter.shared.close(of: window)
    window?.leave()
    window = nil
  }

  /// The panel stands in its place now, with the same frame.
  func handOver() {
    window?.orderOut(nil)
    window = nil
  }

  private func show(_ text: DeskText, _ choices: [ActionChoice]) {
    let pointer = NSEvent.mouseLocation
    guard let screen = NSScreen.with(text.frame ?? CGRect(origin: pointer, size: .zero)) else { return }
    let places = PillPlaces()
    let view = PillView(choices: choices, source: text.app, places: places) { [weak self] in
      self?.close()
    } pick: { [weak self] choice in
      guard let self, let window else { return }
      // It stays until the whole text is there, and takes no second click.
      window.ignoresMouseEvents = true
      onPick(text, PillPick(choice: choice, choices: choices, frame: window.frame, label: places.frames[choice.id]))
    }
    let window = DeskPanel(takesKeys: false, ground: DeskGround(radius: PillView.radius), content: view.desk(app))
    window.setAccessibilityLabel("Legato")
    window.come(
      to: PillPlace.frame(
        of: window.wantedSize, selection: text.frame, pointer: pointer, in: screen.visibleFrame.insetBy(dx: 4, dy: 4)),
      .rise)
    self.window = window
  }
}
