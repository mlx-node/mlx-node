import AppKit
import LegatoDesk
import LegatoKit
import SwiftUI

/// The window of the panel, for every way in. Its ``model`` stays when the window closes.
final class PanelController {
  enum Place {
    /// Under a selection, or over it.
    case beside(CGRect)
    /// In the place of the pill.
    case pill(CGRect, selection: CGRect?)
    /// Under the mark in the menu bar.
    case mark(CGRect)
    case pointer
    /// The middle of the screen in front.
    case middle
  }

  let model: PanelModel
  var onClose: () -> Void = {}
  /// It stays when the person clicks elsewhere, and takes the next selection.
  var isPinned: Bool { window != nil && model.isPinned }

  private let app: DeskModel
  private let bounds = PanelBounds()
  private var window: DeskPanel?
  private var monitors: [Any] = []
  private var observers: [any NSObjectProtocol] = []
  private var click: Task<Void, Never>?

  init(app: DeskModel) {
    self.app = app
    model = PanelModel(store: app.store, engine: app.engine, pictures: app.desk.pictures, voice: app.desk.voice)
    model.onReplace = { [weak self] in self?.replace($0, with: $1) }
  }

  /// `takesKeys` false: the person did not ask for the panel, so what they type stays in their app. An open panel that
  /// is pinned stays where it is.
  func show(_ start: PanelStart, at place: Place, takesKeys: Bool = true) {
    if isPinned {
      model.open(start, keeps: true)
      if takesKeys { window?.makeKeyAndOrderFront(nil) } else { window?.orderFrontRegardless() }
      return
    }
    // The mark in the menu bar is on now, and this panel is the reason.
    if case .mark = place { close(tells: false) } else { close() }
    app.engine.warmUp()
    model.open(start)
    open(at: place, takesKeys: takesKeys)
  }

  /// The answer that is there, or the empty field.
  func focus() { window?.makeKeyAndOrderFront(nil) }

  /// The app under the panel gets the keys. A panel that is not pinned closes. False: it had none.
  func giveUpKeys() -> Bool {
    guard let window, window.isKeyWindow else { return false }
    if !model.isPinned {
      close()
    } else {
      window.orderOut(nil)
      window.orderFrontRegardless()
    }
    return true
  }

  func close() { close(tells: true) }

  // MARK: Window

  private func open(at place: Place, takesKeys: Bool) {
    let mouse = CGRect(origin: NSEvent.mouseLocation, size: .zero)
    let anchor: CGRect? =
      switch place {
      case .beside(let frame), .mark(let frame), .pill(let frame, _): frame
      case .pointer: mouse
      case .middle: nil
      }
    guard let area = NSScreen.with(anchor)?.visibleFrame.insetBy(dx: 8, dy: 8) else { return }
    let width = PanelView.width
    let found: PanelPlace =
      switch place {
      case .beside(let frame): .beside(frame, width: width, in: area)
      case .pointer: .beside(mouse, width: width, in: area, gap: 14)
      case .pill(let pill, let selection): .over(pill: pill, selection: selection, width: width, in: area)
      case .mark(let mark): .under(mark: mark, width: width, in: area)
      case .middle: .middle(width: width, in: area)
      }
    (bounds.edge, bounds.most, bounds.isTarget, bounds.hasKeys) = (found.edge, found.most, false, false)
    let view = PanelView(model: model, bounds: bounds) { [weak self] in self?.close() }
    let window = DeskPanel(takesKeys: true, glass: PanelView.radius, content: view.desk(app))
    window.title = "Legato"
    window.fixedEdge = found.edge
    window.isMovableByWindowBackground = true
    window.drops = PanelDrops { [bounds] in bounds.isTarget = $0 } take: { [model] in model.take($0) }
    window.setFrame(found.frame(of: CGSize(width: width, height: window.wantedSize.height)), display: true)
    self.window = window
    let origin = anchor.map { CGPoint(x: $0.midX, y: $0.midY) } ?? CGPoint(x: window.frame.midX, y: window.frame.maxY)
    window.reveal(from: origin)
    listen(to: window)
    if takesKeys { window.makeKey() }
  }

  private func close(tells: Bool) {
    guard let window else { return }
    monitors.forEach(NSEvent.removeMonitor)
    monitors = []
    observers.forEach(NotificationCenter.default.removeObserver)
    observers = []
    click?.cancel()
    click = nil
    self.window = nil
    model.close()
    model.isPinned = false
    // Without a fade when it has the keys: the next ones are for the app under it.
    if window.isKeyWindow { window.orderOut(nil) } else { window.leave() }
    if tells { onClose() }
  }

  private func listen(to window: DeskPanel) {
    let clicks: NSEvent.EventTypeMask = [.leftMouseDown, .rightMouseDown]
    monitors = [
      // The clicks in other apps, and then the ones in other windows of Legato.
      NSEvent.addGlobalMonitorForEvents(matching: clicks) { [weak self] _ in self?.clickedOutside() },
      NSEvent.addLocalMonitorForEvents(matching: clicks) { [weak self, weak window] event in
        if let other = event.window, other !== window, other.level == .normal { self?.clickedOutside() }
        return event
      },
      NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self, weak window] event in
        guard let self, let window, event.window === window, let command = PanelCommand(event) else { return event }
        return run(command, in: window) ? nil : event
      },
    ].compactMap { $0 }
    let center = NotificationCenter.default
    observers = [
      center.addObserver(forName: NSWindow.didMoveNotification, object: window, queue: nil) { [weak self] _ in
        MainActor.assumeIsolated { self?.moved() }
      },
      center.addObserver(forName: NSWindow.didBecomeKeyNotification, object: nil, queue: nil) { [weak self] note in
        let other = (note.object as? NSWindow).map(ObjectIdentifier.init)
        MainActor.assumeIsolated { self?.tookKeys(other) }
      },
      center.addObserver(forName: NSWindow.didResignKeyNotification, object: window, queue: nil) { [bounds] _ in
        MainActor.assumeIsolated { bounds.hasKeys = false }
      },
    ]
  }

  /// The settings opened from here, and the panel would stand over them. Not while Replace hides it: then another
  /// window of Legato can get the keys for a moment.
  private func tookKeys(_ other: ObjectIdentifier?) {
    guard let window else { return }
    if ObjectIdentifier(window) == other { return bounds.hasKeys = true }
    guard window.isVisible, !model.isPinned else { return }
    if NSApp.windows.contains(where: { ObjectIdentifier($0) == other && $0.level == .normal }) { close() }
  }

  /// A press in another app can be the start of a drag to the panel, so it only counts when the button is up again.
  /// Not while Replace hides the panel: it can still have something to say.
  private func clickedOutside() {
    guard window?.isVisible == true, !model.isPinned, click == nil else { return }
    click = Task { [weak self] in
      while NSEvent.pressedMouseButtons != 0, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(20)) }
      guard let self, !Task.isCancelled else { return }
      click = nil
      if let window, !window.frame.contains(NSEvent.mouseLocation), !model.isPinned { close() }
    }
  }

  /// The person dragged it: from there it grows to the side that has room.
  private func moved() {
    guard let window, !window.isFitting, let area = window.screen?.visibleFrame else { return }
    let place = PanelPlace.moved(to: window.frame, in: area)
    window.fixedEdge = place.edge
    (bounds.edge, bounds.most) = (place.edge, place.most)
  }

  // MARK: Keys

  /// False: the key goes on to the text.
  private func run(_ command: PanelCommand, in window: NSWindow) -> Bool {
    let field = window.firstResponder as? NSTextView
    // An input method has the first word: Escape leaves its half typed word.
    if field?.hasMarkedText() == true { return false }
    switch command {
    case .close: close()
    case .copy:
      if let field, field.selectedRange().length > 0 { return false }
      model.copy()
    case .paste:
      if field?.isEditable == true { return false }
      model.take(.general)
    case .replace: model.replace()
    case .again: model.again()
    case .stop: model.stop()
    case .larger: model.resize(by: 1)
    case .smaller: model.resize(by: -1)
    case .normalSize: model.resize(by: nil)
    case .pick(let place):
      guard model.choices.indices.contains(place) else { return true }
      model.pick(model.choices[place])
    }
    return true
  }

  // MARK: Replace

  /// The panel leaves first: a paste goes to the window that has the keys. It comes back when there is something to
  /// say, and without the keys, because the person can be typing in their app again.
  private func replace(_ text: DeskText, with answer: String) {
    guard let window else { return }
    window.orderOut(nil)
    Task {
      let outcome = await app.desk.selection.replace(text, with: answer)
      guard self.window === window else { return }
      if outcome == .replaced, !model.isPinned { return close() }
      model.replaced(text, outcome)
      window.orderFrontRegardless()
    }
  }
}
