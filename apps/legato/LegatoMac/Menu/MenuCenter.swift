import AppKit
import SwiftUI

/// The one open menu of the app, in a window of its own: it can be higher than the window of its trigger, and leave it.
@Observable
final class MenuCenter {
  static let shared = MenuCenter()

  /// The trigger of the open menu.
  private(set) var owner: MenuAnchor?
  @ObservationIgnored private var window: DeskPanel?
  @ObservationIgnored private var model: MenuModel?
  @ObservationIgnored private var room = MenuRoom()
  @ObservationIgnored private var keyboard = MenuKeyboard(hasField: false, parentHasKeys: false)
  @ObservationIgnored private var monitors: [Any] = []
  @ObservationIgnored private var observers: [any NSObjectProtocol] = []
  /// The time of the click that closed a menu.
  @ObservationIgnored private var closingClick: TimeInterval?

  var isOpen: Bool { owner != nil }

  /// The click is for the menu alone, and not for the window under it: "outside" of the menu is not "outside" of that.
  func owns(_ event: NSEvent) -> Bool { isOpen || closingClick == event.timestamp }

  /// `search`: the words in the empty search field, for many rows. `looking`: more rows are on their way, and this line
  /// says so until ``add(_:to:)``.
  func open(
    _ title: String, _ groups: [MenuGroup], search: String?, looking: String? = nil, from anchor: MenuAnchor,
    isByKey: Bool
  ) {
    close()
    guard let parent = anchor.view?.window, let trigger = anchor.frame else { return }
    let model = MenuModel(title: title, groups: groups, prompt: search, looking: looking)
    if isByKey { model.highlightFirst() }
    let keyboard = MenuKeyboard(hasField: model.prompt != nil, parentHasKeys: parent.isKeyWindow)
    let room = MenuRoom(most: anchor.most)
    let list = MenuList(model: model, least: max(180, trigger.width), room: room) { [weak self] row in
      self?.pick(row)
    }
    let ground = MenuGround(model: model) { [weak self] in self?.pick($0) }
    let window = DeskPanel(
      takesKeys: keyboard.isTaken, ground: ground,
      content: list.font(.ui(.body)).foregroundStyle(Theme.foreground).tint(Theme.foreground)
        .environment(\.layoutDirection, anchor.isRightToLeft ? .rightToLeft : .leftToRight))
    window.setAccessibilityLabel(title)
    (owner, self.window, self.model, self.room, self.keyboard) = (anchor, window, model, room, keyboard)
    guard let place = place() else { return close() }
    window.fixedEdge = place.edge
    window.setFrame(place.frame, display: true)
    window.alphaValue = 0
    parent.addChildWindow(window, ordered: .above)
    window.come(
      to: place.frame,
      .open(
        from: CGPoint(
          x: anchor.isFromRight ? trigger.maxX : trigger.minX, y: place.edge == .top ? trigger.minY : trigger.maxY)))
    listen(to: window, of: parent)
    if keyboard.isTaken { window.makeKey() }
    ground.tellOpened()
  }

  /// The rows that the menu of `anchor` waited for.
  func add(_ groups: [MenuGroup], to anchor: MenuAnchor) { if owner === anchor { model?.add(groups) } }

  /// `givesBack` false: the window of the trigger goes too, or another one has the keys already.
  func close(givesBack: Bool = true) {
    guard let window else { return }
    monitors.forEach(NSEvent.removeMonitor)
    observers.forEach(NotificationCenter.default.removeObserver)
    (monitors, observers) = ([], [])
    let parent = window.parent
    (owner, self.window, model) = (nil, nil, nil)
    parent?.removeChildWindow(window)
    if givesBack, window.isKeyWindow, keyboard.goesBackToParent { parent?.makeKey() }
    // Without a fade when it still has the keys: the next ones are for the app under it.
    if window.isKeyWindow { window.orderOut(nil) } else { window.leave(goesBack: true) }
  }

  /// Its trigger is in `window`, which goes away.
  func close(of window: NSWindow?) { if let window, owner?.view?.window === window { close(givesBack: false) } }

  private func pick(_ row: MenuRow) {
    close()
    row.pick()
  }

  /// Beside its trigger, as high as the screen lets it be.
  private func place() -> MenuPlace? {
    guard let owner, let window, let trigger = owner.frame,
      let area = NSScreen.with(trigger)?.visibleFrame.insetBy(dx: 8, dy: 8)
    else { return nil }
    let place = MenuPlace.beside(trigger, size: window.wantedSize, in: area, isFromRight: owner.isFromRight)
    room.most = min(owner.most, place.most(in: area))
    return place
  }

  // MARK: Press, drag and release

  /// The person holds the button of the mouse down and goes to a row.
  func drag(to point: CGPoint) { model?.point(at: row(at: point)?.id) }

  /// The button is up. On a row that is the pick, and beside the menu its end. On the trigger the menu stays.
  func drop(at point: CGPoint) {
    if let row = row(at: point) { return pick(row) }
    if window?.frame.contains(point) == false, owner?.frame?.contains(point) == false { close() }
  }

  private func row(at point: CGPoint) -> MenuRow? {
    guard let frame = window?.frame, frame.contains(point) else { return nil }
    return model?.row(at: CGPoint(x: point.x - frame.minX, y: frame.maxY - point.y))
  }

  // MARK: Events

  private func listen(to window: DeskPanel, of parent: NSWindow) {
    let clicks: NSEvent.EventTypeMask = [.leftMouseDown, .rightMouseDown, .otherMouseDown]
    monitors = [
      NSEvent.addGlobalMonitorForEvents(matching: clicks) { [weak self] event in
        self?.closingClick = event.timestamp
        self?.close()
      },
      NSEvent.addLocalMonitorForEvents(matching: clicks.union([.scrollWheel, .keyDown])) { [weak self] event in
        guard let self, isOpen else { return event }
        if event.type == .keyDown { return keyboard.hears(name(event.window)) && take(event) ? nil : event }
        if event.window === self.window { return event }
        // Fingers that only rest on the trackpad also send events.
        if event.type == .scrollWheel, abs(event.scrollingDeltaX) + abs(event.scrollingDeltaY) < 1 { return event }
        // The click on the trigger only closes it. With the event the trigger would open it again.
        let isOnTrigger = event.type != .scrollWheel && owner?.frame?.contains(NSEvent.mouseLocation) == true
        closingClick = event.timestamp
        close()
        return isOnTrigger ? nil : event
      },
    ].compactMap { $0 }
    let center = NotificationCenter.default
    let end: (Notification.Name, AnyObject) -> any NSObjectProtocol = { [weak self] name, object in
      center.addObserver(forName: name, object: object, queue: nil) { _ in
        MainActor.assumeIsolated { self?.close(givesBack: false) }
      }
    }
    let follow: (Notification.Name) -> any NSObjectProtocol = { [weak self] name in
      center.addObserver(forName: name, object: parent, queue: nil) { _ in
        MainActor.assumeIsolated { self?.follow() }
      }
    }
    let look: (Notification.Name) -> any NSObjectProtocol = { [weak self] name in
      center.addObserver(forName: name, object: nil, queue: nil) { _ in
        // One window loses the keys before the next one has them.
        Task { @MainActor in self?.keysMoved() }
      }
    }
    observers = [
      end(NSApplication.didResignActiveNotification, NSApp), end(NSWindow.willCloseNotification, parent),
      follow(NSWindow.didMoveNotification), follow(NSWindow.didResizeNotification),
      look(NSWindow.didBecomeKeyNotification), look(NSWindow.didResignKeyNotification),
    ]
  }

  private func name(_ window: NSWindow?) -> MenuKeyboard.Window {
    #if DEBUG
      // The windows of a film are never on the screen, so its events have no window.
      if DeskPanel.staysHidden { return keyboard.isTaken ? .menu : .parent }
    #endif
    guard let window else { return .other }
    return window === self.window ? .menu : window === self.window?.parent ? .parent : .other
  }

  private func keysMoved() {
    guard let window else { return }
    switch keyboard.moved(to: NSApp.keyWindow.map(name)) {
    case .stays: break
    case .takesAgain: window.makeKey()
    case .ends: close(givesBack: false)
    }
  }

  /// The panel grew while the menu is open, and its trigger went up.
  private func follow() {
    if let window, let place = place() { window.stand(at: place.frame) }
  }

  /// False: the key is for the window under it, or for the search field.
  private func take(_ event: NSEvent) -> Bool {
    guard let window, let model else { return false }
    let field = window.firstResponder as? NSTextView
    // An input method has the first word: Escape leaves its half typed word.
    if field?.hasMarkedText() == true { return false }
    // Also ⌘W, ⌘Q and ⌘H: the menu bar shows the app under the panel, so they must not end or hide Legato.
    if PanelCommand(event) == .close {
      close()
      return true
    }
    guard let key = MenuKey(event) else {
      // The controls under the menu get no key. The panel gets its own ones, such as ⌘1, when it has the keys.
      return field == nil && (keyboard.isTaken || event.modifierFlags.isDisjoint(with: [.command, .option, .control]))
    }
    switch key {
    case .up: model.move(by: -1)
    case .down: model.move(by: 1)
    case .top, .bottom:
      if field != nil, !model.query.isEmpty { return false }
      model.moveToEnd(key == .top ? .top : .bottom)
    case .pick:
      if field != nil, event.characters == " " { return false }
      if let row = model.row { pick(row) }
    case .close: close()
    case .tab: break
    case .letters(let letters):
      if field != nil { return false }
      model.find(letters, at: event.timestamp)
    }
    return true
  }
}
