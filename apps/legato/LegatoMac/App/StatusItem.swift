import AppKit

/// The mark in the menu bar. A click opens the panel, a click with the other button has a menu.
@MainActor
final class StatusItem: NSObject {
  private let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
  private let menu: NSMenu
  private let open: (_ mark: CGRect) -> Void
  private let close: () -> Void
  private var isOpen = false
  private var clicks: Any?

  init(menu: NSMenu, open: @escaping (_ mark: CGRect) -> Void, close: @escaping () -> Void) {
    self.menu = menu
    self.open = open
    self.close = close
    super.init()
    item.button?.image = NSImage(resource: .menuMark)
    item.button?.setAccessibilityLabel("Legato")
    if #available(macOS 27.0, *) {
      // Then the item also opens with the keys of the menu bar.
      item.expandedInterfaceDelegate = self
    } else {
      item.button?.target = self
      item.button?.action = #selector(toggle)
      item.button?.sendAction(on: .leftMouseDown)
    }
    clicks = NSEvent.addLocalMonitorForEvents(matching: .rightMouseDown) { [weak self] event in
      guard let self, let button = item.button, event.window === button.window else { return event }
      menu.popUp(positioning: nil, at: CGPoint(x: 0, y: button.bounds.maxY + 6), in: button)
      return nil
    }
  }

  /// The place of the mark on the screen. Nil while the system hides it, for example behind the notch.
  var mark: CGRect? {
    guard let button = item.button, let window = button.window, window.occlusionState.contains(.visible) else {
      return nil
    }
    return window.convertToScreen(button.convert(button.bounds, to: nil))
  }

  /// The panel closed by itself.
  func panelClosed() {
    isOpen = false
    if #available(macOS 27.0, *) { item.expandedInterfaceSession?.cancel() } else { item.button?.highlight(false) }
  }

  @objc private func toggle() {
    if isOpen { return close() }
    begin()
    item.button?.highlight(true)
  }

  private func begin() {
    isOpen = true
    let button = item.button
    open(button?.window?.convertToScreen(button?.convert(button?.bounds ?? .zero, to: nil) ?? .zero) ?? .zero)
  }
}

@available(macOS 27.0, *)
extension StatusItem: NSStatusItemExpandedInterfaceDelegate {
  func statusItem(_ item: NSStatusItem, didBegin session: NSStatusItemExpandedInterfaceSession) { begin() }

  func statusItemDidEndExpandedInterfaceSession(_ item: NSStatusItem, animated: Bool) {
    if isOpen { close() }
  }
}
