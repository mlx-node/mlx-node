import AppKit

/// The menu bar of the app while a window is open. Without it Copy, Paste and Undo have no keys in a text field, also
/// when nobody sees the menus.
enum MainMenu {
  static func make(settings: @escaping () -> Void, updates: Updates?) -> NSMenu {
    let app = NSMenu()
    app.addItem(
      withTitle: "About Legato", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
    if let updates { app.addItem(updates.menuItem()) }
    app.addItem(.separator())
    app.addItem(.with("Settings…", key: ",", action: settings))
    app.addItem(.separator())
    app.addItem(withTitle: "Hide Legato", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
    app.addItem(.separator())
    app.addItem(withTitle: "Quit Legato", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")

    let edit = NSMenu(title: "Edit")
    edit.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
    edit.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
    edit.addItem(.separator())
    edit.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
    edit.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
    edit.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
    edit.addItem(withTitle: "Delete", action: #selector(NSText.delete(_:)), keyEquivalent: "")
    edit.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")

    let window = NSMenu(title: "Window")
    window.addItem(withTitle: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
    window.addItem(withTitle: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")

    let bar = NSMenu()
    for menu in [app, edit, window] {
      let item = NSMenuItem()
      item.submenu = menu
      bar.addItem(item)
    }
    return bar
  }
}

extension NSMenuItem {
  /// An item with its own work.
  static func with(
    _ title: String, image: NSImage? = nil, key: String = "", action: @escaping () -> Void
  ) -> NSMenuItem {
    let work = MenuWork(action)
    let item = NSMenuItem(title: title, action: #selector(MenuWork.run), keyEquivalent: key)
    item.image = image
    item.target = work
    // The target alone is weak.
    item.representedObject = work
    return item
  }
}

private final class MenuWork: NSObject {
  private let action: () -> Void
  init(_ action: @escaping () -> Void) { self.action = action }
  @objc func run() { action() }
}
