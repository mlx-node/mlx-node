#if DEBUG
  import AppKit
  import LegatoKit
  import SwiftUI

  extension Film {
    static var settings: [Film] {
      [
        select("select-languages", .languages, "First language"),
        select("select-languages-rtl", .languages, "First language", isRightToLeft: true),
        select("select-compare", .compare, "Add a model"), select("select-pill", .pill, "Second"),
        select("select-apps", .apps, "Add an app"), select("select-new-action", .actions, "New action"),
        select("select-voice", .voice, "Voice for English"), looking, hold, symbols, details,
        Film("page") { stage in
          let app = Demo.app(pace: .zero)
          app.settingsPage = .languages
          stage.settings(app)
          try await stage.wait(400)
          try await stage.follow(for: 450, every: 10) { app.settingsPage = .apps }
        },
        Film("page-steps") { stage in
          let app = Demo.app(pace: .zero)
          stage.window(
            SetupView(portato: PortatoWatch { .ready(by: nil) }, step: .model).safeAreaPadding(.top, 28), app,
            size: SetupWindow.size)
          try await stage.wait(400)
          try await stage.follow(for: 600, every: 10) { stage.press("Continue") }
        },
      ]
    }

    /// The menu of a field, as its window comes and when it is there.
    private static func select(_ name: String, _ page: SettingsPage, _ field: String, isRightToLeft: Bool = false)
      -> Film
    {
      Film(name) { stage in
        let app = Demo.app(pace: .zero) { $0.translateTo = "ja" }
        app.settingsPage = page
        stage.settings(app, isRightToLeft: isRightToLeft)
        try await stage.wait(1500)
        guard let menu = stage.open(field) else { return print("no menu: \(field)") }
        for time in [1, 50] {
          menu.pose(at: Double(time) / 1000)
          try await stage.wait(30)
          try stage.take(at: time)
        }
        menu.settle()
        try await stage.wait(700)
        if menu.contentView != nil { stage.type(kVKDown) }
        try await stage.wait(300)
        try stage.take(at: 1000)
        MenuCenter.shared.close()
        try await stage.wait(200)
      }
    }

    private static let kVKDown = 0x7D

    /// The menu is open before the folders are read, and the other apps come while a row has the highlight.
    private static let looking = Film("select-apps-looking") { stage in
      let app = Demo.app(pace: .zero)
      app.settingsPage = .apps
      stage.settings(app, apps: Demo.slowApps)
      try await stage.wait(500)
      guard let menu = stage.open("Add an app") else { return print("no menu") }
      menu.settle()
      try await stage.wait(300)
      for _ in 0..<2 { stage.type(kVKDown) }
      try await stage.wait(200)
      try stage.take(at: 0)
      try await stage.wait(1400)
      try stage.take(at: 1000)
      MenuCenter.shared.close()
      try await stage.wait(200)
    }

    /// The button of the mouse goes down on a field, stays down on the way to a row, and goes up there.
    private static let hold = Film("select-hold") { stage in
      let app = Demo.app(pace: .zero)
      app.settingsPage = .pill
      stage.settings(app)
      try await stage.wait(1200)
      guard let window = stage.windows.first, let pad = stage.pad(at: 1) else { return print("no pad") }
      let place = window.convertToScreen(pad.convert(pad.bounds, to: nil))
      let start = CGPoint(x: place.midX, y: place.midY)
      let old = Set(NSApp.windows)
      stage.mouse(.leftMouseDown, at: start, to: pad)
      guard let menu = NSApp.windows.first(where: { !old.contains($0) }) as? DeskPanel else { return print("no menu") }
      menu.appearance = stage.appearance
      stage.windows.append(menu)
      menu.settle()
      try await stage.wait(300)
      try stage.take(at: 0)
      for (index, down) in [60, 90, 120].enumerated() {
        stage.mouse(.leftMouseDragged, at: CGPoint(x: start.x, y: place.minY - CGFloat(down)), to: pad)
        try await stage.wait(300)
        try stage.take(at: 100 * (index + 1))
      }
      let before = app.settings.pillPlaces
      stage.mouse(.leftMouseUp, at: CGPoint(x: start.x, y: place.minY - 120), to: pad)
      try await stage.wait(300)
      stage.windows.removeLast()
      try stage.take(at: 1000)
      print("picked by the release:", before, "->", app.settings.pillPlaces, "open:", MenuCenter.shared.isOpen)
      // A click that does not move leaves the menu open.
      stage.mouse(.leftMouseDown, at: start, to: pad)
      stage.mouse(.leftMouseUp, at: start, to: pad)
      print("open after a click:", MenuCenter.shared.isOpen)
      stage.mouse(.leftMouseDown, at: start, to: pad)
      stage.mouse(.leftMouseDragged, at: CGPoint(x: start.x - 300, y: start.y), to: pad)
      stage.mouse(.leftMouseUp, at: CGPoint(x: start.x - 300, y: start.y), to: pad)
      print("open after a release beside it:", MenuCenter.shared.isOpen)
    }

    private static let details = Film("details") { stage in
      let app = Demo.app(pace: .zero)
      stage.settings(app)
      try await stage.wait(500)
      try await stage.follow(for: 500, every: 40) { stage.press("Details of Claude") }
      stage.press("Add a key of OpenAI")
      try await stage.wait(700)
      try stage.take(at: 1000)
    }

    private static let symbols = Film("symbols") { stage in
      let app = Demo.app(pace: .zero)
      app.settingsPage = .actions
      app.draft.open(.standard(.improve))
      stage.settings(app)
      try await stage.wait(500)
      try await stage.follow(for: 500, every: 40) { stage.press("Symbol") }
    }
  }

  extension FilmStage {
    /// A whole window of Legato.
    func window(_ view: some View, _ app: DeskModel, size: CGSize, apps: AppSource = Demo.apps) {
      area = CGRect(origin: CGPoint(x: 300, y: 300), size: CGSize(width: size.width + 120, height: size.height + 60))
      let host = NSHostingView(rootView: view.desk(app).environment(\.apps, apps))
      host.sizingOptions = []
      let window = ShotWindow(
        contentRect: CGRect(origin: CGPoint(x: 330, y: 330), size: size), styleMask: .borderless, backing: .buffered,
        defer: false)
      window.appearance = appearance
      window.contentView = host
      host.layoutSubtreeIfNeeded()
      windows.append(window)
    }

    func settings(_ app: DeskModel, isRightToLeft: Bool = false, apps: AppSource = Demo.apps) {
      window(
        SettingsView(portato: PortatoWatch { .ready(by: nil) }, draft: app.draft).safeAreaPadding(.top, 28)
          .environment(\.layoutDirection, isRightToLeft ? .rightToLeft : .leftToRight),
        app, size: SettingsWindow.size, apps: apps)
    }

    /// Opens the menu of the trigger with this name for VoiceOver.
    func open(_ trigger: String) -> DeskPanel? {
      let old = Set(NSApp.windows)
      press(trigger)
      let menu = NSApp.windows.first { !old.contains($0) } as? DeskPanel
      menu?.appearance = appearance
      if let menu { windows.append(menu) }
      return menu
    }

    /// The view that takes the press, counted from the top.
    func pad(at index: Int) -> MenuPad? {
      func all(_ view: NSView) -> [NSView] { [view] + view.subviews.flatMap(all) }
      let pads = windows.first?.contentView.map(all)?.compactMap { $0 as? MenuPad } ?? []
      let sorted = pads.sorted { $0.convert($0.bounds, to: nil).minY > $1.convert($1.bounds, to: nil).minY }
      return sorted.indices.contains(index) ? sorted[index] : nil
    }

    /// Straight to the view, because AppKit gives no click to a window that is on no screen.
    func mouse(_ type: NSEvent.EventType, at place: CGPoint, to pad: MenuPad) {
      guard let window = pad.window,
        let event = NSEvent.mouseEvent(
          with: type, location: window.convertPoint(fromScreen: place), modifierFlags: [],
          timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber, context: nil,
          eventNumber: 0, clickCount: 1, pressure: 1)
      else { return }
      switch type {
      case .leftMouseDown: pad.mouseDown(with: event)
      case .leftMouseDragged: pad.mouseDragged(with: event)
      default: pad.mouseUp(with: event)
      }
    }
  }
#endif
