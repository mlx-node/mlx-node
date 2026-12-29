#if DEBUG
  import AppKit
  import Carbon
  import LegatoDesk
  import LegatoKit
  import SwiftUI

  extension Film {
    static var all: [Film] {
      [pillToPanel("pill-to-panel", isUnder: true), pillToPanel("pill-to-panel-up", isUnder: false), reveal, pillRises]
        + panels + [menu("menu", trigger: "Action"), menu("menu-languages", trigger: "Into"), glide] + settings
    }

    // MARK: Menus

    /// The real menu of the panel, with its keys.
    private static func menu(_ name: String, trigger: String) -> Film {
      panel(name, pace: .zero, text: Demo.selection(DeskText.preview.text), until: 500) { stage, _ in
        try stage.take(at: 0)
        let old = Set(NSApp.windows)
        stage.press(trigger)
        let menu = NSApp.windows.first { !old.contains($0) } as? DeskPanel
        guard let menu else { return print("no menu") }
        menu.appearance = stage.appearance
        stage.windows.append(menu)
        for time in [1, 17, 33, 50, 84, 120, 160] {
          menu.pose(at: Double(time) / 1000)
          try await stage.wait(30)
          try stage.take(at: time)
        }
        try await stage.wait(700)
        try stage.take(at: 1000)
        for (index, key) in [kVK_DownArrow, kVK_DownArrow, kVK_End, kVK_DownArrow, kVK_UpArrow].enumerated() {
          stage.type(key)
          try await stage.wait(250)
          try stage.take(at: 1100 + 100 * index)
        }
        stage.type(kVK_Escape)
        if MenuCenter.shared.isOpen { print("Escape did not close the menu") }
        try await stage.wait(400)
        stage.windows.removeLast()
        try stage.take(at: 2000)
      }
    }

    /// The highlight under the pointer, which a window on no screen does not see.
    private static let glide = Film("glide") { stage in
      let glide = Glide()
      let icons = ["speaker.wave.2", "square.on.square", "arrow.clockwise", "plus.forwardslash.minus"]
      let row = GlideArea(radius: 10, glide: glide) {
        HStack(spacing: 0) { ForEach(icons, id: \.self) { PanelIcon($0, icon: $0) {} } }
      }
      stage.show(row.padding(8), Demo.app(pace: .zero), radius: 18)
      try await stage.wait(200)
      try await stage.follow(for: 200) { glide.go(to: icons[0], moves: true) }
      try await stage.follow(for: 350, from: 1000) { glide.go(to: icons[2], moves: true) }
      try await stage.follow(for: 200, from: 2000) { glide.leave() }
    }

    // MARK: Windows

    private static func pillToPanel(_ name: String, isUnder: Bool) -> Film {
      Film(name) { stage in
        let app = Demo.app(pace: .seconds(60))
        let text = Demo.selection()
        let choices = ActionChoice.pill(app.settings, for: text.text)
        let choice = choices[2]
        let places = PillPlaces()
        let pill = DeskPanel(
          takesKeys: false, ground: DeskGround(radius: PillView.radius),
          content: PillView(choices: choices, source: text.app, places: places) { _ in }.desk(app))
        pill.appearance = stage.appearance
        let size = pill.wantedSize
        pill.setFrame(CGRect(origin: CGPoint(x: 330, y: isUnder ? 640 : 330), size: size), display: true)
        try await stage.wait(100)
        stage.windows = [pill]
        try stage.take(at: 0)

        let model = PanelModel.shot(app)
        model.open(.text(text, choice.id))
        let pick = PillPick(choice: choice, choices: choices, frame: pill.frame, label: places.frames[choice.id])
        let (bounds, entrance) = (PanelBounds(), PanelEntrance())
        bounds.edge = isUnder ? .top : .bottom
        let panel = DeskPanel(
          takesKeys: true, ground: DeskGround(radius: PanelView.radius),
          content: PanelView(model: model, bounds: bounds, entrance: entrance) {}.desk(app))
        panel.appearance = stage.appearance
        panel.fixedEdge = bounds.edge
        let height = panel.wantedSize.height
        let frame = CGRect(
          x: pill.frame.minX, y: isUnder ? pill.frame.maxY - height : pill.frame.minY, width: PanelView.width,
          height: height)
        entrance.begin(from: pick)
        panel.begin(to: frame, .grow(from: pick.frame, radius: PillView.radius, step: entrance.go))
        stage.windows = [panel]
        for time in [1, 17, 33, 50, 67, 84, 100, 134, 167, 200, 250, 300, 400, 500] {
          panel.pose(at: Double(time) / 1000)
          try await stage.wait(30)
          try stage.take(at: time)
        }
        panel.settle()
        try await stage.wait(30)
        try stage.take(at: 600)
        model.close()
      }
    }

    private static let reveal = Film("reveal") { stage in
      let app = Demo.app(pace: .seconds(60))
      let model = PanelModel.shot(app)
      model.open(.text(Demo.selection(), nil))
      let panel = DeskPanel(
        takesKeys: true, ground: DeskGround(radius: PanelView.radius),
        content: PanelView(model: model, bounds: PanelBounds()) {}.desk(app))
      panel.appearance = stage.appearance
      let height = panel.wantedSize.height
      panel.begin(
        to: CGRect(x: 330, y: 690 - height, width: PanelView.width, height: height),
        .open(from: CGPoint(x: 340, y: 700)))
      stage.windows = [panel]
      for time in [0, 17, 33, 50, 84, 120, 160] {
        panel.pose(at: Double(time) / 1000)
        try await stage.wait(30)
        try stage.take(at: time)
      }
      panel.settle()
      try stage.take(at: 200)
      model.close()
    }

    private static let pillRises = Film("pill-rises") { stage in
      let app = Demo.app(pace: .zero)
      let pill = DeskPanel(
        takesKeys: false, ground: DeskGround(radius: PillView.radius), content: PillView { _ in }.desk(app))
      pill.appearance = stage.appearance
      pill.begin(to: CGRect(origin: CGPoint(x: 330, y: 500), size: pill.wantedSize), .rise)
      stage.windows = [pill]
      for time in [0, 17, 33, 50, 84, 160] {
        pill.pose(at: Double(time) / 1000)
        try await stage.wait(30)
        try stage.take(at: time)
      }
    }

    // MARK: In the panel

    private static var panels: [Film] {
      let short = Demo.selection(DeskText.preview.text)
      return [
        panel("waiting-to-text", pace: .milliseconds(400), text: short, until: 50) { stage, _ in
          try await stage.follow(for: 900) {}
        },
        panel("first-words", pace: .milliseconds(400), text: short, until: 340) { stage, _ in
          try await stage.follow(for: 340, every: 4) {}
        },
        panel("streaming", pace: .milliseconds(400), text: Demo.selection(), action: "formal", until: 450) {
          stage, _ in
          try await stage.follow(for: 1500, every: 60) {}
        },
        panel("again", pace: .milliseconds(240), text: Demo.selection(), action: "improve", until: 1500) {
          stage, model in
          try await stage.follow(for: 800) { model.again() }
        },
        panel("action", pace: .milliseconds(240), text: Demo.selection(), action: "improve", until: 1500) {
          stage, model in
          try await stage.follow(for: 700) { model.choices.first { $0.id == "shorten" }.map(model.pick) }
        },
        panel("recent", pace: .zero, text: Demo.selection(), action: "improve", until: 500) { stage, model in
          try await stage.follow(for: 500) { model.page = .recent }
          try await stage.wait(300)
          try await stage.follow(for: 500, from: 1000) { model.page = .work }
        },
        panel("copy", pace: .zero, text: Demo.selection(), action: "improve", until: 500) { stage, model in
          try await stage.follow(for: 400) { model.copy() }
        },
        panel("pin", pace: .zero, text: Demo.selection(), action: "improve", until: 500) { stage, model in
          try await stage.follow(for: 350) { model.isPinned = true }
        },
        panel("open-text", pace: .zero, text: Demo.selection(), action: "improve", until: 500) { stage, model in
          try await stage.follow(for: 500) { model.isTextOpen = true }
        },
        panel("swap", pace: .milliseconds(200), text: short, until: 800) { stage, _ in
          try await stage.follow(for: 800) { stage.press("Swap the languages") }
        },
      ]
    }

    /// `until`: milliseconds before the film begins.
    private static func panel(
      _ name: String, pace: Duration, text: DeskText, action: String? = nil, until: Int,
      play: @escaping @MainActor (FilmStage, PanelModel) async throws -> Void
    ) -> Film {
      Film(name) { stage in
        let app = Demo.app(pace: pace)
        let model = PanelModel.shot(app)
        model.open(.text(text, action))
        stage.show(PanelView(model: model, bounds: PanelBounds()) {}, app, radius: PanelView.radius)
        try await stage.wait(until)
        try await play(stage, model)
        model.close()
      }
    }
  }

  extension PanelModel {
    /// Copies nothing.
    static func shot(_ app: DeskModel) -> PanelModel {
      let model = PanelModel(store: app.store, engine: app.engine, pictures: app.desk.pictures, voice: app.desk.voice)
      model.copies = { _ in }
      return model
    }
  }

  extension FilmStage {
    /// Presses a button as VoiceOver does. A window that is on no screen gets no clicks.
    func press(_ label: String) {
      let found = windows.reversed().lazy.compactMap { $0.contentView.flatMap { Self.find(label, in: $0) } }.first
      guard let found else { return print("no button: \(label)") }
      _ = found.perform(NSSelectorFromString("accessibilityPerformPress"))
    }

    /// The elements of SwiftUI have the methods of `NSAccessibility`, and not its type.
    private static func find(_ label: String, in element: NSObject) -> NSObject? {
      if text("accessibilityRole", of: element) == "AXButton", text("accessibilityLabel", of: element) == label {
        return element
      }
      let children = NSSelectorFromString("accessibilityChildren")
      guard element.responds(to: children) else { return nil }
      let all = element.perform(children)?.takeUnretainedValue() as? [NSObject]
      return all?.lazy.compactMap { find(label, in: $0) }.first
    }

    private static func text(_ name: String, of element: NSObject) -> String? {
      let name = NSSelectorFromString(name)
      return element.responds(to: name) ? element.perform(name)?.takeUnretainedValue() as? String : nil
    }

    /// A key for the window that is on top. The monitors of the app see it first.
    func type(_ key: Int, _ letters: String = "", held: NSEvent.ModifierFlags = []) {
      guard let window = windows.last else { return }
      let event = NSEvent.keyEvent(
        with: .keyDown, location: .zero, modifierFlags: held, timestamp: ProcessInfo.processInfo.systemUptime,
        windowNumber: window.windowNumber, context: nil, characters: letters, charactersIgnoringModifiers: letters,
        isARepeat: false, keyCode: UInt16(key))
      if let event { NSApp.sendEvent(event) }
    }
  }
#endif
