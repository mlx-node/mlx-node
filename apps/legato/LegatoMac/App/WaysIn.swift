import AppKit
import LegatoDesk
import LegatoKit

/// Connects the ways into Legato with the pill, the panel and the overlay, as the settings say.
@MainActor
final class WaysIn {
  let app: DeskModel
  private let pill: PillController
  private let panel: PanelController
  private let overlay: ScreenOverlay
  private let copied = CopiedNote()
  private var status: StatusItem?
  private var services: ServicesProvider?
  private var now: (mac: MacSettings, isRecording: Bool)?
  private var isWatching = false
  /// How many texts of other apps are on their way. A second read would come when the panel has the keys, and get less.
  private var reads = 0
  private let picked = LatestWay()
  /// An app has the keys again after this time.
  private static let handBack = Duration.milliseconds(60)

  init(app: DeskModel) {
    self.app = app
    pill = PillController(app: app)
    panel = PanelController(app: app)
    overlay = ScreenOverlay(app: app)
    pill.onPick = { [weak self] in self?.open($0, with: $1) }
    panel.onClose = { [weak self] in self?.status?.panelClosed() }
    panel.model.onReadScreen = { [weak self] in self?.readScreen() }
    panel.model.onReadAgain = { [weak self] in self?.openSelection() }
  }

  /// The mark in the menu bar, the shortcuts, the selections and the Services menu.
  func start() {
    let menu = NSMenu()
    let mark = NSImage(resource: .menuMark).copy() as? NSImage
    mark?.size = NSSize(width: 16, height: 16)
    menu.addItem(.with("Open Legato", image: mark) { [weak self] in self?.open() })
    menu.addItem(
      .with("Read text from the screen", image: .legato("text.viewfinder")) { [weak self] in self?.readScreen() })
    menu.addItem(.separator())
    menu.addItem(.with("Settings…", image: .legato("gearshape")) { [app] in app.showSettings() })
    if let updates = app.updates { menu.addItem(updates.menuItem()) }
    menu.addItem(.separator())
    menu.addItem(withTitle: "Quit Legato", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "")
    status = StatusItem(menu: menu) { [panel] mark in
      if panel.isPinned { panel.focus() } else { panel.show(.empty(), at: .mark(mark)) }
    } close: { [weak self, panel] in
      // A pinned panel stays, and the next click on the mark goes to it again.
      if panel.isPinned { self?.status?.panelClosed() } else { panel.close() }
    }
    services = ServicesProvider { [weak self] in self?.open($0) }
    let (app, panel) = (app, panel.model)
    Task { [weak self] in
      for await (mac, isRecording, isPinned) in Observations({
        (app.settings.mac, app.isRecordingShortcut, panel.isPinned)
      }) {
        self?.follow(mac, isRecording, isPinned)
      }
    }
    Task { [weak self] in
      for await text in Observations({ app.ownSelection }) { self?.offer(own: text) }
    }
  }

  /// The text of the first run has the same pill as a text of another app.
  private func offer(own text: DeskText?) {
    guard let text else { return pill.close() }
    if app.settings.mac.showsPill { showPill(for: text) }
  }

  private func showPill(for text: DeskText) {
    picked.begin()
    pill.offer(text)
  }

  /// The person opened the app by hand.
  func open() {
    if panel.isPinned { return panel.focus() }
    if app.windows.bringForward() { return }
    if !app.settings.mac.finishedSetup { return app.showSetup() }
    panel.show(.empty(), at: byMark)
  }

  /// Under the mark in the menu bar, when the system shows it.
  private var byMark: PanelController.Place { status?.mark.map(PanelController.Place.mark) ?? .middle }

  private func by(_ frame: CGRect?) -> PanelController.Place {
    frame.map(PanelController.Place.beside) ?? .pointer
  }

  // MARK: Settings

  private func follow(_ mac: MacSettings, _ isRecording: Bool, _ isPinned: Bool) {
    let old = now
    now = (mac, isRecording)
    // First, because a watch looks at the app in front at once.
    app.desk.selection.excluded = Set(mac.excludedApps.map(\.id))
    if old?.mac.shortcuts != mac.shortcuts || old?.isRecording != isRecording {
      setShortcuts(isRecording ? Shortcuts(open: nil, screenText: nil) : mac.shortcuts)
    }
    watch(mac.showsPill || isPinned)
    if !mac.showsPill { pill.close() }
    if old?.mac.opensOnDoubleCopy != mac.opensOnDoubleCopy {
      app.desk.selection.onDoubleCopy(mac.opensOnDoubleCopy ? { [weak self] in self?.open($0) } : nil)
    }
  }

  private func setShortcuts(_ shortcuts: Shortcuts) {
    // Both go first: the two can change places.
    for name in ShortcutName.allCases { try? app.desk.shortcuts.set(nil, for: name) {} }
    app.shortcutProblems = [:]
    set(shortcuts.open, for: .open) { [weak self] in self?.openSelection() }
    set(shortcuts.screenText, for: .screenText) { [weak self] in self?.readScreen() }
  }

  private func set(_ keys: KeyShortcut?, for name: ShortcutName, action: @escaping () -> Void) {
    guard let keys else { return }
    do { try app.desk.shortcuts.set(keys, for: name, action: action) } catch { app.shortcutProblems[name] = error }
  }

  /// New selections are for the pill, and for a pinned panel also when the pill is off. Without both, Legato reads no
  /// selection by itself. It only asks an allowed app that comes to the front for its role, so that Chrome makes its
  /// pages readable.
  private func watch(_ isWanted: Bool) {
    guard isWanted != isWatching else { return }
    isWatching = isWanted
    guard isWanted else { return app.desk.selection.stopWatching() }
    app.desk.selection.watch { [weak self, app, panel] text in
      if panel.isPinned {
        panel.show(.text(text, nil), at: .pointer, takesKeys: false)
      } else if app.settings.mac.showsPill {
        self?.showPill(for: text)
      }
    } onEnd: { [pill] in
      pill.close()
    }
  }

  // MARK: Ways

  /// A tap on the pill. The panel comes after the whole text is there, because it takes the keys from the app.
  private func open(_ text: DeskText, with pick: PillPick) {
    reads += 1
    Task {
      await picked.open { () -> PanelStart in
        // The menu of the pill had the keys.
        if pick.label == nil { try? await Task.sleep(for: Self.handBack) }
        do throws(SelectionProblem) {
          return .text(try await app.desk.selection.complete(text), pick.choice.id)
        } catch { return Self.start(after: error) }
      } _: {
        panel.show($0, at: .pill(pick, selection: text.frame))
        pill.handOver()
      }
      reads -= 1
    }
  }

  private static func start(after problem: SelectionProblem) -> PanelStart {
    problem == .nothingSelected ? .empty(problem) : .notice(.selection(problem))
  }

  private func openSelection() {
    guard !overlay.isOpen, reads == 0 else { return }
    reads += 1
    let hadMenu = MenuCenter.shared.isOpen
    pill.close()
    Task {
      defer { reads -= 1 }
      // A copy of the app would go to the panel, or to the menu of the pill, while that has the keys.
      if panel.giveUpKeys() || hadMenu { try? await Task.sleep(for: Self.handBack) }
      do throws(SelectionProblem) {
        let text: DeskText
        if let own = app.ownSelection { text = own } else { text = try await app.desk.selection.read(isAsked: true) }
        panel.show(.text(text, nil), at: by(text.frame))
      } catch { panel.show(Self.start(after: error), at: .pointer) }
    }
  }

  private func readScreen() {
    guard !overlay.isOpen else { return }
    picked.begin()
    pill.close()
    let access = app.desk.access
    guard access.mayReadScreen else {
      // The question of the system comes once, in the middle of the screen. The panel stands beside it.
      _ = access.askForScreen()
      return panel.show(.notice(.picture(.noAccess)), at: byMark)
    }
    if !panel.isPinned { panel.close() }
    overlay.start { [weak self] picture, place in
      self?.take(picture, at: place)
    } failed: { [panel] problem in
      panel.show(.notice(.picture(problem)), at: .pointer)
    }
  }

  private func take(_ picture: CGImage, at place: CGRect) {
    guard app.settings.mac.copiesScreenText else { return panel.show(.picture(picture), at: .beside(place)) }
    let before = NSPasteboard.general.changeCount
    Task {
      do throws(PictureProblem) {
        let text = try await app.desk.pictures.text(in: picture)
        // The person copied something else while the picture was read, and that is newer.
        guard NSPasteboard.general.changeCount == before else {
          return panel.show(.unsent(DeskText(text: text, way: .picture)), at: .beside(place))
        }
        Pasteboard.copy(text)
        copied.show(beside: place, app)
      } catch {
        panel.show(.notice(.picture(error)), at: .beside(place))
      }
    }
  }

  /// A text that another app gave without a permission. When Legato may read that app, the panel knows the place of the
  /// text too, and Replace works.
  func open(_ given: DeskText) {
    picked.begin()
    pill.close()
    guard given.text.count <= DeskLimits.characters else {
      return panel.show(.notice(.selection(.tooLong)), at: .pointer)
    }
    Task {
      let text = await app.desk.selection.place(given)
      panel.show(.text(text, nil), at: by(text.frame))
    }
  }
}
