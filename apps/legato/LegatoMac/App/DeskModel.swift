import LegatoDesk
import LegatoKit
import PortatoKit
import SwiftUI

/// What Legato can do with the rest of the Mac, behind the protocols of LegatoDesk.
struct DeskParts {
  let selection: any SelectionSource
  let access: any DeskAccess
  let shortcuts: any ShortcutKeys
  let pictures: any PictureText
  let voice: any Voice
}

/// What the whole app shares. Each window gives it to its views (``SwiftUICore/View/desk(_:)``).
@MainActor @Observable
final class DeskModel {
  let store: SettingsStore
  let keys: KeyVault
  let vault: HostVault
  let engine: any WritingEngine
  let desk: DeskParts
  let windows = WindowCenter()
  /// Nil in a build that cannot update itself.
  let updates: Updates?
  /// The action that the person writes in the settings.
  let draft = ActionDraft()

  /// The page of the settings window.
  var settingsPage = SettingsPage.model
  /// The settings wait for new keys, so no shortcut may start something.
  var isRecordingShortcut = false
  /// What is selected in the text of the first run. The system tells Legato nothing about its own windows.
  var ownSelection: DeskText?
  /// Why a shortcut of the settings does not work.
  var shortcutProblems: [ShortcutName: ShortcutProblem] = [:]

  init(
    store: SettingsStore, keys: KeyVault, vault: HostVault, engine: any WritingEngine, desk: DeskParts,
    updates: Updates? = nil
  ) {
    self.store = store
    self.keys = keys
    self.vault = vault
    self.engine = engine
    self.desk = desk
    self.updates = updates
  }

  var settings: WritingSettings {
    get { store.settings }
    set { store.settings = newValue }
  }

  func showSettings(_ page: SettingsPage? = nil) {
    if let page { settingsPage = page }
    windows.show(.settings) { SettingsWindow.make(self) }
  }

  func showSetup() { windows.show(.setup) { SetupWindow.make(self) } }
}

extension View {
  /// What each window gives to its views.
  func desk(_ app: DeskModel) -> some View {
    environment(app).font(.ui(.body)).foregroundStyle(Theme.foreground).tint(Theme.foreground)
  }
}

extension DeskModel {
  /// The app of the person.
  static func live(desk: @MainActor (SettingsStore, KeyVault) -> DeskParts = DeskParts.live) -> DeskModel {
    var (store, keys, vault) = ({ SettingsStore.shared() }, { KeyVault() }, { HostVault.legato() })
    var portato = LocalPortato()
    #if DEBUG
      portato = DebugArguments.localPortato
      if let folder = DebugArguments.settingsFolder {
        (store, keys, vault) = ({ .shared(in: folder) }, { .memory() }, Demo.vault)
      }
    #endif
    let own = store()
    let known = keys()
    let computers = vault()
    return DeskModel(
      store: own, keys: known, vault: computers,
      engine: LiveWritingEngine(settings: own, keys: known, vault: computers, localPortato: portato),
      desk: desk(own, known), updates: .live())
  }
}

extension DeskParts {
  static func live(_ store: SettingsStore, _ keys: KeyVault) -> DeskParts {
    let access = MacAccess()
    return DeskParts(
      selection: MacSelection(access: access), access: access, shortcuts: Hotkeys(), pictures: ScreenText(),
      voice: MacVoice(settings: { store.settings.mac.voice }, natural: NaturalVoice(keys: keys, settings: store)))
  }
}
