import AppKit
import Sparkle

/// New versions of Legato, by way of Sparkle: it looks once a day, downloads a new version, and installs it when the
/// person quits Legato or asks for it.
@Observable
final class Updates: NSObject {
  private(set) var state: UpdateState
  var isAutomatic: Bool { didSet { sparkle?.updater.automaticallyChecksForUpdates = isAutomatic } }

  @ObservationIgnored private var sparkle: SPUStandardUpdaterController?
  @ObservationIgnored private var restart: (() -> Void)?

  init(_ state: UpdateState = .none, isAutomatic: Bool = true) {
    self.state = state
    self.isAutomatic = isAutomatic
  }

  /// Nil in a build without the update key. Only the release script puts it in, so the build of a developer never
  /// replaces itself.
  static func live() -> Updates? {
    guard Bundle.main.object(forInfoDictionaryKey: "SUPublicEDKey") != nil else { return nil }
    let updates = Updates()
    let sparkle = SPUStandardUpdaterController(
      startingUpdater: true, updaterDelegate: updates, userDriverDelegate: updates)
    // Before Sparkle is there, so that the standard of the app does not become a choice of the person.
    updates.isAutomatic = sparkle.updater.automaticallyChecksForUpdates
    updates.sparkle = sparkle
    return updates
  }

  /// What the button and the menu item do: install the version that is ready, else look for one, or show the one found.
  func go() {
    if let restart { restart() } else { sparkle?.updater.checkForUpdates() }
  }

  func menuItem() -> NSMenuItem {
    let item = NSMenuItem.with(state.menuTitle) { self.go() }
    Task {
      for await state in Observations({ self.state }) { item.title = state.menuTitle }
    }
    return item
  }
}

extension Updates: SPUUpdaterDelegate {
  func updater(
    _ updater: SPUUpdater, willInstallUpdateOnQuit item: SUAppcastItem,
    immediateInstallationBlock immediateInstallHandler: @escaping () -> Void
  ) -> Bool {
    (state, restart) = (.ready(item.displayVersionString), immediateInstallHandler)
    return true
  }

  /// Sparkle is done with the version that it found, also because its installer stopped. The next click looks again.
  func updater(_ updater: SPUUpdater, didFinishUpdateCycleFor updateCheck: SPUUpdateCheck, error: (any Error)?) {
    (state, restart) = (.none, nil)
  }
}

/// For a version that Sparkle cannot install by itself, such as when macOS wants a password for the folder. Its window comes
/// without the front, so the menu and the settings lead to it.
extension Updates: SPUStandardUserDriverDelegate {
  var supportsGentleScheduledUpdateReminders: Bool { true }

  func standardUserDriverWillHandleShowingUpdate(
    _ handleShowingUpdate: Bool, forUpdate update: SUAppcastItem, state: SPUUserUpdateState
  ) {
    if !state.userInitiated { self.state = .found(update.displayVersionString) }
  }
}
