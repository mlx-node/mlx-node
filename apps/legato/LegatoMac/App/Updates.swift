import AppKit
import Sparkle

/// New versions of Legato, by way of Sparkle: it looks once a day, downloads a new version, and installs it when the
/// person quits Legato or asks for it.
@Observable
final class Updates: NSObject {
  private(set) var state: UpdateState
  var isAutomatic: Bool { didSet { sparkle?.updater.automaticallyChecksForUpdates = isAutomatic } }

  @ObservationIgnored private var sparkle: SPUStandardUpdaterController?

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

  /// What the button and the menu item do. Sparkle looks for a version, or shows the one that it has.
  func go() { sparkle?.updater.checkForUpdates() }

  func menuItem() -> NSMenuItem {
    let item = NSMenuItem.with(state.menuTitle, image: .legato("arrow.down")) { self.go() }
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
    state = .ready(item.displayVersionString)
    // True would end the daily look and the reminder of Sparkle until Legato quits, which can take weeks.
    return false
  }

  func updater(
    _ updater: SPUUpdater, userDidMake choice: SPUUserUpdateChoice, forUpdate updateItem: SUAppcastItem,
    state: SPUUserUpdateState
  ) {
    let staysReady = choice == .dismiss && state.stage == .installing
    self.state = staysReady ? .ready(updateItem.displayVersionString) : .none
  }

  func updaterDidNotFindUpdate(_ updater: SPUUpdater, error: any Error) { state = .none }

  func updater(_ updater: SPUUpdater, didFinishUpdateCycleFor updateCheck: SPUUpdateCheck, error: (any Error)?) {
    if case .found = state { state = .none }
  }
}

/// For a version that waits, or that Sparkle cannot install by itself, such as when macOS wants a password for the
/// folder. Its window comes without the front, so the menu and the settings lead to it.
extension Updates: SPUStandardUserDriverDelegate {
  var supportsGentleScheduledUpdateReminders: Bool { true }

  func standardUserDriverWillHandleShowingUpdate(
    _ handleShowingUpdate: Bool, forUpdate update: SUAppcastItem, state: SPUUserUpdateState
  ) {
    guard !state.userInitiated else { return }
    let version = update.displayVersionString
    self.state = state.stage == .installing ? .ready(version) : .found(version)
  }
}
