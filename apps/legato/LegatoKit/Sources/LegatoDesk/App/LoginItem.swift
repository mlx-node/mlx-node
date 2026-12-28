#if os(macOS)
  import AppKit
  import ServiceManagement

  /// Start at login. The system keeps the answer, and the person can change it in System Settings, so read ``state``
  /// each time that a page shows it.
  @MainActor
  public enum LoginItem {
    public enum State: Sendable, Equatable {
      case off, on
      /// The person switched it off in System Settings, so only they can switch it on, with ``openSettings()``.
      case needsApproval
    }

    public static var state: State { state(of: SMAppService.mainApp.status) }

    static func state(of status: SMAppService.Status) -> State {
      switch status {
      case .enabled: .on
      case .requiresApproval: .needsApproval
      // `notFound` is also the answer for an app that never asked.
      case .notRegistered, .notFound: .off
      @unknown default: .off
      }
    }

    /// Throws when the system refuses, such as for an app without a signature. A person who has to allow it first is
    /// not an error: look at ``state`` after the call.
    public static func set(_ isOn: Bool) throws {
      do {
        if isOn { try SMAppService.mainApp.register() } else { try SMAppService.mainApp.unregister() }
      } catch {
        let now = state
        if isOn ? now != .off : now == .off { return }
        throw error
      }
    }

    public static func openSettings() { SMAppService.openSystemSettingsLoginItems() }

    /// The system started the app at login, so no window belongs on the screen. Only right in
    /// `applicationDidFinishLaunching`.
    public static var startedAtLogin: Bool {
      let event = NSAppleEventManager.shared().currentAppleEvent
      let reason = event?.paramDescriptor(forKeyword: AEKeyword(keyAEPropData))?.enumCodeValue
      return event?.eventID == AEEventID(kAEOpenApplication) && reason == OSType(keyAELaunchedAsLogInItem)
    }
  }
#endif
