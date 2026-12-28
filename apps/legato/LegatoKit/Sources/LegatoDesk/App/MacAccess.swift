#if os(macOS)
  import AppKit
  import ApplicationServices

  /// The permissions of the system. Until macOS 27.2 a person allows all apps or none; from 27.3 also single ones.
  @MainActor
  public final class MacAccess: DeskAccess {
    enum Target: Sendable, Equatable { case anyApp, allApps, app(String) }

    /// The calls of the system. A test has its own.
    struct System {
      var hasAppList: Bool
      var isTrusted: @MainActor (Target) -> Bool
      /// Shows the question of the system. It does not wait for the answer.
      var ask: @MainActor (Target) -> Void
      var mayReadScreen: @MainActor () -> Bool
      var askForScreen: @MainActor () -> Bool
      var open: @MainActor (URL) -> Void
      /// The system asks about the screen once for each app and never says that it did, so Legato has to remember it.
      var askedForScreen: @MainActor () -> Bool
      var rememberScreen: @MainActor () -> Void
    }

    private let system: System
    private var askedForControl = false

    public convenience init() { self.init(system: .real) }
    init(system: System) { self.system = system }

    public var hasAppList: Bool { system.hasAppList }

    public var control: ControlAccess {
      guard system.isTrusted(.anyApp) else { return .none }
      return !hasAppList || system.isTrusted(.allApps) ? .allApps : .someApps
    }

    public func mayControl(_ bundleId: String) -> Bool {
      guard hasAppList else { return system.isTrusted(.anyApp) }
      // An app without an id cannot be in the list.
      return system.isTrusted(bundleId.isEmpty ? .allApps : .app(bundleId))
    }

    public func askForControl() {
      // From 27.3 the question for all apps is about "Override System Protections", which Legato does not need. The
      // page has the list. Before, the question comes only once in a while, so the second time the page opens. It never
      // comes to an app that is allowed already.
      if hasAppList || askedForControl || system.isTrusted(.anyApp) {
        open("Privacy_Accessibility")
      } else {
        askedForControl = true
        system.ask(.anyApp)
      }
    }

    public func askForControl(of bundleId: String) {
      guard hasAppList, !bundleId.isEmpty else { return askForControl() }
      system.ask(.app(bundleId))
    }

    public var mayReadScreen: Bool { system.mayReadScreen() }

    public func askForScreen() -> Bool {
      if mayReadScreen { return true }
      if system.askedForScreen() { return false }
      system.rememberScreen()
      _ = system.askForScreen()
      return true
    }

    public func openScreenSettings() { open("Privacy_ScreenCapture") }

    private func open(_ page: String) {
      guard let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?\(page)") else { return }
      system.open(url)
    }
  }

  extension MacAccess.System {
    @MainActor static var real: Self {
      var hasAppList = false
      if #available(macOS 27.3, *) { hasAppList = true }
      let key = "legato.askedForScreen"
      return Self(
        hasAppList: hasAppList, isTrusted: { trust($0, asks: false) }, ask: { _ = trust($0, asks: true) },
        mayReadScreen: { CGPreflightScreenCaptureAccess() }, askForScreen: { CGRequestScreenCaptureAccess() },
        open: { NSWorkspace.shared.open($0) }, askedForScreen: { UserDefaults.standard.bool(forKey: key) },
        rememberScreen: { UserDefaults.standard.set(true, forKey: key) })
    }

    private static func trust(_ target: MacAccess.Target, asks: Bool) -> Bool {
      // The value of `kAXTrustedCheckOptionPrompt`, which Swift does not let through: it is a variable in C.
      var options: [CFString: Any] = ["AXTrustedCheckOptionPrompt" as CFString: asks]
      if #available(macOS 27.3, *) {
        switch target {
        case .anyApp: break
        case .allApps: options[kAXTrustedCheckOptionTargetBundleIdentifier] = kAXTrustedCheckTargetAllApplications
        case .app(let id): options[kAXTrustedCheckOptionTargetBundleIdentifier] = id as CFString
        }
      }
      return AXIsProcessTrustedWithOptions(options as CFDictionary)
    }
  }
#endif
