#if DEBUG
  import Foundation
  import LegatoKit

  /// `-engineURL <url>` sends the requests of the Portato provider to an engine by its address, without a pairing. The
  /// address goes to the app group, because an extension has no launch arguments.
  enum DebugEngine {
    static let address: String? = {
      let arguments = ProcessInfo.processInfo.arguments
      guard let index = arguments.firstIndex(of: "-engineURL"), index + 1 < arguments.count else { return nil }
      return arguments[index + 1]
    }()

    static func set() {
      let shared = UserDefaults(suiteName: LegatoGroup.id)
      if let address { shared?.set(address, forKey: "engineURL") } else { shared?.removeObject(forKey: "engineURL") }
    }
  }
#endif
