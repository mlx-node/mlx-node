/// What Legato knows about a newer version of itself.
enum UpdateState: Equatable {
  case none
  /// Sparkle has a window for it, which can stand behind other windows.
  case found(String)
  /// It is on this Mac, and Sparkle installs it when Legato quits.
  case ready(String)

  var menuTitle: String {
    switch self {
    case .none: "Check for Updates…"
    case .found(let version): "Update to Legato \(version)…"
    case .ready(let version): "Restart to Update to \(version)"
    }
  }

  /// The words of the row in the settings.
  var title: String {
    switch self {
    case .none: "Look for a new version"
    case .found(let version): "Legato \(version) is out"
    case .ready(let version): "Legato \(version) is ready"
    }
  }

  var detail: String? {
    switch self {
    case .none, .found: nil
    case .ready: "It is installed when you quit Legato."
    }
  }

  var button: String {
    switch self {
    case .none: "Check now"
    case .found: "Show it"
    case .ready: "Restart now"
    }
  }
}
