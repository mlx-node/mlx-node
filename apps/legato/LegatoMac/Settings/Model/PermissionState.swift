/// How far the person is with a permission of macOS.
enum PermissionState: Equatable {
  case needed
  /// System Settings is open for it.
  case waits
  case allowed

  init(isAllowed: Bool, hasAsked: Bool) { self = isAllowed ? .allowed : hasAsked ? .waits : .needed }

  var words: String {
    switch self {
    case .needed: "Not allowed"
    case .waits: "Waits for you"
    case .allowed: "Allowed"
    }
  }

  var tone: Tone {
    switch self {
    case .needed: .warning
    case .waits: .info
    case .allowed: .success
    }
  }
}
