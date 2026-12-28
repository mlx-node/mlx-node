import PortatoKit

enum ComputerKind {
  static func name(_ kind: String?) -> String {
    switch kind {
    case "mac": "Mac"
    case "rtx-spark": "RTX Spark"
    case "dgx-spark": "DGX Spark"
    default: "Computer"
    }
  }
  static func icon(_ kind: String?) -> String { kind == "mac" ? "laptopcomputer" : "desktopcomputer" }
}

extension PairingProblem {
  /// The same code gets the same answer, so "Try again" would do nothing.
  var needsNewCode: Bool { self == .badPairingCode || self == .pairingCodeExpired }

  func title(_ name: String) -> String {
    switch self {
    case .unreachable: "Could not reach \(name)"
    case .sharingOff: "Sharing is off on \(name)"
    case .engineOnly: "\(name) did not give access"
    case .denied: "\(name) declined"
    case .expired: "\(name) did not answer in time"
    case .busy: "\(name) is pairing with another device"
    case .coolDown: "\(name) takes no new request now"
    case .wrongVerificationCode:
      "This code does not match \(name). Do not pair if the code on \(name) is different."
    case .wrongPin: "This PIN is not right. Check the PIN on \(name)."
    case .badPairingCode: "This is not a pairing code"
    case .pairingCodeExpired: "This pairing code expired"
    case .identityMismatch: "This is not the computer you asked for"
    case .refused: "Could not pair"
    }
  }

  func advice(_ name: String) -> String {
    switch self {
    case .unreachable: "Check that both devices are on the same network, and that Portato runs on \(name)."
    case .sharingOff: "On \(name), open Settings › Remote in Portato and turn on sharing."
    case .engineOnly: "Update Portato on \(name), then pair again."
    case .denied: "Nothing was paired. You can send a new request."
    case .expired: "Send a new request, then choose Approve on \(name)."
    case .busy: "Finish or cancel that request on \(name), then try again."
    case .coolDown: "There were too many tries. Wait a minute, then try again."
    case .wrongVerificationCode, .wrongPin: "Send a new request to get a new PIN."
    case .badPairingCode: "Copy it again in Portato on the computer, with Copy pairing code."
    case .pairingCodeExpired: "Copy a new one in Portato on the computer."
    case .identityMismatch: "The device that answered did not prove its identity. Do not pair with it."
    case .refused(let message): message
    }
  }
}
