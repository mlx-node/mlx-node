import PortatoKit

extension PairingProblem {
  func title(_ name: String) -> String {
    switch self {
    case .unreachable: "Could not reach \(name)"
    case .sharingOff: "Sharing is off on \(name)"
    case .engineOnly: "\(name) gives Engine only access"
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
    case .unreachable: "Check that both devices are on the same network."
    case .sharingOff: "On \(name), open Settings › Remote and turn on sharing."
    case .engineOnly: "This app needs Full control. Choose it on \(name) in Settings › Remote, then pair again."
    case .denied: "Nothing was paired. You can send a new request."
    case .expired: "Send a new request, then choose Approve on \(name)."
    case .busy: "Finish or cancel that request on \(name), then try again."
    case .coolDown: "There were too many tries. Wait a minute, then try again."
    case .wrongVerificationCode, .wrongPin: "Send a new request to get a new PIN."
    case .badPairingCode: "Copy it again on the other device with Copy pairing code."
    case .pairingCodeExpired: "Copy a new one on the other device."
    case .identityMismatch: "The device that answered did not prove its identity. Do not pair with it."
    case .refused(let message): message
    }
  }
}
