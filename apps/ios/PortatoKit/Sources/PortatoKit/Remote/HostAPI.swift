import Foundation

/// What `/remote/info` says about a host, after every check of `readRemoteInfo` in the desktop's client.
struct HostIdentity: Sendable, Equatable {
  var id: String
  var name: String
  var fingerprint: String
  var publicKeyPem: String
  var scopes: Set<RemoteScope>
  /// The host shows a PIN now that any device can use.
  var isPairingOpen: Bool

  static let path = "/remote/info"
  static let maxBody = 64 * 1024

  /// `leaf` is the certificate of the connection that the answer came over.
  init?(_ json: JSON, leaf: String?) {
    guard json.version.int == 1, json.pqGroup.string == HostProof.group,
      let proof = Self.proof(json, leaf: leaf), json.capabilities.array.allSatisfy({ $0.string != nil }),
      let isOpen = json.pairingOpen.bool
    else { return nil }
    id = proof.id
    name = proof.name
    fingerprint = proof.fingerprint
    publicKeyPem = proof.pem
    scopes = Set(json.capabilities.array.compactMap { $0.string.flatMap(RemoteScope.init) })
    isPairingOpen = isOpen
  }

  struct Proof {
    var id: String
    var name: String
    var fingerprint: String
    var pem: String
  }

  /// The identity fields that `/remote/info` and the pair reply share, when they prove each other.
  static func proof(_ json: JSON, leaf: String?) -> Proof? {
    guard let id = json.hostId.string, let name = json.name.string, let pem = json.identityPubKeyPem.string,
      let signature = json.certBindingSignature.string, let code = json.shortCode.string,
      let fingerprint = json.certFingerprint256.string.flatMap(HostProof.fingerprint), let leaf, fingerprint == leaf,
      HostProof.binds(hostId: id, fingerprint: fingerprint, pem: pem, signature: signature),
      HostProof.shortCode(typed: code) == HostProof.shortCode(hostId: id, fingerprint: fingerprint)
    else { return nil }
    return Proof(id: id, name: name, fingerprint: fingerprint, pem: pem)
  }
}

/// What `/remote/ping` says to a paired device.
struct HostPing: Sendable, Equatable {
  enum Relay: Sendable, Equatable {
    case keep
    case none
    case route(RelayRoute)
  }
  var hostId: String
  var name: String
  var scope: RemoteScope
  var relay: Relay
  var deviceKind: String?
  /// Whether the host can send pushes to this device. Nil: its Portato is from before pushes.
  var push: Bool?
  /// The host can send the messages of Personal, and its registration has a field for them.
  var tells: Bool
  /// The host builds views from the `ui` fences of answers. Nil: its Portato is from before views.
  var ui: Bool?
  /// When this device asked. The host can have changed since then.
  var askedAt = ContinuousClock.now

  init?(_ json: JSON) {
    guard json.ok.bool == true, let id = json.hostId.string, let name = json.name.string, !name.isEmpty,
      let scope = json.scope.string.flatMap(RemoteScope.init)
    else { return nil }
    hostId = id
    self.name = name
    self.scope = scope
    relay = Self.relay(json)
    deviceKind = json.deviceKind.string
    push = json.push.bool
    tells = json.tells.bool ?? false
    ui = json.ui.bool
  }

  /// No `relay` field, or a bad one, changes nothing. `null` says that the host has none.
  static func relay(_ json: JSON) -> Relay {
    guard let field = json.object?["relay"] else { return .keep }
    if field.isNull { return .none }
    return RelayAddress.route(field).map(Relay.route) ?? .keep
  }
}

/// The headers of a paired device.
struct DeviceCredentials: Sendable {
  var token: String
  /// Asked for each connection: the host takes a new name from any of them.
  var deviceName: @MainActor @Sendable () -> String
  var deviceId: String

  var headers: [(String, String)] {
    get async {
      [
        ("Authorization", "Bearer \(token)"),
        ("x-portato-device-name", DeviceLabel.encoded(await deviceName())),
        ("x-portato-device-host-id", deviceId),
      ]
    }
  }
}

enum DeviceLabel {
  static func isEmpty(_ name: String) -> Bool {
    name.allSatisfy { $0.isWhitespace || $0.isNewline }
  }

  /// A name that the host takes: 1 to 128 UTF-16 units without control characters.
  static func clean(_ name: String) -> String {
    let plain = String(String.UnicodeScalarView(name.unicodeScalars.filter { $0.value >= 0x20 && $0.value != 0x7f }))
      .trimmingCharacters(in: .whitespacesAndNewlines)
    var short = plain
    while short.utf16.count > 128 { short.removeLast() }
    return short.isEmpty ? "iPhone" : short
  }

  /// As `encodeURIComponent` writes it.
  static func encoded(_ name: String) -> String {
    var allowed = CharacterSet()
    allowed.insert(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.!~*'()")
    return name.addingPercentEncoding(withAllowedCharacters: allowed) ?? ""
  }
}

enum DeviceKindLabel {
  /// The kind behind a Bonjour `hw` label.
  static func kind(_ label: String?) -> String {
    switch label {
    case "Mac": "mac"
    case "RTX Spark": "rtx-spark"
    case "DGX Spark": "dgx-spark"
    default: "device"
    }
  }
}
