import Foundation

/// A whole pairing code of a host, `portato-pair-v1:` with base64url JSON, under the rules of `parsePairingCode` in
/// `packages/desktop/src/remote/store.ts`.
struct PairingCode: Sendable, Equatable {
  static let prefix = "portato-pair-v1:"

  var hostId: String
  var hostName: String
  var addresses: [String]
  var port: Int
  var fingerprint: String
  var shortCode: String
  var pin: String
  var scope: RemoteScope
  var expiresAt: Date
  var relay: RelayRoute?

  init?(_ text: String) {
    let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard text.hasPrefix(Self.prefix) else { return nil }
    let payload = String(text.dropFirst(Self.prefix.count))
    guard (1...4096).contains(payload.utf8.count), let data = Data(base64url: payload),
      let json = try? JSON(data: data), json.version.int == 1,
      let id = json.hostId.string, Self.isWord(id, max: 128),
      let name = json.hostName.string?.trimmingCharacters(in: .whitespacesAndNewlines),
      (1...256).contains(name.utf16.count), case .array(let entries) = json.addresses, entries.count <= 32,
      let port = json.port.double.flatMap({ Int(exactly: $0) }), (1...65535).contains(port),
      let fingerprint = json.certFingerprint256.string.flatMap(HostProof.fingerprint),
      let code = json.shortCode.string, code.contains("-"), let shortCode = HostProof.shortCode(typed: code),
      let pin = json.pin.string, HostProof.pin(typed: pin) == pin,
      let scope = json.scope.string.flatMap(RemoteScope.init), let expires = json.expiresAt.double, expires > 0
    else { return nil }
    let addresses = entries.compactMap { $0.string?.trimmingCharacters(in: .whitespacesAndNewlines) }
    guard addresses.count == entries.count, addresses.allSatisfy({ Self.isWord($0, max: 255) }) else { return nil }
    if json.object?["relay"] != nil {
      guard let relay = RelayAddress.route(json.relay) else { return nil }
      self.relay = relay
    }
    hostId = id
    hostName = name
    self.addresses = addresses
    self.port = port
    self.fingerprint = fingerprint
    self.shortCode = shortCode
    self.pin = pin
    self.scope = scope
    expiresAt = Date(timeIntervalSince1970: expires / 1000)
  }

  private static func isWord(_ text: String, max: Int) -> Bool {
    (1...max).contains(text.utf16.count)
      && !text.unicodeScalars.contains { $0.value < 0x20 || $0.value == 0x7f || $0.properties.isWhitespace }
  }
}
