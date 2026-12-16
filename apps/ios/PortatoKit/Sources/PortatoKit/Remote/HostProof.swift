import CryptoKit
import Foundation

/// What a host proves about itself, with the same texts as `packages/desktop/src/remote/pq-tls.ts`.
enum HostProof {
  static let group = "X25519MLKEM768"

  /// Uppercase hex without separators, or nil unless it is a SHA-256.
  static func fingerprint(_ text: String) -> String? {
    let hex = text.filter { $0 != ":" }
    return isHex(hex, count: 64) ? hex.uppercased() : nil
  }

  static func fingerprint(ofCertificate der: Data) -> String { hex(SHA256.hash(data: der), uppercase: true) }

  /// The DER of a PEM public key.
  static func der(pem: String) -> Data? {
    let lines = pem.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
    guard lines.count > 2, lines.first == "-----BEGIN PUBLIC KEY-----", lines.last == "-----END PUBLIC KEY-----"
    else { return nil }
    return Data(base64Encoded: lines.dropFirst().dropLast().joined())
  }

  static func hostId(publicKey der: Data) -> String {
    String(hex(SHA256.hash(data: der), uppercase: false).prefix(32))
  }

  static func isHostId(_ text: String) -> Bool { isHex(text, count: 32) && text == text.lowercased() }

  /// True when the identity key `pem` is the key of `hostId` and it signed the certificate `fingerprint`.
  static func binds(hostId: String, fingerprint: String, pem: String, signature: String) -> Bool {
    guard let der = der(pem: pem), Self.hostId(publicKey: der) == hostId, let key = identityKey(der),
      let signature = Data(base64url: signature)
    else { return false }
    return key.isValidSignature(signature, for: bindingMessage(hostId: hostId, fingerprint: fingerprint))
  }

  static func bindingMessage(hostId: String, fingerprint: String) -> Data {
    Data("portato-pq-tls-binding-v1|\(hostId)|\(fingerprint)".utf8)
  }

  /// `XXXX-XXXX`. Only the host shows it: the person must read it there.
  static func shortCode(hostId: String, fingerprint: String) -> String {
    let digits = hex(SHA256.hash(data: Data("\(hostId)|\(fingerprint)".utf8)), uppercase: true).prefix(8)
    return "\(digits.prefix(4))-\(digits.suffix(4))"
  }

  /// A typed code as `XXXX-XXXX`, or nil.
  static func shortCode(typed: String) -> String? {
    var digits = typed.trimmingCharacters(in: .whitespacesAndNewlines).uppercased()
    if digits.count == 9, digits.dropFirst(4).first == "-" {
      digits.remove(at: digits.index(digits.startIndex, offsetBy: 4))
    }
    return isHex(digits, count: 8) ? "\(digits.prefix(4))-\(digits.suffix(4))" : nil
  }

  static func pin(typed: String) -> String? {
    let digits = typed.filter { !$0.isWhitespace }
    return digits.utf8.count == 6 && digits.utf8.allSatisfy { (48...57).contains($0) } ? digits : nil
  }

  static func pinProof(pin: String, hostId: String, fingerprint: String) -> String {
    let code = HMAC<SHA256>.authenticationCode(
      for: Data("portato-pair-v1|\(hostId)|\(fingerprint)".utf8), using: SymmetricKey(data: Data(pin.utf8)))
    return Data(code).base64url
  }

  static func randomHex(bytes: Int) -> String {
    var generator = SystemRandomNumberGenerator()
    return hex((0..<bytes).map { _ in UInt8.random(in: .min ... .max, using: &generator) }, uppercase: false)
  }

  static func isHex(_ text: String, count: Int) -> Bool {
    text.utf8.count == count
      && text.utf8.allSatisfy { (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0) }
  }

  /// CryptoKit takes the raw key only, so the fixed head of an ML-DSA-65 SubjectPublicKeyInfo is checked here.
  private static func identityKey(_ der: Data) -> MLDSA65.PublicKey? {
    let head: [UInt8] = [
      0x30, 0x82, 0x07, 0xb2, 0x30, 0x0b, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12, 0x03, 0x82,
      0x07, 0xa1, 0x00,
    ]
    guard der.count == head.count + 1952, der.starts(with: head) else { return nil }
    return try? MLDSA65.PublicKey(rawRepresentation: der.suffix(1952))
  }

  private static func hex(_ bytes: some Sequence<UInt8>, uppercase: Bool) -> String {
    bytes.map { String(format: uppercase ? "%02X" : "%02x", $0) }.joined()
  }
}

extension Data {
  init?(base64url text: String) {
    guard text.utf8.allSatisfy({ $0 != UInt8(ascii: "+") && $0 != UInt8(ascii: "/") && $0 != UInt8(ascii: "=") }) else {
      return nil
    }
    let plain = text.replacing("-", with: "+").replacing("_", with: "/")
    self.init(base64Encoded: plain + String(repeating: "=", count: (4 - plain.utf8.count % 4) % 4))
  }

  var base64url: String {
    base64EncodedString().replacing("+", with: "-").replacing("/", with: "_").replacing("=", with: "")
  }
}
