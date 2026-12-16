import Foundation
import Testing

@testable import PortatoKit

@Suite struct HostProofTests {
  @Test func identityOfTheDesktop() throws {
    let der = try #require(HostProof.der(pem: Vectors.pem))
    #expect(HostProof.hostId(publicKey: der) == Vectors.hostId)
    #expect(HostProof.fingerprint(Vectors.fingerprintWithColons) == Vectors.fingerprint)
    #expect(
      HostProof.binds(
        hostId: Vectors.hostId, fingerprint: Vectors.fingerprint, pem: Vectors.pem, signature: Vectors.signature))
  }

  @Test func bindingFailsForAnythingElse() {
    let other = String(Vectors.fingerprint.dropLast()) + (Vectors.fingerprint.hasSuffix("0") ? "1" : "0")
    #expect(
      !HostProof.binds(
        hostId: Vectors.hostId, fingerprint: other, pem: Vectors.pem, signature: Vectors.signature))
    #expect(
      !HostProof.binds(
        hostId: String(repeating: "0", count: 32), fingerprint: Vectors.fingerprint, pem: Vectors.pem,
        signature: Vectors.signature))
    #expect(
      !HostProof.binds(
        hostId: Vectors.hostId, fingerprint: Vectors.fingerprint, pem: Vectors.pem, signature: "AAAA"))
    #expect(
      !HostProof.binds(
        hostId: Vectors.hostId, fingerprint: Vectors.fingerprint, pem: "", signature: Vectors.signature))
  }

  @Test func shortCodeAndPinProof() {
    #expect(HostProof.shortCode(hostId: Vectors.hostId, fingerprint: Vectors.fingerprint) == Vectors.shortCode)
    #expect(
      HostProof.pinProof(pin: "042137", hostId: Vectors.hostId, fingerprint: Vectors.fingerprint) == Vectors.pinProof)
  }

  @Test(
    arguments: [
      ("ab12-cd34", "AB12-CD34"), (" AB12CD34\n", "AB12-CD34"), ("ab12cd3", nil), ("ab12cd345", nil),
      ("ab1-2cd34", nil), ("gb12-cd34", nil), ("", nil),
    ] as [(String, String?)])
  func typedShortCode(typed: String, code: String?) { #expect(HostProof.shortCode(typed: typed) == code) }

  @Test(
    arguments: [
      ("042137", "042137"), ("042 137", "042137"), ("42137", nil), ("٠٤٢١٣٧", nil), ("0421377", nil),
    ] as [(String, String?)])
  func typedPin(typed: String, pin: String?) { #expect(HostProof.pin(typed: typed) == pin) }

  @Test func infoMustMatchTheConnection() {
    let info = Vectors.info()
    #expect(HostIdentity(info, leaf: Vectors.fingerprint)?.scopes == [.inference, .control])
    #expect(HostIdentity(info, leaf: String(repeating: "A", count: 64)) == nil)
    #expect(HostIdentity(info, leaf: nil) == nil)
    #expect(HostIdentity(Vectors.info(["pqGroup": "X25519"]), leaf: Vectors.fingerprint) == nil)
    #expect(HostIdentity(Vectors.info(["version": 2]), leaf: Vectors.fingerprint) == nil)
    #expect(HostIdentity(Vectors.info(["shortCode": "AAAA-AAAA"]), leaf: Vectors.fingerprint) == nil)
  }

  @Test func deviceLabels() {
    // From `encodeURIComponent`.
    #expect(DeviceLabel.encoded("Zoë's iPhone 17 (dev)") == "Zo%C3%AB's%20iPhone%2017%20(dev)")
    #expect(DeviceLabel.clean(" My\u{7}\niPhone ") == "MyiPhone")
    #expect(DeviceLabel.clean(String(repeating: "📱", count: 80)).utf16.count == 128)
    #expect(DeviceLabel.clean("\n") == "iPhone")
  }

  @Test func base64url() {
    #expect(Data([0xfb, 0xff, 0xfe]).base64url == "-__-")
    #expect(Data(base64url: "-__-") == Data([0xfb, 0xff, 0xfe]))
    #expect(Data(base64url: "+//+") == nil)
    #expect(Data(base64url: "AA") == Data([0]))
  }
}

extension Vectors {
  static func info(_ changes: [String: JSON] = [:]) -> JSON {
    let info: [String: JSON] = [
      "version": 1, "hostId": .string(hostId), "name": "Büro Mac", "certFingerprint256": .string(fingerprintWithColons),
      "identityPubKeyPem": .string(pem), "certBindingSignature": .string(signature), "shortCode": .string(shortCode),
      "pqGroup": "X25519MLKEM768", "capabilities": ["inference", "control"], "pairingOpen": false,
    ]
    return .object(info.merging(changes) { $1 })
  }
}
