import Foundation
import Testing

@testable import PortatoKit

@Suite struct PairingCodeTests {
  private func code(_ changes: [String: JSON] = [:], without: String? = nil) -> PairingCode? {
    var payload: [String: JSON] = [
      "version": 1, "hostId": .string(Vectors.hostId), "hostName": "Mac", "addresses": ["10.0.0.2"], "port": 18443,
      "certFingerprint256": .string(Vectors.fingerprint), "shortCode": .string(Vectors.shortCode), "pin": "042137",
      "scope": "inference", "expiresAt": 4_102_444_800_000,
    ]
    payload.merge(changes) { $1 }
    if let without { payload[without] = nil }
    return PairingCode(PairingCode.prefix + JSON.object(payload).encodedData().base64url)
  }

  @Test func codeOfTheDesktop() throws {
    let code = try #require(PairingCode("  \(Vectors.pairingCode)\n"))
    #expect(code.hostId == Vectors.hostId)
    #expect(code.hostName == "Büro Mac")
    #expect(code.addresses == ["192.168.1.20", "fd00::5"])
    #expect(code.port == 18443)
    #expect(code.fingerprint == Vectors.fingerprint)
    #expect(code.shortCode == Vectors.shortCode)
    #expect(code.pin == "042137")
    #expect(code.scope == .control)
    #expect(code.relay?.url == "https://portato-relay.example.workers.dev")
  }

  @Test func rules() {
    #expect(code() != nil)
    #expect(code(["addresses": []])?.addresses == [])
    for field in ["version", "hostId", "hostName", "addresses", "port", "certFingerprint256", "shortCode", "pin"] {
      #expect(code(without: field) == nil, "\(field)")
    }
    #expect(code(["version": 2]) == nil)
    #expect(code(["port": 0]) == nil)
    #expect(code(["port": 1.5]) == nil)
    #expect(code(["pin": "04213a"]) == nil)
    #expect(code(["scope": "admin"]) == nil)
    #expect(code(["expiresAt": 0]) == nil)
    #expect(code(["shortCode": "ABCD1234"]) == nil)
    #expect(code(["addresses": ["10.0.0.2", 5]]) == nil)
    #expect(code(["addresses": ["10.0 .0.2"]]) == nil)
    #expect(code(["relay": ["url": "https://evil.example", "accessKey": "x"]]) == nil)
    #expect(PairingCode("portato-pair-v1:") == nil)
    #expect(PairingCode("portato-pair-v1:a+b/") == nil)
    #expect(PairingCode(Vectors.hostId) == nil)
  }

  @Test(arguments: [
    ("https://portato-relay.example.workers.dev", true), ("https://portato-relay.example.workers.dev/", true),
    ("https://example.workers.dev", false), ("https://a.b.c.workers.dev", false),
    ("https://a.b.workers.dev.evil.com", false), ("http://a.b.workers.dev", false),
    ("https://a.b.workers.dev:8443", false), ("https://u@a.b.workers.dev", false),
    ("https://a.b.workers.dev/x", false), ("https://a.b.workers.dev?x", false), ("https://-a.b.workers.dev", false),
    ("http://127.0.0.1:9000", true), ("http://10.0.0.1:9000", false),
  ])
  func relayAddresses(url: String, isValid: Bool) { #expect((RelayAddress.origin(url) != nil) == isValid) }

  @Test func pingRelay() {
    let key = String(repeating: "k", count: 43)
    let ping: [String: JSON] = ["ok": true, "hostId": "h", "name": "n", "scope": "control"]
    #expect(HostPing(.object(ping))?.relay == .keep)
    #expect(HostPing(.object(ping.merging(["relay": nil]) { $1 }))?.relay == HostPing.Relay.none)
    #expect(HostPing(.object(ping.merging(["relay": ["url": "x"]]) { $1 }))?.relay == .keep)
    #expect(
      HostPing(.object(ping.merging(["relay": ["url": "https://a.b.workers.dev", "accessKey": .string(key)]]) { $1 }))?
        .relay == .route(RelayRoute(url: "https://a.b.workers.dev", accessKey: key)))
  }

  @Test func bonjourRecords() {
    let record = ["v": "1", "id": Vectors.hostId, "name": "Mac", "hw": "DGX Spark", "cap": "inference", "pair": "0"]
    #expect(
      BonjourHosts.host(record, service: "s")
        == NearbyHost(id: Vectors.hostId, name: "Mac", deviceKind: "dgx-spark", canPair: true))
    #expect(BonjourHosts.host(record.merging(["cap": ""]) { $1 }, service: "s")?.canPair == false)
    #expect(BonjourHosts.host(record.merging(["cap": "", "pair": "1"]) { $1 }, service: "s")?.canPair == true)
    #expect(BonjourHosts.host(record.merging(["v": "2"]) { $1 }, service: "s") == nil)
    #expect(BonjourHosts.host(record.merging(["id": "x"]) { $1 }, service: "s") == nil)
    #expect(BonjourHosts.host(["v": "1", "id": Vectors.hostId], service: "Office")?.name == "Office")
  }
}
