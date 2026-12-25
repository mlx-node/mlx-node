import Foundation
import Synchronization
import Testing

@testable import PortatoKit

/// A host with the identity of ``Vectors``. The test sets what it answers.
private final class FakeHost: PairingTransport {
  struct Sent: Sendable {
    var request: HTTPRequest
    var fingerprint: String?
    var json: JSON { request.body.flatMap { try? JSON(data: $0) } ?? .null }
  }
  struct Answers: Sendable {
    var info = FakeHost.info()
    var leaf = Vectors.fingerprint
    var request: (Int, JSON) = (202, ["status": "pending", "expiresAt": 4_102_444_800_000])
    var polls: [(Int, JSON)] = []
    var pair: [(Int, JSON)] = []
  }
  private struct State {
    var answers = Answers()
    var sent: [Sent] = []
    var poll: Latch<Void>?
  }
  private let state = Mutex(State())

  static func info(open: Bool = false, scopes: JSON = ["inference", "control"]) -> JSON {
    [
      "version": 1, "pqGroup": "X25519MLKEM768", "hostId": .string(Vectors.hostId), "name": "Mac",
      "identityPubKeyPem": .string(Vectors.pem), "certBindingSignature": .string(Vectors.signature),
      "certFingerprint256": .string(Vectors.fingerprintWithColons), "shortCode": .string(Vectors.shortCode),
      "capabilities": scopes, "pairingOpen": .bool(open),
    ]
  }

  static func paired(_ changes: [String: JSON] = [:]) -> (Int, JSON) {
    let reply: [String: JSON] = ["deviceToken": "token", "scope": "control", "deviceKind": "mac"]
    return (200, .object((info().object ?? [:]).merging(reply) { $1 }.merging(changes) { $1 }))
  }

  static func refused(_ status: Int, _ words: String, type: String = "pairing_failed") -> (Int, JSON) {
    (status, ["error": ["type": .string(type), "message": .string(words)]])
  }

  init(_ change: (inout Answers) -> Void = { _ in }) { state.withLock { change(&$0.answers) } }

  func sent(_ method: String, _ path: String) -> [Sent] {
    state.withLock { $0.sent.filter { $0.request.method == method && $0.request.path.hasPrefix(path) } }
  }

  func poll(_ answer: (Int, JSON)) {
    state.withLock { state -> Latch<Void>? in
      state.answers.polls.append(answer)
      defer { state.poll = nil }
      return state.poll
    }?.set(.success(()))
  }

  func send(_ request: HTTPRequest, to place: PairingPlace, fingerprint: String?, limit: Duration) async throws
    -> PairingAnswer
  {
    state.withLock { $0.sent.append(Sent(request: request, fingerprint: fingerprint)) }
    var found: (Int, JSON)?
    while found == nil {
      let wait = Latch<Void>()
      found = state.withLock { state in
        switch (request.method, request.path) {
        case ("GET", "/remote/info"): return (200, state.answers.info)
        case ("POST", "/remote/pair/request"): return state.answers.request
        case ("DELETE", _): return (200, ["ok": true])
        case ("POST", "/remote/pair"): return state.answers.pair.removeFirst()
        default:
          if !state.answers.polls.isEmpty { return state.answers.polls.removeFirst() }
          state.poll = wait
          return nil
        }
      }
      if found == nil { try await wait.value() }
    }
    let (status, json) = found ?? (500, .null)
    let leaf = state.withLock { $0.answers.leaf }
    if let fingerprint, fingerprint != leaf { throw DialError.wrongCertificate }
    return PairingAnswer(
      response: HTTPResponse(status: status, headers: [:], body: json.encodedData(), keepsAlive: false), leaf: leaf,
      address: HostAddress(host: "10.0.0.2", port: 18443))
  }
}

@MainActor @Suite struct PairingFlowTests {
  private let vault: HostVault
  private let secrets = MemorySecretStore()
  private let approved: (Int, JSON) = (200, ["status": "approved", "pinExpiresAt": 4_102_444_800_000])

  init() { vault = HostVault(defaults: MemoryDefaults(), secrets: secrets, systemName: "Phone") }

  private func flow(_ host: FakeHost, scope: RemoteScope = .control, kind: String = "mobile") -> PairingFlow {
    PairingFlow(vault: vault, scope: scope, deviceKind: kind, transport: host, clock: ManualClock())
  }

  private func reach(
    _ flow: PairingFlow, _ what: String, _ location: SourceLocation = #_sourceLocation,
    _ test: @escaping @Sendable (PairingFlow.Stage) -> Bool
  ) async throws {
    try await eventually("\(what), not \(flow.stage)", location) { await MainActor.run { test(flow.stage) } }
  }

  private func reachCodes(
    _ flow: PairingFlow, _ problem: PairingProblem?, _ location: SourceLocation = #_sourceLocation
  ) async throws {
    try await reach(flow, "codes with \(String(describing: problem))", location) {
      if case .codes(_, _, problem) = $0 { true } else { false }
    }
  }

  private func fail(
    _ flow: PairingFlow, _ problem: PairingProblem, _ location: SourceLocation = #_sourceLocation
  ) async throws {
    try await reach(flow, "failed with \(problem)", location) { $0 == .failed(problem) }
  }

  @Test func requestApproveAndCodes() async throws {
    let host = FakeHost { $0.pair = [FakeHost.refused(401, "Invalid pairing PIN."), FakeHost.paired()] }
    let flow = flow(host)
    flow.request(address: " 10.0.0.2 ", port: 18443)
    try await reach(flow, "asking") { if case .asking = $0 { true } else { false } }
    flow.submit(verificationCode: Vectors.shortCode, pin: "042137")
    host.poll(approved)
    try await reachCodes(flow, nil)
    #expect(flow.foundCode == nil)

    flow.submit(verificationCode: "0000-0000", pin: "042137")
    try await reachCodes(flow, .wrongVerificationCode)
    flow.submit(verificationCode: Vectors.shortCode, pin: "1234")
    try await reachCodes(flow, .wrongPin)
    #expect(host.sent("POST", "/remote/pair").allSatisfy { $0.json.pinProof.isNull })

    flow.submit(verificationCode: Vectors.shortCode, pin: "999999")
    try await reachCodes(flow, .wrongPin)
    flow.submit(verificationCode: "e1222e5a", pin: "042137")
    try await reach(flow, "paired") { if case .paired = $0 { true } else { false } }

    let secret = try #require(host.sent("POST", "/remote/pair/request").first?.json.requestSecret.string)
    let proofs = host.sent("POST", "/remote/pair").filter { $0.request.path == "/remote/pair" }
    #expect(proofs.count == 2)
    #expect(proofs.last?.json.pinProof.string == Vectors.pinProof)
    #expect(proofs.last?.json.requestSecret.string == secret)
    #expect(proofs.last?.json.pin == .null)
    #expect(proofs.allSatisfy { $0.fingerprint == Vectors.fingerprint })
    let saved = try #require(vault.hosts.first)
    #expect(saved.id == Vectors.hostId && saved.addresses == ["10.0.0.2"])
    #expect(secrets.read(saved.id)?.token == "token")
    flow.cancel()
    #expect(host.sent("DELETE", "/").isEmpty)
  }

  @Test func aFoundHostBringsItsCode() async throws {
    let host = FakeHost {
      $0.polls = [approved]
      $0.pair = [FakeHost.paired()]
    }
    let flow = flow(host)
    flow.request(NearbyHost(id: Vectors.hostId, name: "Mac", deviceKind: "mac", canPair: true))
    try await reachCodes(flow, nil)
    #expect(flow.foundCode == Vectors.shortCode)
    #expect(host.sent("POST", "/remote/pair").allSatisfy { $0.json.pinProof.isNull })
    flow.submit(verificationCode: flow.foundCode ?? "", pin: "042137")
    try await reach(flow, "paired") { if case .paired = $0 { true } else { false } }
    flow.cancel()
    #expect(flow.foundCode == nil)
  }

  @Test func openPairingNeedsNoRequest() async throws {
    let host = FakeHost { $0.info = FakeHost.info(open: true) }
    let flow = flow(host)
    flow.request(address: "10.0.0.2", port: 18443)
    try await reachCodes(flow, nil)
    #expect(host.sent("POST", "/").isEmpty)
  }

  @Test func cancelWithdrawsTheRequest() async throws {
    let host = FakeHost()
    let flow = flow(host)
    flow.request(address: "10.0.0.2", port: 18443)
    try await reach(flow, "asking") { if case .asking = $0 { true } else { false } }
    flow.cancel()
    #expect(flow.stage == .idle)
    try await eventually("a DELETE") { !host.sent("DELETE", "/remote/pair/request").isEmpty }
    let secret = try #require(host.sent("POST", "/remote/pair/request").first?.json.requestSecret.string)
    let header = host.sent("DELETE", "/").first?.request.headers.first { $0.0 == "x-portato-pair-request" }
    #expect(header?.1 == secret)
  }

  @Test func answersOfThePerson() async throws {
    let cases: [((Int, JSON), PairingProblem)] = [
      ((200, ["status": "denied"]), .denied), ((200, ["status": "expired"]), .expired), ((404, nil), .expired),
    ]
    for (answer, problem) in cases {
      let flow = flow(FakeHost { $0.polls = [answer] })
      flow.request(address: "10.0.0.2", port: 18443)
      try await fail(flow, problem)
    }
  }

  @Test func refusedRequests() async throws {
    let cases: [((Int, JSON), PairingProblem)] = [
      (FakeHost.refused(429, "The host declined. Wait a minute."), .coolDown),
      (FakeHost.refused(429, "Too many requests wait."), .busy), 
      (FakeHost.refused(403, "Off", type: "sharing_disabled"), .sharingOff),
      (FakeHost.refused(403, "Engine only", type: "control_disabled"), .engineOnly),
    ]
    for (answer, problem) in cases {
      let flow = flow(FakeHost { $0.request = answer })
      flow.request(address: "10.0.0.2", port: 18443)
      try await fail(flow, problem)
    }
    let flow = flow(FakeHost { $0.info = FakeHost.info(scopes: []) })
    flow.request(address: "10.0.0.2", port: 18443)
    try await fail(flow, .sharingOff)
  }

  @Test func alwaysAsksForFullControl() async throws {
    // A host that shares its engine only still asks its owner for a phone, also with a PIN open for a computer.
    let shares = FakeHost { $0.info = FakeHost.info(open: true, scopes: ["inference"]) }
    let early = flow(shares)
    early.request(address: "10.0.0.2", port: 18443)
    try await reach(early, "asking") { if case .asking = $0 { true } else { false } }
    let asked = try #require(shares.sent("POST", "/remote/pair/request").first?.json)
    #expect(asked.scope.string == "control" && asked.deviceKind.string == "mobile")
    #expect(asked.deviceName.string == "Phone")
    early.cancel()

    // The person at an older host can still approve with Engine only.
    let host = FakeHost { $0.pair = [FakeHost.refused(403, "Requested control scope is not permitted.")] }
    let late = flow(host)
    late.request(address: "10.0.0.2", port: 18443)
    host.poll(approved)
    try await reachCodes(late, nil)
    late.submit(verificationCode: Vectors.shortCode, pin: "042137")
    try await fail(late, .engineOnly)
    #expect(host.sent("POST", "/remote/pair").map(\.json.scope) == ["control", "control"])
    #expect(host.sent("POST", "/remote/pair").map(\.json.deviceKind) == ["mobile", "mobile"])
    try await eventually("the request is withdrawn") { !host.sent("DELETE", "/remote/pair/request").isEmpty }
    #expect(vault.hosts.isEmpty)
  }

  @Test func anotherCertificateStopsAtOnce() async throws {
    let host = FakeHost { $0.leaf = String(repeating: "0", count: 64) }
    let flow = flow(host)
    flow.request(address: "10.0.0.2", port: 18443)
    try await fail(flow, .identityMismatch)
    #expect(host.sent("POST", "/").isEmpty)
    let other = self.flow(FakeHost())
    other.request(NearbyHost(id: String(repeating: "a", count: 32), name: "Mac", deviceKind: nil, canPair: true))
    try await fail(other, .identityMismatch)
  }

  @Test func badRepliesSaveNothing() async throws {
    for change: [String: JSON] in [
      ["hostId": .string(String(repeating: "a", count: 32))], ["certBindingSignature": "AAAA"], ["deviceToken": nil],
      ["scope": "inference"],
    ] {
      let host = FakeHost {
        $0.info = FakeHost.info(open: true)
        $0.pair = [FakeHost.paired(change)]
      }
      let flow = flow(host)
      flow.request(address: "10.0.0.2", port: 18443)
      try await reachCodes(flow, nil)
      flow.submit(verificationCode: Vectors.shortCode, pin: "042137")
      try await reach(flow, "failed") { if case .failed = $0 { true } else { false } }
      #expect(vault.hosts.isEmpty && secrets.read(Vectors.hostId) == nil)
    }
  }

  private func code(scope: String) -> String {
    let payload: JSON = [
      "version": 1, "hostId": .string(Vectors.hostId), "hostName": "Mac", "addresses": ["10.0.0.2", "10.0.0.3"],
      "port": 18443, "certFingerprint256": .string(Vectors.fingerprint), "shortCode": .string(Vectors.shortCode),
      "pin": "042137", "scope": .string(scope), "expiresAt": 4_102_444_800_000,
    ]
    return PairingCode.prefix + payload.encodedData().base64url
  }

  /// The last one is an app on a Mac. "mobile" would let a host that shares its engine only offer it Full control.
  @Test func anAppForTheEngineAsksForNothingElse() async throws {
    let cases: [(JSON, String)] = [
      (["inference"], "mobile"), (["inference", "control"], "mobile"), (["inference", "control"], "mac"),
    ]
    for (shared, kind) in cases {
      let host = FakeHost {
        $0.info = FakeHost.info(scopes: shared)
        $0.polls = [approved]
        $0.pair = [FakeHost.paired(["scope": "inference"])]
      }
      let flow = flow(host, scope: .inference, kind: kind)
      flow.request(address: "10.0.0.2", port: 18443)
      try await reachCodes(flow, nil)
      flow.submit(verificationCode: Vectors.shortCode, pin: "042137")
      try await reach(flow, "paired") { if case .paired = $0 { true } else { false } }
      let sent = host.sent("POST", "/remote/pair")
      #expect(sent.map(\.json.scope) == ["inference", "inference"])
      #expect(sent.map(\.json.deviceKind) == [.string(kind), .string(kind)])
    }
  }

  @Test func theKindFollowsTheSystem() {
    #if os(macOS)
      #expect(PairingFlow.kindOfThisDevice == "mac")
    #else
      #expect(PairingFlow.kindOfThisDevice == "mobile")
    #endif
  }

  @Test func anOpenPinIsEnoughForTheEngine() async throws {
    let host = FakeHost {
      $0.info = FakeHost.info(open: true, scopes: ["inference"])
      $0.pair = [FakeHost.paired(["scope": "inference"])]
    }
    let flow = flow(host, scope: .inference)
    flow.request(address: "10.0.0.2", port: 18443)
    try await reachCodes(flow, nil)
    #expect(host.sent("POST", "/").isEmpty)
    flow.submit(verificationCode: Vectors.shortCode, pin: "042137")
    try await reach(flow, "paired") { if case .paired = $0 { true } else { false } }
  }

  @Test func theEngineIsNeverPairedWithMoreThanItAskedFor() async throws {
    for change: [String: JSON] in [["scope": "control"], ["scope": "inference", "certBindingSignature": "AAAA"]] {
      let host = FakeHost {
        $0.info = FakeHost.info(open: true)
        $0.pair = [FakeHost.paired(change)]
      }
      let flow = flow(host, scope: .inference)
      flow.request(address: "10.0.0.2", port: 18443)
      try await reachCodes(flow, nil)
      flow.submit(verificationCode: Vectors.shortCode, pin: "042137")
      try await reach(flow, "failed") { if case .failed = $0 { true } else { false } }
      #expect(vault.hosts.isEmpty && secrets.read(Vectors.hostId) == nil)
    }
  }

  @Test(arguments: ["inference", "control"]) func anyPairingCodeGivesTheEngine(scope: String) async throws {
    let host = FakeHost { $0.pair = [FakeHost.paired(["scope": "inference"])] }
    let flow = flow(host, scope: .inference)
    flow.pair(code: code(scope: scope))
    try await reach(flow, "paired") { if case .paired = $0 { true } else { false } }
    #expect(host.sent("POST", "/remote/pair").map(\.json.scope) == ["inference"])
  }

  @Test func pairingCode() async throws {
    let host = FakeHost { $0.pair = [FakeHost.paired()] }
    let flow = flow(host)
    flow.pair(code: code(scope: "inference"))
    #expect(flow.stage == .failed(.engineOnly) && host.sent("GET", "/").isEmpty)
    flow.pair(code: code(scope: "control"))
    try await reach(flow, "paired") { if case .paired = $0 { true } else { false } }
    #expect(vault.hosts.first?.addresses == ["10.0.0.2", "10.0.0.3"])
    #expect(host.sent("GET", "/remote/info").first?.fingerprint == Vectors.fingerprint)
    flow.pair(code: "hello")
    #expect(flow.stage == .failed(.badPairingCode))
  }
}
