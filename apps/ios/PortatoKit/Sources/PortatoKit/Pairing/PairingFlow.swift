import Foundation
import Observation

/// A host that Bonjour found on this network.
public struct NearbyHost: Sendable, Equatable, Identifiable {
  public var id: String
  public var name: String
  public var deviceKind: String?
  /// The host takes a request to pair, or it shows a PIN now.
  public var canPair: Bool

  public init(id: String, name: String, deviceKind: String?, canPair: Bool) {
    self.id = id
    self.name = name
    self.deviceKind = deviceKind
    self.canPair = canPair
  }
}

public enum PairingProblem: Error, Sendable, Equatable {
  case unreachable
  case sharingOff
  /// The host, its PIN or its pairing code gives the engine only.
  case engineOnly
  case denied
  case expired
  case busy
  case coolDown
  case wrongVerificationCode
  case wrongPin
  case badPairingCode
  case pairingCodeExpired
  /// The host did not prove its identity.
  case identityMismatch
  case refused(String)
}

/// Pairs this device with one host. The checks and their order are those of the client in
/// `packages/desktop/src/remote/manager.ts`: nothing made from the PIN leaves before the person checked the
/// verification code (typed it, or compared ``foundCode``), and it goes only over a connection pinned to the
/// certificate of that code.
///
/// The Portato app always asks for ``RemoteScope/control``. Engine only lends a computer's models to the agent of
/// another computer, and a phone has no agent. So the app says that it is a mobile device, and a host that shares its
/// engine only still asks its owner. An app that needs the models and nothing else asks for ``RemoteScope/inference``:
/// it never gets more than that, also from a PIN or a code that gives Full control. On a Mac it says that it is a
/// computer: "mobile" is what opens Full control on a host that shares its engine only.
@MainActor @Observable
public final class PairingFlow {
  public enum Stage: Sendable, Equatable {
    case idle
    /// Reads the host's identity.
    case reaching(name: String)
    /// Waits for Approve on the host.
    case asking(name: String, until: Date)
    /// The host shows a verification code and a PIN. `problem` is why the last try failed.
    case codes(name: String, until: Date?, problem: PairingProblem?)
    case checking(name: String)
    case paired(SavedHost)
    case failed(PairingProblem)
  }
  public private(set) var stage: Stage = .idle
  /// The verification code of a host from the Nearby list, made from the certificate that answered. A fake host gets
  /// its own code here, so the person must compare it with the code on the computer before the PIN goes out.
  public private(set) var foundCode: String?

  private struct Session {
    var identity: HostIdentity
    var place: PairingPlace
    var address: HostAddress?
    /// Names our request on the host. Nil when the host showed its PIN without one.
    var secret: String?
    /// The host ended the request while a try was under way.
    var isOver = false
  }

  /// `deviceKind` in both requests. A host knows only the word for a phone or a tablet: every other one is a computer.
  static var kindOfThisDevice: String {
    #if os(macOS)
      "mac"
    #else
      "mobile"
    #endif
  }

  private static let requestPath = "/remote/pair/request"
  private static let answerLimit = Duration.seconds(5)
  private static let pollSeconds = 25
  private static let maxPollFailures = 3

  @ObservationIgnored private let vault: HostVault
  @ObservationIgnored private let scope: RemoteScope
  @ObservationIgnored private let deviceKind: JSON
  @ObservationIgnored private let transport: any PairingTransport
  @ObservationIgnored private let clock: any Clock<Duration>
  @ObservationIgnored private var session: Session?
  @ObservationIgnored private var work: Task<Void, Never>?
  @ObservationIgnored private var attempt: Task<Void, Never>?

  public convenience init(vault: HostVault, scope: RemoteScope = .control) {
    self.init(vault: vault, scope: scope, transport: NetworkPairingTransport())
  }

  init(
    vault: HostVault, scope: RemoteScope = .control, deviceKind: String = PairingFlow.kindOfThisDevice,
    transport: any PairingTransport, clock: any Clock<Duration> = ContinuousClock()
  ) {
    self.vault = vault
    self.scope = scope
    self.deviceKind = .string(deviceKind)
    self.transport = transport
    self.clock = clock
  }

  // MARK: Request

  public func request(_ host: NearbyHost) {
    begin(.reaching(name: host.name)) { flow in try await flow.ask(.service(host.id), expectedId: host.id) }
  }

  public func request(address: String, port: Int) {
    let host = HostAddress(host: address.trimmingCharacters(in: .whitespacesAndNewlines), port: port)
    begin(.reaching(name: host.host)) { flow in try await flow.ask(.address(host), expectedId: nil) }
  }

  public func cancel() {
    work?.cancel()
    attempt?.cancel()
    work = nil
    attempt = nil
    if let session, session.secret != nil, !session.isOver { withdraw(session) }
    session = nil
    foundCode = nil
    stage = .idle
  }

  private func begin(_ first: Stage, _ job: @escaping @MainActor (PairingFlow) async throws -> Void) {
    cancel()
    stage = first
    work = Task { [weak self] in
      guard let self else { return }
      do {
        try await job(self)
      } catch {
        if !Task.isCancelled { fail(Self.problem(error)) }
      }
    }
  }

  private func fail(_ problem: PairingProblem) {
    work?.cancel()
    attempt?.cancel()
    // The host still shows the PIN, and it takes no second request from this device while it does.
    if problem == .engineOnly, let session, !session.isOver { withdraw(session) }
    session = nil
    stage = .failed(problem)
  }

  private static func problem(_ error: any Error) -> PairingProblem {
    switch error {
    case let problem as PairingProblem: problem
    case DialError.wrongCertificate: .identityMismatch
    case let failure as LinkFailure: failure.problem == .identityChanged ? .identityMismatch : .unreachable
    default: .unreachable
    }
  }

  private func ask(_ place: PairingPlace, expectedId: String?) async throws {
    var session = try await identify(place, expectedId: expectedId, fingerprint: nil)
    try Task.checkCancellation()
    let identity = session.identity
    if identity.scopes.isEmpty { throw PairingProblem.sharingOff }
    if expectedId != nil { foundCode = HostProof.shortCode(hostId: identity.id, fingerprint: identity.fingerprint) }
    // A PIN that is open while the host shares its engine only gives no Full control.
    if identity.isPairingOpen, identity.scopes.contains(scope) {
      self.session = session
      stage = .codes(name: identity.name, until: nil, problem: nil)
      return
    }
    session.secret = HostProof.randomHex(bytes: 16)
    // Kept before the request goes out, so a cancel withdraws one that the host may have.
    self.session = session
    let answer = try await send(
      "POST", Self.requestPath, session,
      body: [
        "requestSecret": JSON.string(session.secret ?? ""), "deviceName": .string(vault.deviceName),
        "deviceHostId": .string(vault.deviceId), "deviceKind": deviceKind,
        "scope": .string(scope.rawValue),
      ])
    try Task.checkCancellation()
    switch answer.status {
    case 202:
      stage = .asking(name: identity.name, until: answer.json.expiresAt.date ?? .now.addingTimeInterval(60))
      try await follow(session)
    case 404, 405:
      // This host takes no requests: its owner opens a PIN by hand.
      self.session?.secret = nil
      stage = .codes(name: identity.name, until: nil, problem: nil)
    case 403: throw forbidden(answer.json)
    case 409: throw PairingProblem.expired
    case 429:
      let words = answer.json.error.message.string ?? ""
      throw words.contains("declined") || words.contains("too often") ? PairingProblem.coolDown : .busy
    default: throw PairingProblem.refused("The host did not accept the request.")
    }
  }

  /// Reads who answers at `place` and checks every proof.
  private func identify(_ place: PairingPlace, expectedId: String?, fingerprint: String?) async throws -> Session {
    let answer = try await transport.send(
      HTTPRequest(method: "GET", path: HostIdentity.path), to: place, fingerprint: fingerprint, limit: Self.answerLimit)
    guard answer.response.isOK, let identity = HostIdentity(answer.response.json, leaf: answer.leaf),
      expectedId == nil || expectedId == identity.id
    else { throw PairingProblem.identityMismatch }
    // Later requests go to the same device, not to whoever answers for the service next.
    var known = place
    if case .service = place, let address = answer.address, !address.isScoped { known = .address(address) }
    return Session(identity: identity, place: known, address: answer.address)
  }

  /// Waits for what the person at the host does.
  private func follow(_ session: Session) async throws {
    var known = "pending"
    var failures = 0
    while !Task.isCancelled {
      let answer: HTTPResponse
      do {
        answer = try await send(
          "GET", "\(Self.requestPath)?wait=\(Self.pollSeconds)&status=\(known)", session,
          limit: .seconds(Self.pollSeconds + 10))
      } catch {
        failures += 1
        if Task.isCancelled || failures >= Self.maxPollFailures { throw error }
        try await clock.sleep(for: .seconds(1))
        continue
      }
      try Task.checkCancellation()
      guard answer.isOK || answer.status == 404 else {
        failures += 1
        if failures >= Self.maxPollFailures { throw PairingProblem.unreachable }
        try await clock.sleep(for: .seconds(1))
        continue
      }
      failures = 0
      switch answer.isOK ? answer.json.status.string : "expired" {
      case "pending": break
      case "approved":
        known = "approved"
        if case .asking(let name, _) = stage {
          stage = .codes(name: name, until: answer.json.pinExpiresAt.date, problem: nil)
        }
      case "denied": throw PairingProblem.denied
      case "paired": return
      default:
        self.session?.isOver = true
        // The answer to a try that is under way says more.
        if case .checking = stage { return }
        throw PairingProblem.expired
      }
    }
  }

  private func withdraw(_ session: Session) {
    let transport = transport
    guard let secret = session.secret else { return }
    Task {
      _ = try? await transport.send(
        HTTPRequest(method: "DELETE", path: Self.requestPath, headers: [("x-portato-pair-request", secret)]),
        to: session.place, fingerprint: session.identity.fingerprint, limit: Self.answerLimit)
    }
  }

  private func send(
    _ method: String, _ path: String, _ session: Session, body: JSON? = nil, limit: Duration = answerLimit
  ) async throws -> HTTPResponse {
    var request = HTTPRequest.json(method, path, body: body)
    if method == "GET", let secret = session.secret { request.headers.append(("x-portato-pair-request", secret)) }
    return try await transport.send(
      request, to: session.place, fingerprint: session.identity.fingerprint, limit: limit
    ).response
  }

  // MARK: Codes

  /// `verificationCode` is the host's `XXXX-XXXX`, in any case, with or without the dash.
  public func submit(verificationCode: String, pin: String) {
    guard case .codes(let name, let until, _) = stage, let session else { return }
    let identity = session.identity
    guard
      HostProof.shortCode(typed: verificationCode)
        == HostProof.shortCode(hostId: identity.id, fingerprint: identity.fingerprint)
    else {
      stage = .codes(name: name, until: until, problem: .wrongVerificationCode)
      return
    }
    guard let pin = HostProof.pin(typed: pin) else {
      stage = .codes(name: name, until: until, problem: .wrongPin)
      return
    }
    stage = .checking(name: name)
    attempt = Task {
      do {
        let host = try await pair(session, pin: pin, code: nil)
        if Task.isCancelled { return }
        finish(host)
      } catch {
        if Task.isCancelled { return }
        let problem = Self.problem(error)
        let canTryAgain = problem == .wrongPin || problem == .unreachable
        if canTryAgain, self.session?.isOver == false {
          stage = .codes(name: name, until: until, problem: problem)
        } else {
          fail(canTryAgain ? .expired : problem)
        }
      }
    }
  }

  /// A whole pairing code of the host (`portato-pair-v1:…`).
  public func pair(code: String) {
    guard let code = PairingCode(code) else { return refuse(.badPairingCode) }
    guard code.expiresAt > .now else { return refuse(.pairingCodeExpired) }
    guard code.scope == .control || scope == .inference else { return refuse(.engineOnly) }
    begin(.checking(name: code.hostName)) { flow in
      let dialer = HostDialer(
        target: HostDialer.Target(
          id: code.hostId, addresses: code.addresses, port: code.port, fingerprint: code.fingerprint,
          relay: code.relay))
      let session = try await flow.identify(.code(dialer), expectedId: code.hostId, fingerprint: code.fingerprint)
      guard
        code.shortCode
          == HostProof.shortCode(hostId: session.identity.id, fingerprint: session.identity.fingerprint)
      else { throw PairingProblem.identityMismatch }
      do {
        let host = try await flow.pair(session, pin: code.pin, code: code)
        if !Task.isCancelled { flow.finish(host) }
      } catch let problem as PairingProblem where problem == .wrongPin || problem == .expired {
        throw PairingProblem.pairingCodeExpired
      }
    }
  }

  private func refuse(_ problem: PairingProblem) {
    cancel()
    stage = .failed(problem)
  }

  private func finish(_ host: SavedHost) {
    work?.cancel()
    session = nil
    stage = .paired(host)
  }

  /// Sends the proof, checks the host once more in its answer, and saves the pairing.
  private func pair(_ session: Session, pin: String, code: PairingCode?) async throws -> SavedHost {
    let identity = session.identity
    var body: [String: JSON] = [
      "pinProof": .string(HostProof.pinProof(pin: pin, hostId: identity.id, fingerprint: identity.fingerprint)),
      "deviceName": .string(vault.deviceName), "deviceHostId": .string(vault.deviceId), "deviceKind": deviceKind,
      "scope": .string(scope.rawValue),
    ]
    if let secret = session.secret { body["requestSecret"] = .string(secret) }
    let answer = try await transport.send(
      .json("POST", "/remote/pair", body: .object(body)), to: session.place, fingerprint: identity.fingerprint,
      limit: Self.answerLimit)
    let reply = answer.response.json
    guard answer.response.isOK else { throw refusal(answer.response.status, reply) }
    guard let proof = HostIdentity.proof(reply, leaf: answer.leaf), proof.id == identity.id,
      proof.fingerprint == identity.fingerprint
    else { throw PairingProblem.identityMismatch }
    guard let token = reply.deviceToken.string, !token.isEmpty, !token.contains(where: \.isWhitespace),
      reply.scope.string == scope.rawValue
    else { throw PairingProblem.refused("The host gave an answer that this app cannot read.") }

    var relay = code?.relay
    switch HostPing.relay(reply) {
    case .keep: break
    case .none: relay = nil
    case .route(let route): relay = route
    }
    let address = answer.address ?? session.address
    let first = address.map { [$0.host] } ?? []
    let host = SavedHost(
      id: proof.id, name: proof.name,
      addresses: first + (code?.addresses ?? []).filter { !first.contains($0) },
      port: address?.port ?? code?.port ?? 443, fingerprint: proof.fingerprint, identityPublicKeyPem: proof.pem,
      deviceKind: reply.deviceKind.string, hasRelay: relay != nil, pairedAt: .now)
    guard vault.save(host, secrets: HostSecrets(token: token, relay: relay)) else {
      throw PairingProblem.refused("This device could not store the pairing.")
    }
    return host
  }

  private func forbidden(_ answer: JSON) -> PairingProblem {
    if answer.error.type.string == "sharing_disabled" { return .sharingOff }
    return scope == .control ? .engineOnly : .refused("The host did not accept the pairing.")
  }

  private func refusal(_ status: Int, _ answer: JSON) -> PairingProblem {
    let words = answer.error.message.string ?? ""
    return switch status {
    case 401 where words.contains("Invalid pairing PIN"): .wrongPin
    case 401 where words.contains("another device"): .refused("The host shows this PIN for another device.")
    case 401: .expired
    case 403: forbidden(answer)
    case 429 where words.contains("locked"):
      .refused("The host closed pairing after 5 wrong PINs. Send a new request.")
    case 429: .busy
    default: .refused("The host did not accept the pairing.")
    }
  }
}
