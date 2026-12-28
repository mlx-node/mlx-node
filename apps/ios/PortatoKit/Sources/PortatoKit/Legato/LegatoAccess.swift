import Foundation
import Observation

/// The question of Legato, another app on this device, for the models of a paired computer. The computer gives a second
/// key for them. Legato never gets the key of Portato: with that one, an app can run commands on the computer.
@MainActor @Observable
public final class LegatoAccess {
  public enum Stage: Sendable, Equatable {
    case asking
    case working
    case failed(Problem)
    /// Legato has the key, and this app could not open it.
    case given
  }

  public enum Problem: Error, Sendable, Equatable {
    case noAnswer, sharingOff, notPaired
    /// The Portato there does not know the question.
    case outdated
    /// The Keychain did not take the key.
    case notStored
    case refused
  }

  /// The new key, before Legato has it.
  struct Key: Sendable, Equatable {
    var secrets: HostSecrets
    var deviceId: String
  }

  /// Nil: there is no question.
  public private(set) var stage: Stage?
  public var hosts: [SavedHost] { vault.hosts }
  /// The computer that the person gives.
  public var host: SavedHost? { vault.hosts.first { $0.id == picked } ?? vault.hosts.first }

  private var picked: String?
  @ObservationIgnored private var request: AppRequest?
  /// Another number than at the start of an Allow: its answer is not wanted any more.
  @ObservationIgnored private var round = 0

  @ObservationIgnored private let vault: HostVault
  @ObservationIgnored private let items: any AppItemStore
  @ObservationIgnored private let now: () -> Date
  /// The way to a host, with the key of this app or with a new one of Legato.
  @ObservationIgnored private let engine: (_ host: SavedHost, _ key: Key?) -> HostEngine

  /// The way over the relay alone can take 20 seconds.
  private static let limit = Duration.seconds(30)

  public convenience init(vault: HostVault) { self.init(vault: vault, items: AppItems.ofThisDevice) }

  convenience init(vault: HostVault, items: any AppItemStore) {
    self.init(vault: vault, items: items) { host, key in
      key.map { HostEngine(client: vault.client(for: host, with: $0.secrets, deviceId: $0.deviceId)) }
        ?? vault.engine(for: host)
    }
  }

  init(
    vault: HostVault, items: any AppItemStore, now: @escaping () -> Date = { .now },
    engine: @escaping (SavedHost, Key?) -> HostEngine
  ) {
    self.vault = vault
    self.items = items
    self.now = now
    self.engine = engine
  }

  // MARK: The question

  /// Reads the request that Legato left, as often as you like. `open` is the computer that is picked first.
  public func look(open: String?) {
    guard let found = items.request else { return drop() }
    guard found.app == AppRequest.legato, found.isFresh(at: now()) else {
      items.removeRequest()
      return drop()
    }
    guard !vault.hosts.isEmpty else { return drop() }
    guard found.id != request?.id else { return }
    request = found
    if stage == .working { return }
    if stage == nil { picked = open }
    stage = .asking
  }

  public func pick(_ host: SavedHost) {
    guard canAnswer else { return }
    picked = host.id
    // The problem was one of another computer.
    stage = .asking
  }

  /// Asks the computer, and leaves its key for Legato. Then `openLegato` opens it, and says whether that worked.
  public func allow(openLegato: @escaping @MainActor () async -> Bool) {
    guard canAnswer, let host else { return }
    stage = .working
    round += 1
    let mine = round
    Task {
      var problem: Problem?
      do throws(Problem) { try await give(host, in: mine) } catch { problem = error }
      guard mine == round else { return }
      if let problem {
        // The person can forget the computer meanwhile.
        if vault.hosts.isEmpty { return end() }
        return stage = vault.hosts.contains { $0.id == host.id } ? .failed(problem) : .asking
      }
      request = nil
      let isOpen = await openLegato()
      if mine == round { stage = isOpen ? nil : .given }
    }
  }

  /// "Not now", and the end of the last page. A key that is on its way ends as soon as it is there.
  public func decline() {
    guard let stage else { return }
    if stage != .given { items.removeRequest() }
    end()
  }

  private var canAnswer: Bool {
    switch stage {
    case .asking, .failed: true
    case nil, .working, .given: false
    }
  }

  /// Legato took the request back, or it is too old.
  private func drop() { if canAnswer { end() } }

  private func end() {
    round += 1
    request = nil
    stage = nil
  }

  // MARK: The key

  private func give(_ host: SavedHost, in mine: Int) async throws(Problem) {
    guard let device = request?.deviceId else { return }
    let reply = try await answer(of: host, for: device)
    guard let token = HostSecrets.token(in: reply) else { throw .refused }
    let relay: RelayRoute? =
      switch HostPing.relay(reply) {
      case .keep: vault.relay(of: host.id)
      case .none: nil
      case .route(let route): route
      }
    let secrets = HostSecrets(token: token, relay: relay)
    var isGiven = false
    defer { if !isGiven { revoke(Key(secrets: secrets, deviceId: device), on: host) } }
    guard mine == round else { return }
    // Legato can have asked once more meanwhile, and it takes only the answer to its last request. Without one, it took
    // the request back.
    guard let id = items.request?.id else { return end() }
    // Read again: the way to the host can be another one now.
    guard reply.hostId.string == host.id, reply.scope.string == RemoteScope.inference.rawValue,
      var known = vault.hosts.first(where: { $0.id == host.id })
    else { throw .refused }
    if let name = reply.name.string, !name.isEmpty { known.name = name }
    if let kind = reply.deviceKind.string { known.deviceKind = kind }
    known.hasRelay = relay != nil
    known.pairedAt = now()
    isGiven = items.write(AppGrant(id: id, host: known, secrets: secrets))
    if !isGiven { throw .notStored }
    items.removeRequest()
  }

  private func answer(of host: SavedHost, for device: String) async throws(Problem) -> JSON {
    let engine = engine(host, nil)
    defer { Task { await engine.close() } }
    let answer: HostEngineAnswer
    do {
      answer = try await engine.send(
        "POST", "/remote/pair/app", ["app": .string(AppRequest.legato), "deviceHostId": .string(device)],
        limit: Self.limit)
    } catch {
      throw Problem(error)
    }
    if answer.isOK { return answer.json }
    let isUnknown = [404, 405].contains(answer.status) || answer.json.error.type.string == "unknown_app"
    throw isUnknown ? .outdated : .refused
  }

  /// Ends a key that nobody has.
  private func revoke(_ key: Key, on host: SavedHost) {
    let engine = engine(host, key)
    Task {
      _ = try? await engine.send("DELETE", "/remote/pair", limit: Self.limit)
      await engine.close()
    }
  }
}

extension LegatoAccess.Problem {
  fileprivate init(_ error: any Error) {
    self =
      switch error as? HostEngineProblem {
      case .timeout, .cut, .link(.unreachable), .link(.hostOffline): .noAnswer
      case .link(.sharingOff): .sharingOff
      // To pair again is what helps a computer with a new identity too.
      case .link(.notPaired), .link(.identityChanged): .notPaired
      case .link(.controlOff), .engine, nil: .refused
      }
  }
}
