import Foundation
import Network

struct LinkFailure: Error, Equatable {
  var problem: LinkProblem
}

/// What a connection taught about a saved host.
enum HostNews: Sendable, Equatable {
  case reached(addresses: [String], port: Int)
  case ping(HostPing)
}

/// Finds the way to one paired host, as `packages/desktop/src/remote/relay/dialer.ts` does: its addresses first, then
/// its relay. Every connection is pinned to the host's certificate.
actor HostDialer {
  struct Target: Sendable, Equatable {
    var id: String
    /// The last good one first.
    var addresses: [String]
    var port: Int
    var fingerprint: String
    var relay: RelayRoute?
  }

  enum Route: Sendable, Equatable {
    case direct(HostAddress)
    case relay(RelayRoute)

    var path: LinkPath { if case .relay = self { .relay } else { .direct } }
    var hostHeader: String {
      switch self {
      case .direct(let address): address.header
      case .relay: Self.unnamedHost
      }
    }
    /// Stands in for an address in the `Host` header.
    static let unnamedHost = "portato.invalid"
  }

  struct Reached: Sendable {
    var route: Route
    /// An open connection to the host.
    var wire: Wire
  }

  static let directLimit = Duration.seconds(5)
  static let probeLimit = Duration.milliseconds(1500)
  static let relayLimit = Duration.seconds(15)
  static let pathLife = Duration.seconds(60)

  private(set) var target: Target
  private let tell: @Sendable (HostNews) async -> Void
  private var isOnRelay = false
  private var directTriedAt: ContinuousClock.Instant?
  /// The last ping said that the host builds views from `ui` fences.
  private(set) var drawsUi = false

  init(target: Target, tell: @escaping @Sendable (HostNews) async -> Void = { _ in }) {
    self.target = target
    self.tell = tell
  }

  func learned(_ ping: HostPing) async {
    guard ping.hostId == target.id else { return }
    switch ping.relay {
    case .keep: break
    case .none: target.relay = nil
    case .route(let route): target.relay = route
    }
    drawsUi = ping.ui == true
    await tell(.ping(ping))
  }

  func forgetPath() {
    isOnRelay = false
    directTriedAt = nil
  }

  /// The direct way only, with the full time for it.
  func reachDirect() async -> Reached? {
    directTriedAt = .now
    guard case .success(let reached) = await direct(limit: Self.directLimit) else { return nil }
    isOnRelay = false
    return reached
  }

  /// The first way that answers.
  func reach() async throws(LinkFailure) -> Reached {
    guard let relay = target.relay else {
      switch await direct(limit: Self.directLimit) {
      case .success(let reached): return reached
      case .failure(let failure): throw failure
      }
    }
    let skipsDirect = isOnRelay && directTriedAt.map { .now - $0 < Self.pathLife } ?? false
    var direct: LinkFailure?
    if !skipsDirect {
      directTriedAt = .now
      switch await self.direct(limit: Self.probeLimit) {
      case .success(let reached):
        isOnRelay = false
        return reached
      case .failure(let failure): direct = failure
      }
    }
    if Task.isCancelled { throw LinkFailure(problem: .unreachable) }
    do {
      let wire = try await open(.relay(relay))
      isOnRelay = true
      return Reached(route: .relay(relay), wire: wire)
    } catch {
      isOnRelay = false
      if Task.isCancelled { throw error }
      if direct?.problem == .identityChanged || error.problem == .identityChanged {
        throw LinkFailure(problem: .identityChanged)
      }
      // The short probe can miss a slow host.
      if case .success(let reached) = await self.direct(limit: Self.directLimit) { return reached }
      throw error
    }
  }

  /// One more connection on a way that answered.
  func open(_ route: Route, webSocket: NWProtocolWebSocket.Options? = nil) async throws(LinkFailure) -> Wire {
    let fingerprint = target.fingerprint
    do {
      switch route {
      case .direct(let address):
        let endpoint = try Self.endpoint(address, isWebSocket: webSocket != nil)
        return try await within(Self.directLimit) {
          try await Wire.host(endpoint, fingerprint: fingerprint, webSocket: webSocket)
        }
      case .relay(let relay):
        return try await within(Self.relayLimit) {
          let session = try await RelayPool.shared.session(relay)
          do {
            let port = try await RelayBridge.open(into: session)
            let address = HostAddress(host: "127.0.0.1", port: Int(port.rawValue))
            return try await Wire.host(
              Self.endpoint(address, isWebSocket: webSocket != nil), fingerprint: fingerprint, webSocket: webSocket)
          } catch {
            if await session.closeCode == RelaySession.hostOffline { throw LinkFailure(problem: .hostOffline) }
            throw error
          }
        }
      }
    } catch let failure as LinkFailure {
      throw failure
    } catch DialError.wrongCertificate {
      throw LinkFailure(problem: .identityChanged)
    } catch {
      throw LinkFailure(problem: .unreachable)
    }
  }

  private static func endpoint(_ address: HostAddress, isWebSocket: Bool) throws(DialError) -> NWEndpoint {
    if isWebSocket, let url = URL(string: "wss://\(address.urlHost):\(address.port)/remote/rpc") { return .url(url) }
    guard let endpoint = address.endpoint else { throw .unreachable }
    return endpoint
  }

  // MARK: The network

  private enum Attempt: Sendable {
    case reached(Reached)
    case wrongCertificate(NWEndpoint)
    case failed
    case timeOver
  }

  /// The last good address and the Bonjour service at once, then the other addresses.
  private func direct(limit: Duration) async -> Result<Reached, LinkFailure> {
    let target = target
    var won: Reached?
    var strangers: [NWEndpoint] = []
    await withTaskGroup(of: Attempt.self) { group in
      for (index, host) in target.addresses.prefix(8).enumerated() {
        group.addTask {
          if index > 0 { try? await Task.sleep(for: .milliseconds(400)) }
          return await Self.attempt(HostAddress(host: host, port: target.port), fingerprint: target.fingerprint)
        }
      }
      group.addTask {
        guard let service = await BonjourHosts.find(target.id, limit: .seconds(2)) else { return .failed }
        return await Self.attempt(service: service, fingerprint: target.fingerprint)
      }
      group.addTask {
        try? await Task.sleep(for: limit)
        return .timeOver
      }
      var left = min(target.addresses.count, 8) + 1
      for await attempt in group {
        switch attempt {
        case .reached(let reached):
          if won == nil { won = reached } else { reached.wire.close() }
          group.cancelAll()
        case .wrongCertificate(let stranger):
          strangers.append(stranger)
          left -= 1
        case .failed: left -= 1
        case .timeOver: group.cancelAll()
        }
        if left == 0 { group.cancelAll() }
      }
    }
    if let won {
      if case .direct(let address) = won.route { await reached(address) }
      return .success(won)
    }
    for stranger in strangers where await Self.isRenewed(stranger, hostId: target.id) {
      return .failure(LinkFailure(problem: .identityChanged))
    }
    return .failure(LinkFailure(problem: .unreachable))
  }

  private func reached(_ address: HostAddress) async {
    let addresses = [address.host] + target.addresses.filter { $0 != address.host }
    guard addresses != target.addresses || address.port != target.port else { return }
    target.addresses = Array(addresses.prefix(8))
    target.port = address.port
    await tell(.reached(addresses: target.addresses, port: target.port))
  }

  private static func attempt(_ address: HostAddress, fingerprint: String) async -> Attempt {
    guard !Task.isCancelled, let endpoint = address.endpoint else { return .failed }
    do {
      let wire = try await Wire.host(endpoint, fingerprint: fingerprint)
      return .reached(Reached(route: .direct(address), wire: wire))
    } catch .wrongCertificate {
      return .wrongCertificate(endpoint)
    } catch {
      return .failed
    }
  }

  private static func attempt(service: NWEndpoint, fingerprint: String) async -> Attempt {
    do {
      let wire = try await dial(service: service, fingerprint: fingerprint)
      guard let address = wire.remoteAddress, !address.isScoped else {
        wire.close()
        return .failed
      }
      return .reached(Reached(route: .direct(address), wire: wire))
    } catch .wrongCertificate {
      return .wrongCertificate(service)
    } catch {
      return .failed
    }
  }

  /// IPv4 first, because an IPv6 answer can be a link-local address that no URL can name.
  static func dial(service: NWEndpoint, fingerprint: String?) async throws(DialError) -> Wire {
    do {
      return try await Wire.host(service, fingerprint: fingerprint, version: .v4)
    } catch .unreachable {
      return try await Wire.host(service, fingerprint: fingerprint)
    }
  }

  /// An address can belong to another device by now. Only an answer that does not prove another host id counts as this
  /// host with a new certificate.
  private static func isRenewed(_ endpoint: NWEndpoint, hostId: String) async -> Bool {
    do {
      let wire = try await within(.seconds(2)) { try await Wire.host(endpoint, fingerprint: nil) }
      let answer = try await HTTPLink(wire: wire, host: Route.unnamedHost).send(
        HTTPRequest(method: "GET", path: HostIdentity.path), maxBody: HostIdentity.maxBody, keepsAlive: false,
        limit: .seconds(2))
      guard let identity = HostIdentity(answer.json, leaf: wire.leaf) else { return true }
      return identity.id == hostId
    } catch {
      return false
    }
  }
}
