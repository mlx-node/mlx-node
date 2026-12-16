import Foundation
import Network

/// One connection to a relay, with all streams to its host inside.
actor RelaySession {
  static let hostOffline = 4004
  private static let protocolVersion = "1"
  private static let idleLimit = Duration.seconds(60)

  private let link: any MessageLink
  private var mux = RelayMux()
  private var inbound: [UInt32: AsyncThrowingStream<Data, any Error>.Continuation] = [:]
  private var gates: [UInt32: Latch<Void>] = [:]
  private var flushing: Task<Void, Never>?
  private var idle: Task<Void, Never>?
  private var heardAt = ContinuousClock.now
  private(set) var isOpen = true
  /// The close code of the relay.
  private(set) var closeCode: Int?

  init(link: any MessageLink) { self.link = link }

  static func connect(_ route: RelayRoute) async throws -> RelaySession {
    guard var url = URLComponents(string: route.url) else { throw DialError.unreachable }
    let isSecure = url.scheme == "https"
    url.scheme = isSecure ? "wss" : "ws"
    url.path = "/v1/connect"
    guard let url = url.url else { throw DialError.unreachable }
    let options = WebSocketLink.options(
      headers: [
        // workers.dev turns away the name of a library.
        ("User-Agent", "Portato (+https://portato.si)"),
        ("x-portato-relay-protocol", protocolVersion),
        ("x-portato-relay-key", route.accessKey),
      ], maxMessage: RelayFrame.maxMessage)
    let tls = isSecure ? NWProtocolTLS.Options() : nil
    if let tls { sec_protocol_options_add_tls_application_protocol(tls.securityProtocolOptions, "http/1.1") }
    let wire = try await Wire.plain(.url(url), tls: tls, webSocket: options)
    let link = WebSocketLink(wire: wire, content: .binary)
    if let version = link.serverHeader("x-portato-relay-protocol"), version != protocolVersion {
      link.close()
      throw DialError.unreachable
    }
    let session = RelaySession(link: link)
    await session.start()
    return session
  }

  func start() {
    Task {
      do {
        while true { try receive(await link.receive()) }
      } catch {
        end((error as? SocketClosed)?.code)
      }
    }
    Task {
      while isOpen {
        try? await Task.sleep(for: .seconds(15))
        if isOpen { await check(within: .seconds(10)) }
      }
    }
    waitIdle()
  }

  func close() {
    link.close()
    end(nil)
  }

  /// False when the relay does not answer any more.
  @discardableResult
  func check(within limit: Duration) async -> Bool {
    guard isOpen else { return false }
    if ContinuousClock.now - heardAt < .seconds(2) { return true }
    do {
      try await PortatoKit.within(limit) { [link] in try await link.ping() }
      heardAt = .now
    } catch { close() }
    return isOpen
  }

  /// Carries the bytes of `wire` in one new stream, until one side ends it.
  func carry(_ wire: Wire) async {
    defer { wire.close() }
    guard isOpen, let id = mux.open() else { return }
    idle?.cancel()
    let (bytes, feed) = AsyncThrowingStream<Data, any Error>.makeStream()
    inbound[id] = feed
    flushSoon()
    let isDone =
      (try? await withThrowingTaskGroup(of: Void.self) { group in
        group.addTask {
          while let data = try await wire.receive() { try await self.write(id, data) }
          await self.finish(id)
        }
        group.addTask {
          for try await data in bytes {
            try await wire.send(data)
            await self.consumed(id, data.count)
          }
          try Task.checkCancellation()
          wire.finish()
        }
        // `waitForAll` would wait for the other side too after one side failed.
        while try await group.next() != nil {}
        return true
      }) ?? false
    if !isDone { mux.reset(id, "Stream closed") }
    inbound[id] = nil
    gates.removeValue(forKey: id)?.set(.failure(SocketClosed()))
    flushSoon()
    waitIdle()
  }

  private func write(_ id: UInt32, _ data: Data) async throws {
    var rest = data
    while !rest.isEmpty {
      guard isOpen, let taken = mux.write(id, rest) else { throw SocketClosed() }
      rest = Data(rest.dropFirst(taken))
      flushSoon()
      if !rest.isEmpty {
        let gate = Latch<Void>()
        gates[id] = gate
        try await gate.value()
      }
    }
  }

  private func finish(_ id: UInt32) {
    mux.finish(id)
    flushSoon()
  }

  private func consumed(_ id: UInt32, _ count: Int) {
    mux.consumed(id, count)
    flushSoon()
  }

  private func receive(_ message: Data) throws {
    heardAt = .now
    for event in try mux.receive(message) {
      switch event {
      case .data(let id, let data): inbound[id]?.yield(data)
      case .end(let id): inbound[id]?.finish()
      case .reset(let id, _):
        inbound[id]?.finish(throwing: SocketClosed())
        gates.removeValue(forKey: id)?.set(.failure(SocketClosed()))
      case .writable(let id): gates.removeValue(forKey: id)?.set(.success(()))
      }
    }
    flushSoon()
  }

  private func flushSoon() {
    guard mux.hasOutput else { return }
    if mux.isFull { return flush() }
    guard flushing == nil else { return }
    flushing = Task {
      try? await Task.sleep(for: .milliseconds(5))
      if !Task.isCancelled { flush() }
    }
  }

  private func flush() {
    flushing?.cancel()
    flushing = nil
    while isOpen, let message = mux.nextMessage() { link.post(message) }
  }

  private func waitIdle() {
    guard mux.streamCount == 0 else { return }
    idle?.cancel()
    idle = Task {
      try? await Task.sleep(for: Self.idleLimit)
      if !Task.isCancelled, mux.streamCount == 0 { close() }
    }
  }

  private func end(_ code: Int?) {
    guard isOpen else { return }
    isOpen = false
    closeCode = code
    idle?.cancel()
    flushing?.cancel()
    link.close()
    for feed in inbound.values { feed.finish(throwing: SocketClosed(code: code)) }
    for gate in gates.values { gate.set(.failure(SocketClosed(code: code))) }
    inbound = [:]
    gates = [:]
  }
}

/// The open relay connections of the app, one per relay.
actor RelayPool {
  static let shared = RelayPool()
  private var sessions: [RelayRoute: Task<RelaySession, any Error>] = [:]

  func session(_ route: RelayRoute) async throws -> RelaySession {
    while let known = sessions[route] {
      if let session = try? await known.value, await session.check(within: .seconds(3)) { return session }
      if sessions[route] == known { sessions[route] = nil }
    }
    let connecting = Task { try await within(.seconds(10)) { try await RelaySession.connect(route) } }
    sessions[route] = connecting
    return try await connecting.value
  }
}

extension RelayRoute: Hashable {
  public func hash(into hasher: inout Hasher) {
    hasher.combine(url)
    hasher.combine(accessKey)
  }
}
