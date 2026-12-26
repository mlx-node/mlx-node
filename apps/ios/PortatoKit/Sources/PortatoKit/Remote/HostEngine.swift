import Foundation

/// Why a request to the engine of a host has no answer of the engine.
public enum HostEngineProblem: Error, Sendable, Equatable {
  /// The way to the host, or what the host says about this device: not reached, not paired, sharing off, another
  /// identity.
  case link(LinkProblem)
  /// The host answers, and its engine takes no requests now.
  case engine(EngineOff)
  /// No byte of an answer in time.
  case timeout
  /// The answer broke off.
  case cut

  public enum EngineOff: String, Sendable, Equatable {
    case stopped, starting, failed
    /// The host uses the engine of another device.
    case remote = "remote-engine"
  }
}

/// One whole answer of the engine, also one with an error status.
public struct HostEngineAnswer: Sendable {
  public var status: Int
  /// Lowercase names.
  public var headers: [String: String]
  public var body: Data

  public var isOK: Bool { (200..<300).contains(status) }
  public var json: JSON { (try? JSON(data: body)) ?? .null }
}

/// The head of an answer whose body still comes. End the reading task to stop: that closes the connection, and the host
/// then ends the generation.
public struct HostEngineStream: Sendable {
  public var status: Int
  /// Lowercase names.
  public var headers: [String: String]
  public var body: AsyncThrowingStream<Data, any Error>
}

/// Bytes in both directions, as ``Wire`` has them.
protocol BytePipe: Sendable {
  func send(_ data: Data) async throws
  /// The next bytes, or nil at the end.
  func receive() async throws -> Data?
  func close()
}

extension Wire: BytePipe {
  func receive() async throws -> Data? { try await receive(max: 64 * 1024) }
}

/// Requests to the engine of one paired host (`/v1/*`, `/health`, `/remote/ping`, `/remote/manage/*`,
/// `/remote/engine/*`), over the pinned TLS connection. Any number can run at once, each on its own connection. One
/// connection stays open for the next request, as long as the host keeps it.
public actor HostEngine {
  struct Source: Sendable {
    /// A new connection, and the host for its `Host` header.
    var open: @Sendable () async throws(LinkFailure) -> (pipe: any BytePipe, host: String)
    /// Nil when this device has no token for the host.
    var headers: @Sendable () async -> [(String, String)]?
    var learned: @Sendable (HostPing) async -> Void = { _ in }
  }

  private struct Idle {
    var pipe: any BytePipe
    var host: String
    var until: ContinuousClock.Instant
  }

  private static let maxAnswer = 4 * 1024 * 1024
  private static let pingLimit = Duration.seconds(5)
  /// The longest silence inside an answer. The engine sends a `ping` event each 10 s while its model works.
  private static let silence = Duration.seconds(60)
  /// For a connection that carried nothing yet. The host waits 30 s for the first request.
  private static let freshLife = Duration.seconds(20)
  /// When the host does not say how long it keeps a connection.
  private static let keptLife = Duration.seconds(4)

  private let source: Source
  private let clock: any Clock<Duration>
  private let now: @Sendable () -> ContinuousClock.Instant
  private var idle: Idle?
  private var opening: Task<Void, Never>?

  init(
    source: Source, clock: any Clock<Duration> = ContinuousClock(),
    now: @escaping @Sendable () -> ContinuousClock.Instant = { .now }
  ) {
    self.source = source
    self.clock = clock
    self.now = now
  }

  init(client: HostClient) {
    self.init(
      source: Source(
        open: { () async throws(LinkFailure) in
          let reached = try await client.dialer.reach()
          return (reached.wire, reached.route.hostHeader)
        }, headers: { await client.credentials?.headers }, learned: { await client.dialer.learned($0) }))
  }

  /// Opens a connection for the next request, unless one waits already.
  public func warmUp() async {
    if let opening { return await opening.value }
    if takesIdle() != nil { return }
    let task = Task {
      guard await source.headers() != nil, let fresh = try? await source.open() else { return }
      keep(fresh.pipe, host: fresh.host, for: Self.freshLife)
    }
    opening = task
    await task.value
    opening = nil
  }

  /// Closes the connection that waits. The next request opens a new one.
  public func close() {
    idle?.pipe.close()
    idle = nil
  }

  /// Asks the host for its name, its relay and its engine. Nil: the engine runs.
  public func ping() async throws -> HostEngineProblem.EngineOff? {
    let answer = try await send("GET", "/remote/ping", limit: Self.pingLimit)
    guard answer.isOK, let ping = HostPing(answer.json) else { throw HostEngineProblem.link(.unreachable) }
    await source.learned(ping)
    if answer.json.engineRunning.bool == true { return nil }
    return Self.engineOff(answer.json.engine)
  }

  /// One request with its whole answer. Throws a ``HostEngineProblem``, or a `CancellationError`.
  public func send(_ method: String, _ path: String, _ body: JSON? = nil, limit: Duration = .seconds(10))
    async throws -> HostEngineAnswer
  {
    let request = HTTPRequest.json(method, path, body: body)
    return try await telling(limit) {
      let stream = try await self.start(request)
      return HostEngineAnswer(status: stream.status, headers: stream.headers, body: try await Self.whole(stream.body))
    }
  }

  /// One request whose answer comes in pieces. `limit` is the time to the head of the answer. Throws a
  /// ``HostEngineProblem`` for a refusal of the host itself (not paired, sharing off, engine off), or a
  /// `CancellationError`. An error status of the engine is an answer.
  public func stream(_ method: String, _ path: String, _ body: JSON? = nil, limit: Duration = .seconds(60))
    async throws -> HostEngineStream
  {
    let request = HTTPRequest.json(method, path, body: body)
    return try await telling(limit) { try await self.start(request) }
  }

  // MARK: One exchange

  private struct Opened {
    var pipe: any BytePipe
    var host: String
    var reader: HTTPReader
    var status: Int
    var headers: [String: String]
    /// What came with the head.
    var events: [HTTPReader.Event]
  }

  /// A kept connection that the host closed meanwhile.
  private struct Stale: Error {}

  private func start(_ request: HTTPRequest) async throws -> HostEngineStream {
    guard let headers = await source.headers() else { throw HostEngineProblem.link(.notPaired) }
    var request = request
    request.headers = headers + request.headers
    let stream = body(of: try await open(request))
    guard stream.status == 401 || stream.status == 403 || stream.status == 503 else { return stream }
    let whole = try await Self.whole(stream.body)
    if let refusal = Self.refusal(stream.status, (try? JSON(data: whole)) ?? .null) { throw refusal }
    let (body, sink) = AsyncThrowingStream.makeStream(of: Data.self)
    sink.yield(whole)
    sink.finish()
    return HostEngineStream(status: stream.status, headers: stream.headers, body: body)
  }

  /// Sends on the kept connection, or on a new one when there is none or it turns out to be dead.
  private func open(_ request: HTTPRequest) async throws -> Opened {
    if let opening {
      // To wait for a task does not end with a cancel, so the limit of the request would not hold.
      let isOver = Latch<Void>()
      Task {
        await opening.value
        isOver.set(.success(()))
      }
      try await isOver.value()
    }
    if let kept = takesIdle() {
      idle = nil
      do {
        return try await exchange(request, kept.pipe, host: kept.host, isKept: true)
      } catch is Stale {}
    }
    try Task.checkCancellation()
    let fresh = try await source.open()
    return try await exchange(request, fresh.pipe, host: fresh.host, isKept: false)
  }

  private nonisolated func exchange(_ request: HTTPRequest, _ pipe: any BytePipe, host: String, isKept: Bool)
    async throws -> Opened
  {
    var reader = HTTPReader(method: request.method)
    var hasBytes = false
    do {
      try await pipe.send(request.encoded(host: host, keepsAlive: true))
      while let piece = try await pipe.receive() {
        hasBytes = true
        var events = try reader.feed(piece)
        guard case .head(let status, let headers) = events.first else { continue }
        events.removeFirst()
        return Opened(pipe: pipe, host: host, reader: reader, status: status, headers: headers, events: events)
      }
      throw HTTPError.cut
    } catch {
      pipe.close()
      if isKept, !hasBytes, !Task.isCancelled { throw Stale() }
      throw error
    }
  }

  private func body(of opened: Opened) -> HostEngineStream {
    let (body, sink) = AsyncThrowingStream.makeStream(of: Data.self)
    let pipe = opened.pipe
    let task = Task {
      var reader = opened.reader
      var events = opened.events
      do {
        while true {
          for event in events {
            switch event {
            case .head: break
            case .body(let data): sink.yield(data)
            case .end(let keepsAlive):
              if keepsAlive, !Task.isCancelled {
                keep(pipe, host: opened.host, for: Self.life(opened.headers))
              } else {
                pipe.close()
              }
              return sink.finish()
            }
          }
          let piece = try await within(Self.silence, clock: clock) { try await pipe.receive() }
          events = if let piece { try reader.feed(piece) } else { [try reader.end()] }
        }
      } catch {
        pipe.close()
        sink.finish(throwing: Task.isCancelled ? CancellationError() : HostEngineProblem.cut)
      }
    }
    sink.onTermination = { reason in
      guard case .cancelled = reason else { return }
      task.cancel()
      pipe.close()
    }
    return HostEngineStream(status: opened.status, headers: opened.headers, body: body)
  }

  private static func whole(_ body: AsyncThrowingStream<Data, any Error>) async throws -> Data {
    var data = Data()
    for try await piece in body {
      data.append(piece)
      if data.count > maxAnswer { throw HostEngineProblem.cut }
    }
    try Task.checkCancellation()
    return data
  }

  /// What the gateway of the host says itself. The engine behind it has other types for its own errors.
  private static func refusal(_ status: Int, _ answer: JSON) -> HostEngineProblem? {
    switch (status, answer.error.type.string) {
    case (401, _): .link(.notPaired)
    case (403, "sharing_disabled"): .link(.sharingOff)
    case (503, "engine_unavailable"): .engine(engineOff(answer.error.engine))
    default: nil
    }
  }

  /// A host that does not say why (Portato 0.0.32 and older) reads as stopped, as in `engineOffReason` of `manage.ts`.
  private static func engineOff(_ engine: JSON) -> HostEngineProblem.EngineOff {
    engine.string.flatMap(HostEngineProblem.EngineOff.init) ?? .stopped
  }

  // MARK: The kept connection

  /// The keep-alive time of the host, less a second, so that no request goes out while the host closes.
  private static func life(_ headers: [String: String]) -> Duration {
    for part in (headers["keep-alive"] ?? "").split(separator: ",") {
      let pair = part.split(separator: "=").map { $0.trimmingCharacters(in: .whitespaces) }
      if pair.count == 2, pair[0].lowercased() == "timeout", let seconds = Int(pair[1]), (0...3600).contains(seconds) {
        return .seconds(max(0, seconds - 1))
      }
    }
    return keptLife
  }

  private func keep(_ pipe: any BytePipe, host: String, for life: Duration) {
    if let idle { idle.pipe.close() }
    idle = Idle(pipe: pipe, host: host, until: now() + life)
  }

  private func takesIdle() -> Idle? {
    guard let idle else { return nil }
    if now() < idle.until { return idle }
    close()
    return nil
  }

  private func telling<Value: Sendable>(
    _ limit: Duration, _ work: @escaping @Sendable () async throws -> Value
  ) async throws -> Value {
    do {
      return try await within(limit, clock: clock, work)
    } catch {
      if Task.isCancelled { throw CancellationError() }
      throw switch error {
      case let problem as HostEngineProblem: problem
      case let failure as LinkFailure: HostEngineProblem.link(failure.problem)
      case is DeadlineError: HostEngineProblem.timeout
      case is HTTPError: HostEngineProblem.cut
      default: HostEngineProblem.link(.unreachable)
      }
    }
  }
}

#if DEBUG
  extension HostEngine {
    /// An engine on this machine without a pairing and without TLS, for work in the simulator. Nil for any other place
    /// than a loopback address, so that no text can leave the machine.
    ///
    /// It is no `URLSession`, because App Transport Security refuses plain HTTP there.
    public static func onThisMachine(_ address: String) -> HostEngine? {
      let places = ["127.0.0.1": "127.0.0.1", "localhost": "127.0.0.1", "::1": "::1", "[::1]": "::1"]
      guard let url = URLComponents(string: address), url.scheme == "http", url.user == nil, url.password == nil,
        let host = url.host.flatMap({ places[$0] })
      else { return nil }
      let place = HostAddress(host: host, port: url.port ?? 80)
      return HostEngine(
        source: Source(
          open: { () async throws(LinkFailure) in
            guard let endpoint = place.endpoint, let wire = try? await Wire.plain(endpoint, tls: nil) else {
              throw LinkFailure(problem: .unreachable)
            }
            return (wire, place.header)
          }, headers: { [] }))
    }
  }
#endif
