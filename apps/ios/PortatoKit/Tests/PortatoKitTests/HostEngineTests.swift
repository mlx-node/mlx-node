import Foundation
import Synchronization
import Testing

@testable import PortatoKit

/// One connection whose other side is the test.
private final class FakePipe: BytePipe {
  private struct State {
    var sent = Data()
    var inbox: [Data?] = []
    var reader: Latch<Data?>?
    var isClosed = false
  }
  private let state = Mutex(State())

  var sent: String { state.withLock { String(decoding: $0.sent, as: UTF8.self) } }
  var isClosed: Bool { state.withLock { $0.isClosed } }

  /// Nil: the other side closes.
  func say(_ text: String?) {
    let data = text.map { Data($0.utf8) }
    let reader = state.withLock { state -> Latch<Data?>? in
      defer { state.reader = nil }
      if state.reader == nil { state.inbox.append(data) }
      return state.reader
    }
    reader?.set(.success(data))
  }

  func send(_ data: Data) async throws {
    if isClosed { throw DialError.unreachable }
    state.withLock { $0.sent.append(data) }
  }

  func receive() async throws -> Data? {
    let latch = Latch<Data?>()
    let next = state.withLock { state -> Data?? in
      if state.isClosed { return .some(nil) }
      if !state.inbox.isEmpty { return .some(state.inbox.removeFirst()) }
      state.reader = latch
      return nil
    }
    if let next { return next }
    return try await latch.value()
  }

  func close() {
    state.withLock { $0.isClosed = true }
    say(nil)
  }
}

@Suite struct HostEngineTests {
  private final class World: Sendable {
    struct State {
      var pipes: [FakePipe] = []
      var failure: LinkFailure?
      var now = ContinuousClock.now
      var pings: [HostPing] = []
      var hasToken = true
    }
    let state = Mutex(State())
    let clock = ManualClock()
    var pipes: [FakePipe] { state.withLock { $0.pipes } }

    func engine() -> HostEngine {
      HostEngine(
        source: HostEngine.Source(
          open: { () async throws(LinkFailure) in
            let (failure, pipe) = self.state.withLock { state -> (LinkFailure?, FakePipe) in
              let pipe = FakePipe()
              if state.failure == nil { state.pipes.append(pipe) }
              return (state.failure, pipe)
            }
            if let failure { throw failure }
            return (pipe, "10.0.0.2:8443")
          },
          headers: { self.state.withLock { $0.hasToken } ? [("Authorization", "Bearer t")] : nil },
          learned: { ping in self.state.withLock { $0.pings.append(ping) } }), clock: clock,
        now: { self.state.withLock { $0.now } })
    }

    func pipe(_ index: Int, asked text: String, _ location: SourceLocation = #_sourceLocation) async throws -> FakePipe {
      try await eventually("request \(text) on connection \(index)", location) {
        self.pipes.count > index && self.pipes[index].sent.contains(text)
      }
      return pipes[index]
    }
  }

  private let world = World()

  private func answer(_ body: String, status: String = "200 OK", more: String = "") -> String {
    "HTTP/1.1 \(status)\r\nContent-Length: \(body.utf8.count)\r\n\(more)\r\n\(body)"
  }

  private func refusal(_ status: String, _ body: String) async throws -> HostEngineProblem? {
    let engine = world.engine()
    let index = world.pipes.count
    let call = Task { try await engine.send("GET", "/v1/models") }
    try await world.pipe(index, asked: "/v1/models").say(answer(body, status: status))
    do {
      _ = try await call.value
      return nil
    } catch {
      return error as? HostEngineProblem
    }
  }

  @Test func oneConnectionServesTheNextRequest() async throws {
    let engine = world.engine()
    let first = Task { try await engine.send("POST", "/v1/messages", ["a": 1]) }
    let pipe = try await world.pipe(0, asked: "{\"a\":1}")
    #expect(pipe.sent.hasPrefix("POST /v1/messages HTTP/1.1\r\nHost: 10.0.0.2:8443\r\n"))
    #expect(pipe.sent.contains("Authorization: Bearer t\r\n") && pipe.sent.contains("Connection: keep-alive\r\n"))
    pipe.say(answer("{\"ok\":true}"))
    #expect(try await first.value.json.ok.bool == true)
    let second = Task { try await engine.send("GET", "/v1/models") }
    try await world.pipe(0, asked: "GET /v1/models").say(answer("{}"))
    #expect(try await second.value.isOK && world.pipes.count == 1 && !pipe.isClosed)
  }

  @Test func aKeptConnectionIsUsedOnlyAsLongAsTheHostKeepsIt() async throws {
    let engine = world.engine()
    let first = Task { try await engine.send("GET", "/v1/models") }
    try await world.pipe(0, asked: "/v1/models").say(answer("{}", more: "Keep-Alive: timeout=5\r\n"))
    _ = try await first.value
    world.state.withLock { $0.now += .seconds(4) }
    let second = Task { try await engine.send("GET", "/v1/health") }
    try await world.pipe(1, asked: "/v1/health").say(answer("{}"))
    #expect(try await second.value.isOK && world.pipes[0].isClosed)
  }

  @Test func aDeadKeptConnectionIsTriedAgainOnce() async throws {
    let engine = world.engine()
    await engine.warmUp()
    await engine.warmUp()
    #expect(world.pipes.count == 1)
    let call = Task { try await engine.send("GET", "/v1/models") }
    try await world.pipe(0, asked: "/v1/models").say(nil)
    // A new connection that breaks off gets no second try.
    try await world.pipe(1, asked: "/v1/models").say(nil)
    await #expect(throws: HostEngineProblem.cut) { try await call.value }
    #expect(world.pipes.count == 2)
  }

  @Test func noSecondTryAfterTheFirstByte() async throws {
    let engine = world.engine()
    await engine.warmUp()
    let call = Task { try await engine.send("GET", "/v1/models") }
    let pipe = try await world.pipe(0, asked: "/v1/models")
    pipe.say("HTTP/1.1 200")
    pipe.say(nil)
    await #expect(throws: HostEngineProblem.cut) { try await call.value }
    #expect(world.pipes.count == 1)
  }

  @Test func aStreamComesInPieces() async throws {
    let engine = world.engine()
    let call = Task { try await engine.stream("POST", "/v1/messages", [:]) }
    let pipe = try await world.pipe(0, asked: "/v1/messages")
    pipe.say("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n3\r\none\r\n")
    let stream = try await call.value
    #expect(stream.status == 200 && stream.headers["content-type"] == "text/event-stream")
    var pieces = stream.body.makeAsyncIterator()
    #expect(try await pieces.next() == Data("one".utf8))
    pipe.say("3\r\ntwo\r\n")
    #expect(try await pieces.next() == Data("two".utf8))
    pipe.say("0\r\n\r\n")
    #expect(try await pieces.next() == nil && !pipe.isClosed)
  }

  @Test func aCutStreamIsAnError() async throws {
    let engine = world.engine()
    let call = Task { try await engine.stream("POST", "/v1/messages", [:]) }
    let pipe = try await world.pipe(0, asked: "/v1/messages")
    pipe.say("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\none\r\n")
    var pieces = try await call.value.body.makeAsyncIterator()
    #expect(try await pieces.next() == Data("one".utf8))
    pipe.say(nil)
    await #expect(throws: HostEngineProblem.cut) { try await pieces.next() }
  }

  @Test func theEndOfTheReaderClosesTheConnection() async throws {
    let engine = world.engine()
    let reader = Task {
      for try await _ in try await engine.stream("POST", "/v1/messages", [:]).body {}
    }
    let pipe = try await world.pipe(0, asked: "/v1/messages")
    pipe.say("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\none\r\n")
    reader.cancel()
    try await eventually("a closed connection") { pipe.isClosed }

    let waits = Task { try await engine.send("GET", "/v1/models") }
    let second = try await world.pipe(1, asked: "/v1/models")
    waits.cancel()
    await #expect(throws: CancellationError.self) { try await waits.value }
    #expect(second.isClosed)
  }

  @Test func noAnswerInTime() async throws {
    let engine = world.engine()
    let call = Task { try await engine.stream("POST", "/v1/messages", [:], limit: .seconds(20)) }
    let pipe = try await world.pipe(0, asked: "/v1/messages")
    try await world.clock.pass(.seconds(20))
    await #expect(throws: HostEngineProblem.timeout) { try await call.value }
    #expect(pipe.isClosed)
  }

  @Test func whatTheHostRefuses() async throws {
    #expect(try await refusal("401 Unauthorized", "{\"error\":{\"type\":\"unauthorized\"}}") == .link(.notPaired))
    #expect(try await refusal("403 Forbidden", "{\"error\":{\"type\":\"sharing_disabled\"}}") == .link(.sharingOff))
    for (word, engine) in [
      ("stopped", HostEngineProblem.EngineOff.stopped), ("starting", .starting), ("failed", .failed),
      ("remote-engine", .remote), ("new", .stopped),
    ] {
      let body = "{\"error\":{\"type\":\"engine_unavailable\",\"engine\":\"\(word)\"}}"
      #expect(try await refusal("503 Service Unavailable", body) == .engine(engine))
    }
    #expect(try await refusal("503 Service Unavailable", "{\"error\":{\"type\":\"overloaded_error\"}}") == nil)
  }

  /// The host says something each 10 s while a model works.
  @Test func anAnswerThatStopsHalfWayEnds() async throws {
    let engine = world.engine()
    let call = Task {
      var pieces: [Data] = []
      let stream = try await engine.stream("POST", "/v1/messages", [:], limit: .seconds(20))
      do { for try await piece in stream.body { pieces.append(piece) } } catch {
        return (pieces, error as? HostEngineProblem)
      }
      return (pieces, nil)
    }
    let pipe = try await world.pipe(0, asked: "/v1/messages")
    pipe.say("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\none\r\n")
    try await world.clock.pass(.seconds(60))
    let (pieces, problem) = try await call.value
    #expect(pieces == [Data("one".utf8)] && problem == .cut && pipe.isClosed)
  }

  @Test(.timeLimit(.minutes(1))) func aRequestDuringTheWarmUpKeepsItsLimit() async throws {
    let (isOpening, gate, clock) = (Latch<Void>(), Latch<Void>(), ManualClock())
    let engine = HostEngine(
      source: HostEngine.Source(
        open: { () async throws(LinkFailure) in
          isOpening.set(.success(()))
          try? await gate.value()
          throw LinkFailure(problem: .unreachable)
        }, headers: { [] }), clock: clock)
    let warmUp = Task { await engine.warmUp() }
    try await isOpening.value()
    let calls = (0..<2).map { _ in Task { try await engine.send("GET", "/v1/models", limit: .seconds(8)) } }
    try await eventually("two limits") { clock.waits == [.seconds(8), .seconds(8)] }
    clock.advance(by: .seconds(8))
    for call in calls { await #expect(throws: HostEngineProblem.timeout) { try await call.value } }
    gate.set(.success(()))
    await warmUp.value
  }

  @Test func noWayToTheHost() async throws {
    for problem in [LinkProblem.unreachable, .hostOffline, .identityChanged] {
      world.state.withLock { $0.failure = LinkFailure(problem: problem) }
      await #expect(throws: HostEngineProblem.link(problem)) { try await world.engine().send("GET", "/v1/models") }
    }
    world.state.withLock { $0.hasToken = false }
    await #expect(throws: HostEngineProblem.link(.notPaired)) { try await world.engine().send("GET", "/v1/models") }
  }

  @Test func pingTellsTheEngineAndTeachesTheRelay() async throws {
    let engine = world.engine()
    let call = Task { try await engine.ping() }
    try await world.pipe(0, asked: "/remote/ping").say(
      answer(
        "{\"ok\":true,\"hostId\":\"h1\",\"name\":\"Mac\",\"scope\":\"inference\",\"engineRunning\":false,\"engine\":\"starting\"}"
      ))
    #expect(try await call.value == .starting)
    #expect(world.state.withLock { $0.pings.map(\.scope) } == [.inference])
  }
}

#if DEBUG
  struct LocalEngineTests {
    @Test(arguments: ["http://127.0.0.1:18990", "http://localhost:18990", "http://[::1]:18990", "http://127.0.0.1"])
    func anAddressOfThisMachineIsTaken(_ address: String) { #expect(HostEngine.onThisMachine(address) != nil) }

    @Test(arguments: [
      "http://10.0.0.2:18990", "https://127.0.0.1:18990", "http://127.0.0.1.example.com", "http://example.com",
      "http://127.0.0.1@example.com", "http://127.0.0.1:1@example.com:2", "http://0.0.0.0:18990", "http://127.1",
      "127.0.0.1:18990", "file:///tmp/a", "",
    ])
    func noOtherPlaceIsTaken(_ address: String) { #expect(HostEngine.onThisMachine(address) == nil) }
  }
#endif
