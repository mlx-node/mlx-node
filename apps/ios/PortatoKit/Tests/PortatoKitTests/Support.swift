import Foundation
import Synchronization
import Testing

@testable import PortatoKit

/// A clock that moves only when a test says so.
final class ManualClock: Clock, Sendable {
  struct Instant: InstantProtocol {
    var offset = Duration.zero
    func advanced(by duration: Duration) -> Instant { Instant(offset: offset + duration) }
    func duration(to other: Instant) -> Duration { other.offset - offset }
    static func < (a: Instant, b: Instant) -> Bool { a.offset < b.offset }
  }
  private struct State {
    var now = Instant()
    var sleepers: [UUID: (until: Instant, latch: Latch<Void>)] = [:]
  }
  private let state = Mutex(State())

  var now: Instant { state.withLock { $0.now } }
  var minimumResolution: Duration { .zero }
  /// How far away each sleeper's end is, nearest first.
  var waits: [Duration] {
    state.withLock { state in state.sleepers.values.map { state.now.duration(to: $0.until) }.sorted() }
  }

  func sleep(until deadline: Instant, tolerance: Duration?) async throws {
    let id = UUID()
    let latch = Latch<Void>()
    state.withLock { $0.sleepers[id] = (deadline, latch) }
    defer { state.withLock { _ = $0.sleepers.removeValue(forKey: id) } }
    try await latch.value()
  }

  func advance(by duration: Duration) {
    let due = state.withLock { state -> [Latch<Void>] in
      state.now = state.now.advanced(by: duration)
      return state.sleepers.values.filter { $0.until <= state.now }.map(\.latch)
    }
    for latch in due { latch.set(.success(())) }
  }

  /// Waits until something sleeps for exactly `duration`, then moves past it.
  func pass(_ duration: Duration, _ location: SourceLocation = #_sourceLocation) async throws {
    try await eventually("a sleep of \(duration)", location) { self.waits.contains(duration) }
    advance(by: duration)
  }
}

/// Lets other tasks run until `condition` holds.
///
/// Yields alone end too soon for a real loopback dial when the whole suite runs at once in the simulator,
/// so the wait also lasts at least five seconds and sleeps a moment now and then.
func eventually(
  _ what: String, _ location: SourceLocation = #_sourceLocation, _ condition: @Sendable () async -> Bool
) async throws {
  let clock = ContinuousClock(), end = clock.now.advanced(by: .seconds(5))
  var turns = 0
  while turns < 200_000 || clock.now < end {
    if await condition() { return }
    turns += 1
    if turns.isMultiple(of: 1_000) { try? await Task.sleep(for: .milliseconds(1)) } else { await Task.yield() }
  }
  try #require(Bool(false), "never: \(what)", sourceLocation: location)
}

/// One message connection whose other side is the test.
final class FakeLink: MessageLink {
  private struct State {
    var sent: [JSON] = []
    var inbox: [Result<Data, any Error>] = []
    var reader: Latch<Data>?
    var answersPings = true
    var isClosed = false
  }
  private let state = Mutex(State())

  var sent: [JSON] { state.withLock { $0.sent } }
  var isClosed: Bool { state.withLock { $0.isClosed } }
  func setAnswersPings(_ answers: Bool) { state.withLock { $0.answersPings = answers } }

  func say(_ message: JSON) { push(.success(message.encodedData())) }
  func end(code: Int? = nil) { push(.failure(SocketClosed(code: code))) }

  private func push(_ result: Result<Data, any Error>) {
    let reader = state.withLock { state -> Latch<Data>? in
      defer { state.reader = nil }
      if state.reader == nil { state.inbox.append(result) }
      return state.reader
    }
    reader?.set(result)
  }

  func post(_ message: Data) { state.withLock { $0.sent.append((try? JSON(data: message)) ?? .null) } }

  func receive() async throws -> Data {
    let latch = Latch<Data>()
    let next = state.withLock { state -> Result<Data, any Error>? in
      if !state.inbox.isEmpty { return state.inbox.removeFirst() }
      state.reader = latch
      return nil
    }
    if let next { return try next.get() }
    return try await latch.value()
  }

  func ping() async throws {
    if !state.withLock({ $0.answersPings }) { try await Latch<Void>().value() }
  }

  func close() {
    state.withLock { $0.isClosed = true }
    end()
  }
  func abort() { close() }

  /// The `n`th message of one kind, as soon as it was sent.
  func message(_ kind: String, _ n: Int = 0, _ location: SourceLocation = #_sourceLocation) async throws -> JSON {
    try await eventually("message \(kind) \(n)", location) {
      self.sent.count(where: { $0.kind.string == kind }) > n
    }
    return sent.filter { $0.kind.string == kind }[n]
  }
}

/// One connection whose other side is the test.
final class FakePipe: BytePipe {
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

/// Collects what a stream gives.
final class Recorder<Value: Sendable & Equatable>: Sendable {
  private let state = Mutex<(values: [Value], isOver: Bool)>(([], false))
  var values: [Value] { state.withLock { $0.values } }
  var isOver: Bool { state.withLock { $0.isOver } }

  init() {}

  func follow(_ stream: AsyncStream<Value>) -> Task<Void, Never> {
    Task {
      for await value in stream { state.withLock { $0.values.append(value) } }
      state.withLock { $0.isOver = true }
    }
  }
}

/// Defaults that write no file.
final class MemoryDefaults: UserDefaults {
  private let store = Mutex<[String: any Sendable]>([:])
  var all: [String: any Sendable] { store.withLock { $0 } }

  override func object(forKey key: String) -> Any? { all[key] }
  override func string(forKey key: String) -> String? { object(forKey: key) as? String }
  override func data(forKey key: String) -> Data? { object(forKey: key) as? Data }
  override func set(_ value: Any?, forKey key: String) {
    let kept: (any Sendable)? = (value as? String) ?? (value as? Data)
    if value != nil, kept == nil { preconditionFailure("no support for this type") }
    store.withLock { $0[key] = kept }
  }
}
