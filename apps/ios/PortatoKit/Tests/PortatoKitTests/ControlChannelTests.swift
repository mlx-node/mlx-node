import Foundation
import Synchronization
import Testing

@testable import PortatoKit

/// Gives the links of a test one after the other. A dial without one waits until it is cancelled.
final class Dials<Link: Sendable>: Sendable {
  private let state: Mutex<(left: [Result<Link, LinkFailure>], count: Int)>
  var count: Int { state.withLock { $0.count } }

  init(_ links: [Result<Link, LinkFailure>]) { state = Mutex((links, 0)) }

  func add(_ link: Result<Link, LinkFailure>) { state.withLock { $0.left.append(link) } }

  func next() async throws(LinkFailure) -> Link {
    let next = state.withLock { state -> Result<Link, LinkFailure>? in
      state.count += 1
      return state.left.isEmpty ? nil : state.left.removeFirst()
    }
    if let next { return try next.get() }
    _ = try? await Latch<Void>().value()
    throw LinkFailure(problem: .unreachable)
  }
}

@Suite struct ControlChannelTests {
  private struct Bench {
    let clock = ManualClock()
    let dials: Dials<FakeLink>
    let channel: ControlChannel
    let states = Recorder<LinkState>()
    let network: AsyncStream<Void>.Continuation

    init(
      _ links: [Result<FakeLink, LinkFailure>], path: LinkPath = .direct,
      direct: Dials<FakeLink>? = nil
    ) async {
      let dials = Dials(links)
      let (changes, network) = AsyncStream<Void>.makeStream()
      self.dials = dials
      self.network = network
      channel = ControlChannel(
        source: ControlChannel.Source(
          open: { () async throws(LinkFailure) in (try await dials.next(), path) },
          openDirect: { try? await direct?.next() }),
        clock: clock, networkChanges: { changes })
      _ = states.follow(await channel.states())
      await channel.start()
    }

    func start(_ method: String, _ path: String, _ body: JSON?) -> Task<JSON, any Error> {
      let channel = channel
      return Task { try await channel.call(method, path, body) }
    }
  }

  private static func fails(_ problem: LinkProblem) -> Result<FakeLink, LinkFailure> {
    .failure(LinkFailure(problem: problem))
  }

  private func online(_ bench: Bench) async throws {
    try await eventually("online") { bench.states.values.last == .online(.direct) }
  }

  private func problem(_ state: LinkState?) -> LinkProblem? {
    if case .offline(let problem, _) = state { problem } else { nil }
  }

  @Test func callAndRefusal() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let body = bench.start("POST", "/api/x", ["a": 1])
    let sent = try await link.message("call")
    #expect(sent.call == ["method": "POST", "path": "/api/x", "body": ["a": 1]])
    link.say(["kind": "response", "id": sent.id, "response": ["ok": true, "status": 200, "body": ["b": 2]]])
    #expect(try await body.value == ["b": 2])

    let refused = bench.start("GET", "/api/y", nil)
    let second = try await link.message("call", 1)
    #expect(second.call.object?["body"] == nil)
    link.say([
      "kind": "response", "id": second.id,
      "response": ["ok": false, "code": "E_CONFLICT", "message": "Busy.", "status": 409, "reason": "turn-running"],
    ])
    await #expect(
      throws: RemoteError.refused(message: "Busy.", code: "E_CONFLICT", reason: "turn-running", status: 409)
    ) {
      try await refused.value
    }
  }

  @Test func callsWhenTheLinkDrops() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let read = bench.start("GET", "/api/x", nil)
    let change = bench.start("POST", "/api/x", nil)
    _ = try await link.message("call", 1)
    link.end()
    await #expect(throws: RemoteError.disconnected) { try await read.value }
    await #expect(throws: RemoteError.unknownOutcome) { try await change.value }
    await #expect(throws: RemoteError.disconnected) { try await bench.channel.call("POST", "/api/x", nil) }
    #expect(problem(bench.states.values.last) == .unreachable)
  }

  @Test func callDeadline() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let read = bench.start("GET", "/api/x", nil)
    let call = try await link.message("call")
    try await bench.clock.pass(ControlChannel.callLimit)
    #expect(try await link.message("cancel").id == call.id)
    try await bench.clock.pass(ControlChannel.withdrawLimit)
    await #expect(throws: RemoteError.timeout) { try await read.value }
  }

  @Test func cancelledCallStillTakesItsAnswer() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let change = bench.start("POST", "/api/x", nil)
    let call = try await link.message("call")
    change.cancel()
    #expect(try await link.message("cancel").id == call.id)
    link.say(["kind": "response", "id": call.id, "response": ["ok": true, "status": 200, "body": "done"]])
    #expect(try await change.value == "done")
  }

  @Test func streamsComeBack() async throws {
    let first = FakeLink()
    let second = FakeLink()
    let bench = await Bench([.success(first)])
    let events = Recorder<JSON>()
    let reading = events.follow(await bench.channel.stream(.conversation("c1")))
    let opened = try await first.message("chat")
    #expect(opened.scope == "conversation" && opened.conversationId == "c1")
    first.say(["kind": "chat", "id": opened.id, "event": ["type": "sync", "seq": 1]])
    try await eventually("the first event") { events.values.count == 1 }

    bench.dials.add(.success(second))
    first.end()
    try await bench.clock.pass(.seconds(1))
    let again = try await second.message("chat")
    #expect(again.id != opened.id && again.conversationId == "c1")
    second.say(["kind": "chat", "id": opened.id, "event": ["type": "old"]])
    second.say(["kind": "chat", "id": again.id, "event": ["type": "sync", "seq": 5]])
    try await eventually("the second event") { events.values.count == 2 }
    #expect(events.values.last?.seq == 5)

    reading.cancel()
    #expect(try await second.message("unsubscribe").id == again.id)
  }

  @Test func leavesTheRelayForTheDirectWay() async throws {
    let relay = FakeLink()
    let direct = FakeLink()
    let ways = Dials<FakeLink>([Self.fails(.unreachable)])
    let bench = await Bench([.success(relay)], path: .relay, direct: ways)
    let events = Recorder<JSON>()
    _ = events.follow(await bench.channel.stream(.conversation("c")))
    try await eventually("online") { bench.states.values.last == .online(.relay) }
    try await bench.clock.pass(ControlChannel.directAfter)
    try await eventually("the first try") { ways.count == 1 }
    #expect(!relay.isClosed)

    // A call that waits keeps its link.
    let late = FakeLink()
    ways.add(.success(late))
    let call = bench.start("POST", "/api/x", nil)
    let sent = try await relay.message("call")
    bench.network.yield()
    try await eventually("a direct link that came too early") { late.isClosed }
    relay.say([
      "kind": "response", "id": sent.id, "response": ["ok": true, "status": 200, "body": "done"],
    ])
    #expect(try await call.value == "done")

    ways.add(.success(direct))
    try await bench.clock.pass(ControlChannel.refreshEvery)
    let reader = try await direct.message("chat")
    #expect(reader.conversationId == "c")

    // The host ends an open edit with the last reader, so the relay stays until the conversation came on the new link.
    let early = bench.start("GET", "/api/y", nil)
    let asked = try await direct.message("call")
    direct.say([
      "kind": "response", "id": asked.id, "response": ["ok": true, "status": 200, "body": "early"],
    ])
    #expect(try await early.value == "early")
    #expect(!relay.isClosed)
    direct.say(["kind": "chat", "id": reader.id, "event": ["type": "sync"]])
    try await eventually("direct") { bench.states.values.last == .online(.direct) }
    direct.say(["kind": "chat", "id": reader.id, "event": ["type": "ops"]])
    try await eventually("the events") { events.values == [["type": "sync"], ["type": "ops"]] }
    #expect(relay.isClosed && !direct.isClosed && bench.dials.count == 1)
    #expect(!bench.states.values.contains { if case .offline = $0 { true } else { false } })

    await bench.channel.pause()
    #expect(direct.isClosed)
  }

  @Test func aDirectWayThatStaysSilentGivesUp() async throws {
    let relay = FakeLink()
    let direct = FakeLink()
    let again = FakeLink()
    let bench = await Bench(
      [.success(relay), .success(again)], path: .relay, direct: Dials<FakeLink>([.success(direct)]))
    let events = Recorder<JSON>()
    _ = events.follow(await bench.channel.stream(.conversation("c")))
    try await eventually("online") { bench.states.values.last == .online(.relay) }
    try await bench.clock.pass(ControlChannel.directAfter)
    _ = try await direct.message("chat")
    try await bench.clock.pass(ControlChannel.checkLimit)
    #expect(try await again.message("chat").conversationId == "c")
    #expect(relay.isClosed && direct.isClosed && bench.dials.count == 2)
    #expect(!bench.states.values.contains { if case .offline = $0 { true } else { false } })
    await bench.channel.pause()
  }

  @Test func liveEventsWithoutTheHostsOwnRemoteState() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    let events = Recorder<JSON>()
    _ = events.follow(await bench.channel.stream(.live))
    let watch = try await link.message("watch")
    #expect(watch.topic == "live")
    link.say(["kind": "live", "id": watch.id, "event": ["type": "remote"]])
    link.say(["kind": "live", "id": watch.id, "event": ["type": "runtime"]])
    try await eventually("an event") { !events.values.isEmpty }
    #expect(events.values == [["type": "runtime"]])
  }

  @Test func backoff() async throws {
    let link = FakeLink()
    let bench = await Bench(Array(repeating: Self.fails(.unreachable), count: 6) + [.success(link)])
    for delay in [1, 2, 4, 8, 15, 15] { try await bench.clock.pass(.seconds(delay)) }
    try await online(bench)
    #expect(bench.dials.count == 7)
    link.end()
    try await bench.clock.pass(.seconds(1))
  }

  @Test(arguments: [LinkProblem.notPaired, .identityChanged]) func onlyAPersonCanFix(problem: LinkProblem) async throws
  {
    let bench = await Bench([Self.fails(problem), .success(FakeLink())])
    try await eventually("offline") { bench.states.values.last == .offline(problem, retryAt: nil) }
    bench.clock.advance(by: .seconds(600))
    #expect(bench.dials.count == 1)
    await bench.channel.wake()
    try await online(bench)
  }

  /// The close code is the same for both, so the channel asks the host at once.
  @Test(arguments: [LinkProblem.controlOff, .sharingOff]) func hostTurnsSharingOff(problem: LinkProblem) async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link), Self.fails(problem)])
    try await online(bench)
    link.end(code: 1008)
    try await eventually("offline") { self.problem(bench.states.values.last) == problem }
    #expect(!bench.states.values.contains { self.problem($0) == .unreachable })
    try await bench.clock.pass(.seconds(15))
  }

  @Test func silentLinkIsDropped() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    link.setAnswersPings(false)
    try await bench.clock.pass(ControlChannel.pingEvery)
    try await bench.clock.pass(ControlChannel.pongLimit)
    try await eventually("offline") { problem(bench.states.values.last) == .unreachable }
    #expect(link.isClosed)
  }

  @Test func wakeChecksAnOpenLink() async throws {
    let first = FakeLink()
    let bench = await Bench([.success(first), .success(FakeLink())])
    try await online(bench)
    await bench.channel.wake()
    #expect(!first.isClosed && bench.dials.count == 1)
    first.setAnswersPings(false)
    async let woken: Void = bench.channel.wake()
    try await bench.clock.pass(ControlChannel.checkLimit)
    await woken
    // At once, without the first second of the backoff.
    try await eventually("a new link") { bench.dials.count == 2 && bench.states.values.last == .online(.direct) }
  }

  @Test func networkChangeWakes() async throws {
    let bench = await Bench([Self.fails(.unreachable), .success(FakeLink())])
    try await eventually("offline") { problem(bench.states.values.last) == .unreachable }
    bench.network.yield()
    try await online(bench)
  }

  @Test func pauseStartStop() async throws {
    let first = FakeLink()
    let second = FakeLink()
    let bench = await Bench([.success(first), .success(second)])
    let events = Recorder<JSON>()
    _ = events.follow(await bench.channel.stream(.host))
    #expect(try await first.message("chat").scope == "host")
    let channel = bench.channel
    let change = bench.start("POST", "/api/x", nil)
    _ = try await first.message("call")
    await channel.pause()
    await #expect(throws: RemoteError.unknownOutcome) { try await change.value }
    #expect(first.isClosed)
    await #expect(throws: RemoteError.disconnected) { try await channel.call("GET", "/api/x", nil) }
    #expect(!events.isOver)
    await channel.start()
    #expect(try await second.message("chat").scope == "host")
    await channel.stop()
    try await eventually("the ends") { events.isOver && bench.states.isOver }
    await channel.start()
    #expect(bench.dials.count == 2)
    for await _ in await channel.stream(.host) { Issue.record("an event after stop") }
  }

  @Test func pauseDuringADial() async throws {
    let bench = await Bench([])
    try await eventually("a dial") { bench.dials.count == 1 }
    await bench.channel.pause()
    let link = FakeLink()
    bench.dials.add(.success(link))
    await bench.channel.start()
    try await online(bench)
    #expect(!link.isClosed)
  }
}
