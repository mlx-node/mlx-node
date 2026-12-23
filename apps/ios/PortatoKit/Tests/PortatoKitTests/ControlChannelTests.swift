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

/// A value that a test changes while the code under test reads it.
final class Bit: Sendable {
  private let state: Mutex<Bool>
  var value: Bool {
    get { state.withLock { $0 } }
    set { state.withLock { $0 = newValue } }
  }

  init(_ value: Bool) { state = Mutex(value) }
}

@Suite struct ControlChannelTests {
  private struct Bench {
    let clock = ManualClock()
    let dials: Dials<FakeLink>
    let channel: ControlChannel
    let states = Recorder<LinkState>()
    let network: AsyncStream<Void>.Continuation
    /// What the host's last ping said about views.
    let bit: Bit

    init(
      _ links: [Result<FakeLink, LinkFailure>], path: LinkPath = .direct,
      direct: Dials<FakeLink>? = nil, drawsUi: Bool = false
    ) async {
      let dials = Dials(links)
      let (changes, network) = AsyncStream<Void>.makeStream()
      let bit = Bit(drawsUi)
      self.dials = dials
      self.network = network
      self.bit = bit
      channel = ControlChannel(
        source: ControlChannel.Source(
          open: { () async throws(LinkFailure) in (try await dials.next(), path) },
          openDirect: { try? await direct?.next() }, drawsUi: { bit.value }),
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

  @Test func asksForViewsOnlyFromAHostThatBuildsThem() async throws {
    for drawsUi in [false, true] {
      let link = FakeLink()
      let bench = await Bench([.success(link)], drawsUi: drawsUi)
      let conversation = Recorder<JSON>().follow(await bench.channel.stream(.conversation("c1")))
      let host = Recorder<JSON>().follow(await bench.channel.stream(.host))
      let opened = try await link.message("chat")
      let other = try await link.message("chat", 1)
      let (chat, all) = opened.scope == "conversation" ? (opened, other) : (other, opened)
      #expect(chat.ui == (drawsUi ? 1 : nil) && all.scope == "host" && all.ui == nil)
      conversation.cancel()
      host.cancel()
    }
  }

  /// The first ping can come before the host knows that it builds views: a later one says so.
  @Test func asksForViewsWhenALaterPingSaysTheHostBuildsThem() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    let conversation = Recorder<JSON>().follow(await bench.channel.stream(.conversation("c1")))
    let first = try await link.message("chat")
    #expect(first.ui == nil)
    bench.bit.value = true
    try await bench.clock.pass(ControlChannel.refreshEvery)
    let gone = try await link.message("unsubscribe")
    let again = try await link.message("chat", 1)
    #expect(gone.id == first.id && again.ui == 1 && again.conversationId == "c1")
    conversation.cancel()
  }

  /// A stream of Personal has no views, also when a later ping says that the host builds them.
  @Test func asksForNoViewsOfPersonal() async throws {
    for drawsUi in [true, false] {
      let link = FakeLink()
      let bench = await Bench([.success(link)], drawsUi: drawsUi)
      let personal = Recorder<JSON>().follow(await bench.channel.stream(.conversation("p1", views: false)))
      let opened = try await link.message("chat")
      #expect(opened.conversationId == "p1" && opened.object?["ui"] == nil)
      let chat = Recorder<JSON>().follow(await bench.channel.stream(.conversation("c1")))
      #expect(try await link.message("chat", 1).ui == (drawsUi ? 1 : nil))
      if !drawsUi {
        bench.bit.value = true
        try await bench.clock.pass(ControlChannel.refreshEvery)
        #expect(try await link.message("chat", 2).ui == 1)
      }
      #expect(link.sent.count { $0.conversationId == "p1" } == 1)
      personal.cancel()
      chat.cancel()
    }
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

    // So does a conversation that opens during the move: the host must hear it on the new link first.
    let busy = FakeLink()
    ways.add(.success(busy))
    try await bench.clock.pass(ControlChannel.refreshEvery)
    let first = try await busy.message("chat")
    let second = Recorder<JSON>()
    let opened = second.follow(await bench.channel.stream(.conversation("d")))
    _ = try await relay.message("chat", 1)
    busy.say(["kind": "chat", "id": first.id, "event": ["type": "sync"]])
    try await eventually("the end of the move") { busy.isClosed }
    #expect(!relay.isClosed && bench.states.values.last == .online(.relay) && events.values.isEmpty)
    opened.cancel()
    _ = try await relay.message("unsubscribe")

    ways.add(.success(direct))
    try await bench.clock.pass(ControlChannel.refreshEvery)
    let reader = try await direct.message("chat")
    #expect(reader.conversationId == "c")

    // The host ends an open edit with the last reader, so the relay stays in use until the conversation came.
    let old = try await relay.message("chat")
    relay.say(["kind": "chat", "id": old.id, "event": ["type": "state"]])
    try await eventually("an event on the relay") { events.values == [["type": "state"]] }
    let early = bench.start("GET", "/api/y", nil)
    let asked = try await relay.message("call", 1)
    relay.say(["kind": "response", "id": asked.id, "response": ["ok": true, "status": 200, "body": "early"]])
    #expect(try await early.value == "early")
    #expect(!relay.isClosed && bench.states.values.last == .online(.relay))
    direct.say(["kind": "chat", "id": reader.id, "event": ["type": "sync"]])
    try await eventually("direct") { bench.states.values.last == .online(.direct) }
    direct.say(["kind": "chat", "id": reader.id, "event": ["type": "ops"]])
    try await eventually("the events") { events.values.suffix(2) == [["type": "sync"], ["type": "ops"]] }
    #expect(relay.isClosed && !direct.isClosed && bench.dials.count == 1)
    #expect(!bench.states.values.contains { if case .offline = $0 { true } else { false } })

    await bench.channel.pause()
    #expect(direct.isClosed)
  }

  @Test func aDirectWayThatStaysSilentKeepsTheRelay() async throws {
    let relay = FakeLink()
    let silent = FakeLink()
    let late = FakeLink()
    let ways = Dials<FakeLink>([.success(silent), .success(late)])
    let bench = await Bench([.success(relay)], path: .relay, direct: ways)
    let events = Recorder<JSON>()
    _ = events.follow(await bench.channel.stream(.conversation("c")))
    try await eventually("online") { bench.states.values.last == .online(.relay) }
    try await bench.clock.pass(ControlChannel.directAfter)
    _ = try await silent.message("chat")
    try await bench.clock.pass(ControlChannel.checkLimit)
    try await eventually("the end of the try") { silent.isClosed }
    let reader = try await relay.message("chat")
    relay.say(["kind": "chat", "id": reader.id, "event": ["type": "sync"]])
    try await eventually("an event on the relay") { events.values == [["type": "sync"]] }
    #expect(!relay.isClosed && bench.dials.count == 1 && bench.states.values.last == .online(.relay))

    // A pause in the middle of a try closes both.
    try await bench.clock.pass(ControlChannel.refreshEvery)
    _ = try await late.message("chat")
    await bench.channel.pause()
    #expect(relay.isClosed && late.isClosed)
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

  @Test func picturesHaveTheirStreamAndMoreTime() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let events = Recorder<JSON>()
    let reading = events.follow(await bench.channel.stream(.images))
    let sent = try await link.message("images")
    link.say(["kind": "images", "id": sent.id, "event": ["jobs": []]])
    try await eventually("the event") { events.values == [["jobs": []]] }
    let run = bench.start("POST", "/api/images/run", [:])
    _ = try await link.message("call")
    try await eventually("the longer limit") { bench.clock.waits.contains(ControlChannel.pictureLimit) }
    run.cancel()
    reading.cancel()
    _ = try await link.message("unsubscribe")
  }

  /// The computer drops a message whose call ends too early.
  @Test(arguments: [("prompt", ControlChannel.agentLimit), ("jobs/preview", ControlChannel.lookLimit)])
  func slowCallsOfPersonalHaveMoreTime(route: String, limit: Duration) async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let call = bench.start("POST", "/api/personal/\(route)", [:])
    _ = try await link.message("call")
    try await eventually("the longer limit") { bench.clock.waits.contains(limit) }
    call.cancel()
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
    let read = bench.start("GET", "/api/x", nil)
    _ = try await first.message("call")
    // A read does not hold the link.
    await channel.pause()
    await #expect(throws: RemoteError.disconnected) { try await read.value }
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

  /// A message that was sent as the phone went away: its answer still comes, and the computer sees that nobody reads.
  @Test func pauseWaitsForAChange() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    let events = Recorder<JSON>()
    _ = events.follow(await bench.channel.stream(.host))
    let stream = try await link.message("chat")
    let channel = bench.channel
    let read = bench.start("GET", "/api/x", nil)
    _ = try await link.message("call")
    let change = bench.start("POST", "/api/x", nil)
    let call = try await link.message("call", 1)
    let pause = Task { await channel.pause() }
    #expect(try await link.message("unsubscribe").id == stream.id)
    #expect(!link.isClosed)
    link.say(["kind": "response", "id": call.id, "response": ["ok": true, "status": 200, "body": ["b": 2]]])
    #expect(try await change.value == ["b": 2])
    await pause.value
    #expect(link.isClosed && !events.isOver)
    await #expect(throws: RemoteError.disconnected) { try await read.value }
  }

  /// The phone goes away while the message with a large file is still being written.
  @Test func pauseWaitsForAChangeThatIsNotWritten() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let channel = bench.channel
    let change = bench.start("POST", "/api/x", ["file": .string(String(repeating: "\"", count: 20_000_000))])
    try await Task.sleep(for: .milliseconds(20))
    let pause = Task { await channel.pause() }
    let call = try await link.message("call")
    link.say(["kind": "response", "id": call.id, "response": ["ok": true, "status": 200, "body": ["b": 2]]])
    #expect(try await change.value == ["b": 2])
    await pause.value
    #expect(link.isClosed)
  }

  @Test func pauseDoesNotWaitForLong() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    try await online(bench)
    let channel = bench.channel
    let change = bench.start("POST", "/api/x", nil)
    _ = try await link.message("call")
    let pause = Task { await channel.pause() }
    try await bench.clock.pass(ControlChannel.pauseLimit)
    await pause.value
    await #expect(throws: RemoteError.unknownOutcome) { try await change.value }
    #expect(link.isClosed)
  }

  @Test func theAppComesBackWhileAPauseWaits() async throws {
    let link = FakeLink()
    let bench = await Bench([.success(link)])
    let events = Recorder<JSON>()
    _ = events.follow(await bench.channel.stream(.host))
    let old = try await link.message("chat")
    let channel = bench.channel
    let change = bench.start("POST", "/api/x", nil)
    let call = try await link.message("call")
    let pause = Task { await channel.pause() }
    _ = try await link.message("unsubscribe")
    // One that opens now waits for the app too.
    let other = Recorder<JSON>()
    _ = other.follow(await channel.stream(.images))
    #expect(!link.sent.contains { $0.kind.string == "images" })
    await channel.start()
    await pause.value
    #expect(!link.isClosed && bench.dials.count == 1)
    let new = try await link.message("chat", 1)
    let images = try await link.message("images")
    #expect(new.id != old.id)
    link.say(["kind": "chat", "id": old.id, "event": ["n": 1]])
    link.say(["kind": "chat", "id": new.id, "event": ["n": 2]])
    link.say(["kind": "images", "id": images.id, "event": ["n": 3]])
    try await eventually("the events") { events.values == [["n": 2]] && other.values == [["n": 3]] }
    // The lists are read again, because their events were missed.
    try await eventually("the states") { bench.states.values.suffix(2) == [.connecting, .online(.direct)] }
    #expect(bench.states.values.count(where: \.isOnline) == 2)
    link.say(["kind": "response", "id": call.id, "response": ["ok": true, "status": 200, "body": ["b": 2]]])
    #expect(try await change.value == ["b": 2])
    await channel.pause()
    #expect(link.isClosed)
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
