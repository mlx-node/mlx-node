import CoreGraphics
import Foundation
import Synchronization
import Testing

@testable import PortatoKit

@Suite struct ThreadEventTests {
  private func state(_ events: [[String: JSON]]) -> ThreadState {
    var state = ThreadState()
    var seq = 0
    let sync: [String: JSON] = [
      "type": "sync", "conversation": ["id": "c1", "mode": "work", "modelId": "qwen"], "entries": [], "runs": [],
      "commands": [["name": "goal", "kind": "builtin", "description": "Work on a goal", "hint": "<goal>"]],
    ]
    for var event in [sync] + events {
      event["seq"] = .number(Double(seq))
      let isApplied = state.apply(.object(event))
      #expect(isApplied)
      seq += 1
    }
    return state
  }

  @Test func liveWorkReplacesTheOldOne() {
    let state = state([
      ["type": "activity", "live": ["stoppedByYou": ["old"]]],
      ["type": "activity", "live": [
        "helpers": [["childId": "a", "turns": 2, "toolCalls": 5, "contextPct": 41.5, "at": 1000, "now": ["kind": "tool", "title": "ls"]]],
        "agents": [["childId": "a2", "run": nil, "attempts": ["a"], "stopping": true, "messages": "no-address"]],
      ]],
    ])
    #expect(state.live.helpers["a"]?.doing == .tool("ls"))
    #expect(state.live.agent("a")?.childId == "a2" && state.live.agent("a2")?.messages == .noAddress)
    #expect(state.live.stoppedByPerson.isEmpty)
  }

  @Test func aStoredEndSaysThatTheAgentStoppedTheModel() {
    func mark(_ more: [String: JSON]) -> TurnEndMark? {
      let end: [String: JSON] = ["kind": "turn-end", "ts": 1, "stopReason": "end_turn"]
      guard case .turnEnd(let mark) = TranscriptEntry(.object(end.merging(more) { $1 })).body else { return nil }
      return mark
    }
    #expect(mark(["agentStopped": true])?.agentStopped == true)
    #expect(mark([:])?.agentStopped == false)
  }

  @Test func commandsGoWithTheAgent() {
    #expect(state([]).commands?.map(\.name) == ["goal"])
    #expect(state([["type": "commands", "commands": nil]]).commands == nil)
  }

  @Test func historyWorkStartsAndEnds() {
    let running = state([
      ["type": "compaction", "compaction": ["phase": "running", "startedAt": 5000]],
      ["type": "recap", "recap": ["startedAt": 6000]],
    ])
    #expect(running.compacting == Date(timeIntervalSince1970: 5) && running.recapping == Date(timeIntervalSince1970: 6))
    #expect(running.historyEnd == nil)
    let ended = state([
      ["type": "compaction", "compaction": ["phase": "running", "startedAt": 5000]],
      ["type": "compaction", "compaction": nil, "end": "stopped"],
      ["type": "rewind", "n": 3, "end": ["outcome": "partial", "mode": "all", "restored": 2, "entry": 4, "failed": ["a.txt"], "failedMore": 1]],
    ])
    #expect(!ended.isCompacting && ended.historyEnd == HistoryEnd(work: .compact, outcome: "stopped", seq: 2))
    #expect(ended.rewindEnd?.number == 3 && ended.rewindEnd?.failed == ["a.txt"] && ended.rewindEnd?.mode == .all)
  }

  @Test func anAgentViewWaitsForItsList() {
    var feed = AgentFeed(childId: "a")
    feed.receive(["ops": [["op": "push", "entry": ["kind": "assistant", "ts": 2, "text": "second"]]]])
    #expect(feed.entries.isEmpty && feed.phase == .loading)
    feed.begin([TranscriptEntry(["kind": "user", "ts": 1, "text": "first"])], isLive: true)
    #expect(feed.entries.count == 2 && feed.phase == .live)
    feed.receive(["ops": [["op": "text", "index": 1, "append": "!"]]])
    #expect(feed.entries[1].body == .assistant(text: "second!"))
    feed.receive(["ops": [], "stored": [["kind": "user", "ts": 1, "text": "first"]]])
    #expect(feed.entries.count == 1 && feed.phase == .ended)
  }

  // MARK: Attachments

  @Test func textFiles() async throws {
    #expect(Attachment.numberedBytes("") == 0)
    #expect(Attachment.numberedBytes("ab\r\nc\n") == (2 + 4) + (1 + 4) + 1)
    #expect(Attachment.numberedBytes("ab\nc") == (2 + 4) + (1 + 4) + 1)
    #expect(Attachment.safeName("/a/b \"c\".txt") == "b _c_.txt" && Attachment.safeName("..") == "file")
    let read = try await Attachment.fit(Data("\u{FEFF}hello".utf8), name: "a.txt", seesImages: false)
    #expect(read == .inside(.text(name: "a.txt", text: "hello")))
    for (data, reason) in [
      (Data([0x61, 0, 0x62]), Upload.Reason.kind), (Data([0xFF, 0xFE, 0x61]), .kind),
      (Data(repeating: 0x61, count: 20_000), .long),
    ] {
      #expect(try await Attachment.fit(data, name: "a", seesImages: true) == .outside(reason))
    }
  }

  private func pdf(pages: Int) -> Data {
    let data = NSMutableData()
    var box = CGRect(x: 0, y: 0, width: 600, height: 800)
    let context = CGContext(consumer: CGDataConsumer(data: data)!, mediaBox: &box, nil)!
    for _ in 0..<pages {
      context.beginPDFPage(nil)
      context.fill(CGRect(x: 10, y: 10, width: 100, height: 100))
      context.endPDFPage()
    }
    context.closePDF()
    return data as Data
  }

  @Test func pdfPagesGoAsPictures() async throws {
    let read = try await Attachment.fit(pdf(pages: 2), name: "a.pdf", seesImages: true)
    guard case .inside(.pdf(let name, let pages)) = read else { return #expect(Bool(false), "not a PDF") }
    #expect(name == "a.pdf" && pages.count == 2 && pages.allSatisfy { $0.starts(with: [0xFF, 0xD8]) })
    #expect(Attachment.pageSize(600, 800) == CGSize(width: 886, height: 1182))
    #expect(try await Attachment.fit(pdf(pages: 20), name: "a.pdf", seesImages: true) != .outside(.long))
    #expect(try await Attachment.fit(pdf(pages: 21), name: "a.pdf", seesImages: true) == .outside(.long))
    await #expect(throws: AttachRefusal.self) {
      try await Attachment.fit(pdf(pages: 1), name: "a.pdf", seesImages: false)
    }
  }

  // MARK: Views

  private static let host = SavedHost(
    id: "h", name: "Mac", addresses: [], port: 1, fingerprint: "f", identityPublicKeyPem: "", deviceKind: nil,
    hasRelay: false, pairedAt: .now)

  private static func text(_ index: Double, _ more: String) -> JSON {
    ["op": "text", "index": .number(index), "append": .string(more)]
  }

  /// Follows a conversation whose stream starts with `sync`, and gives the way to send it the next events.
  @MainActor private func follow(_ sync: JSON) async throws -> (ThreadStore, ConversationStream, Task<Void, Never>) {
    let channel = ConversationStream(sync)
    let thread = HostSession(host: Self.host, channel: channel).thread("c")
    let following = Task { await thread.follow() }
    try await until("loaded") { thread.state.isLoaded }
    return (thread, channel, following)
  }

  @MainActor private func until(_ what: String, _ condition: @MainActor () -> Bool) async throws {
    for _ in 0..<2_000 where !condition() { try await Task.sleep(for: .milliseconds(1)) }
    #expect(condition(), "\(what)")
  }

  private static let entries: JSON = [["kind": "user", "ts": 1, "text": "Hi"], ["kind": "assistant", "ts": 2, "text": "Look:"]]

  private static let view: [JSON] = [
    [
      "op": "fence", "e": 1, "f": 0,
      "meta": ["kind": "inline", "status": "streaming", "head": "<Text>", "roots": ["0"], "errors": []],
    ],
    ["op": "node", "e": 1, "f": 0, "node": ["id": "0", "tag": "Text", "props": [:], "text": "Hi"]],
  ]

  @MainActor @Test func aViewOnlyEventLeavesTheRowsAlone() async throws {
    let (thread, channel, following) = try await follow([
      "type": "sync", "seq": 0, "conversation": ["id": "c", "mode": "chat"], "entries": Self.entries, "ui": [],
    ])
    defer { following.cancel() }
    let before = thread.state
    channel.say(["type": "ops", "seq": 1, "ops": [], "ui": .array(Self.view)])
    try await until("the view") { thread.ui.fences(1).first?.nodes["0"]?.text == "Hi" }
    #expect(thread.state == before && thread.words(of: 1) == nil)

    // Words that come with a change of the view still take the fast path.
    let more: JSON = ["op": "text", "e": 1, "f": 0, "id": "0", "append": " there"]
    channel.say(["type": "ops", "seq": 2, "ops": [Self.text(1, " a view")], "ui": [more]])
    try await until("the words") { thread.words(of: 1) == "Look: a view" }
    #expect(thread.state == before && thread.ui.fences(1).first?.nodes["0"]?.text == "Hi there")

    // The numbers stay in order: the next event after the view-only ones applies.
    channel.say(["type": "ops", "seq": 3, "ops": [["op": "context", "used": 9]]])
    try await until("the whole state") { thread.state.contextUsed == 9 }
    #expect(thread.state.entries[1].words == "Look: a view" && thread.words(of: 1) == nil)

    // A new stream starts from its sync, views included.
    channel.say(["type": "sync", "seq": 0, "conversation": ["id": "c", "mode": "chat"], "entries": Self.entries])
    try await until("no view") { thread.ui.entries.isEmpty }
  }

  @MainActor @Test func aStreamWithoutViewsWorksAsBefore() async throws {
    let (thread, channel, following) = try await follow([
      "type": "sync", "seq": 0, "conversation": ["id": "c", "mode": "chat"], "entries": Self.entries,
    ])
    defer { following.cancel() }
    let before = thread.state
    channel.say(["type": "ops", "seq": 1, "ops": [Self.text(1, " more")]])
    try await until("the words") { thread.words(of: 1) == "Look: more" }
    #expect(thread.state == before)
    channel.say(["type": "runs", "seq": 2, "runs": [], "ops": [Self.text(1, "!")]])
    try await until("the runs") { thread.state.entries[1].words == "Look: more!" }
    #expect(thread.ui.entries.isEmpty && thread.ui.fences(1).isEmpty)
  }

  private static let controls: JSON = [
    "type": "sync", "seq": 0, "conversation": ["id": "c", "mode": "chat"], "entries": Self.entries,
    "ui": [
      [
        "e": 1,
        "fences": [
          [
            "f": 0,
            "meta": [
              "kind": "inline", "status": "settled", "head": "<Slider", "roots": ["s", "b"], "errors": [],
              "key": "1:0:k",
            ],
            "nodes": [
              ["id": "s", "tag": "Slider", "props": ["bind": "n"]],
              ["id": "b", "tag": "Button", "props": ["send": "Book 4"], "text": "Book"],
            ],
            "live": ["values": ["n": 4], "sent": [], "echo": [:]],
          ]
        ],
      ]
    ],
  ]

  /// The person moves the slider and presses Book while the value is on its way.
  private static let book7: JSON = ["id": "b", "tag": "Button", "props": ["send": "Book 7"], "text": "Book"]

  /// `button`: the Button in the view that the host draws from the new value.
  @MainActor private func press(
    _ answer: Result<JSON, RemoteError>, viewFirst: Bool = false, button: JSON = book7
  ) async throws -> (ThreadStore, ConversationStream) {
    let (thread, channel, following) = try await follow(Self.controls)
    defer { following.cancel() }
    channel.holdsInputs()
    let ref = UiFenceRef(entry: 1, ordinal: 0, key: "1:0:k")
    thread.ui.input(ref, name: "n", value: 7)
    try await until("the value on its way") { channel.held == 1 }
    let press = Task { try await thread.sendUi("Book 4", UiEvent(ref, node: "b", kind: .send)) }
    func pause() async throws { for _ in 0..<20 { try await Task.sleep(for: .milliseconds(1)) } }
    func view() {
      let live: JSON = ["values": ["n": 7], "sent": [], "echo": .object([thread.ui.client: 1])]
      channel.say([
        "type": "ops", "seq": 1, "ops": [],
        "ui": [
          ["op": "node", "e": 1, "f": 0, "node": button],
          ["op": "live", "e": 1, "f": 0, "live": live],
        ],
      ])
    }
    try await pause()
    #expect(channel.calls == ["input"], "the press waits for the value")
    if viewFirst {
      view()
      try await pause()
      #expect(channel.calls == ["input"], "the press waits for the answer to the value")
    }
    channel.answerInput(answer)
    if case .success = answer, !viewFirst { view() }
    try await press.value
    return (thread, channel)
  }

  @MainActor @Test func aPressGoesAfterTheValueItShows() async throws {
    for viewFirst in [false, true] {
      let (_, channel) = try await press(.success([:]), viewFirst: viewFirst)
      #expect(channel.calls == ["input", "prompt"])
      #expect(channel.bodies.last?.text == "Book 7" && channel.bodies.last?.uiEvent.key == "1:0:k")
    }
  }

  /// The new value can take the action away: a `send` that starts with "/" draws the Button disabled with no `send`.
  @MainActor @Test func aPressThatTheValueTookAwayDoesNotGo() async throws {
    let buttons: [JSON] = [
      ["id": "b", "tag": "Button", "props": ["disabled": true], "text": "Book"],
      ["id": "b", "tag": "Button", "props": ["send": "Book 7"], "text": "Book", "hidden": true],
      ["id": "b", "tag": "Button", "props": ["send": ""], "text": ""],
    ]
    for button in buttons {
      let (_, channel) = try await press(.success([:]), button: button)
      #expect(channel.calls == ["input"], "\(button)")
    }
  }

  @MainActor @Test func aPressAfterARefusedValueDoesNotGo() async throws {
    let refusal = RemoteError.refused(message: "The answer changed.", code: "E_CONFLICT", reason: nil, status: 409)
    let (thread, channel) = try await press(.failure(refusal))
    #expect(channel.calls == ["input"])
    #expect(thread.ui.fences(1).first?.live?.values["n"] == 4 && thread.ui.problem(1, key: "1:0:k") != nil)
  }

  @Test func growthStillMatchesAnEventWithAView() {
    let old = Self.entries.array.map(TranscriptEntry.init)
    var next = old
    next.apply([Self.text(1, " more")])
    let event: JSON = ["type": "ops", "seq": 4, "ops": [Self.text(1, " more")], "ui": .array(Self.view)]
    #expect(old.growth(to: next, by: event)?.text == "Look: more")
    #expect(old.growth(to: old, by: ["type": "ops", "seq": 4, "ops": [], "ui": .array(Self.view)]) == nil)
  }
}

/// One conversation stream that a test writes to.
private final class ConversationStream: HostChannel {
  private struct Inputs {
    var holds = false
    var waiting: [CheckedContinuation<Result<JSON, RemoteError>, Never>] = []
  }

  private let sync: JSON
  private let events = Mutex<AsyncStream<JSON>.Continuation?>(nil)
  private let log = Mutex<[(name: String, body: JSON)]>([])
  private let inputs = Mutex(Inputs())

  init(_ sync: JSON) { self.sync = sync }

  func say(_ event: JSON) { events.withLock { _ = $0?.yield(event) } }

  /// The last part of each path that the phone called, in order.
  var calls: [String] { log.withLock { $0.map(\.name) } }
  var bodies: [JSON] { log.withLock { $0.map(\.body) } }
  var held: Int { inputs.withLock { $0.waiting.count } }

  /// The values that the phone sets wait for ``answerInput(_:)``.
  func holdsInputs() { inputs.withLock { $0.holds = true } }

  func answerInput(_ answer: Result<JSON, RemoteError>) {
    inputs.withLock { $0.waiting.removeFirst() }.resume(returning: answer)
  }

  func states() async -> AsyncStream<LinkState> { AsyncStream { _ in } }
  func start() async {}
  func pause() async {}
  func stop() async {}
  func wake() async {}
  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    let name = String(path.split(separator: "/").last ?? "")
    log.withLock { $0.append((name, body ?? nil)) }
    guard name == "input", inputs.withLock({ $0.holds }) else { return [:] }
    let answer = await withCheckedContinuation { waiting in inputs.withLock { $0.waiting.append(waiting) } }
    return try answer.get()
  }
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON> {
    guard case .conversation = topic else { return AsyncStream { _ in } }
    return AsyncStream { continuation in
      continuation.yield(sync)
      events.withLock { $0 = continuation }
    }
  }
}
