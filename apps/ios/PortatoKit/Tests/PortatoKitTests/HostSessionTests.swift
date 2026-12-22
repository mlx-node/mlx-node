import Foundation
import Synchronization
import Testing

@testable import PortatoKit

/// Keeps the calls and answers each from a table.
private final class FakeChannel: HostChannel {
  private let answers: [String: JSON]
  private let sent = Mutex<[(path: String, body: JSON?)]>([])
  private let host: AsyncStream<JSON>
  let hostEvents: AsyncStream<JSON>.Continuation

  private let sync: JSON?
  private let conversation = Mutex<AsyncStream<JSON>.Continuation?>(nil)
  let isOffline = Mutex(false)
  /// A call waits while this is true.
  let isSlow = Mutex(false)
  /// The next call fails with this.
  let fails = Mutex<RemoteError?>(nil)

  private let links: AsyncStream<LinkState>
  let link: AsyncStream<LinkState>.Continuation

  /// `sync` is the first event of each conversation.
  init(_ answers: [String: JSON], sync: JSON? = nil) {
    self.answers = answers
    self.sync = sync
    (host, hostEvents) = AsyncStream<JSON>.makeStream()
    (links, link) = AsyncStream<LinkState>.makeStream()
  }

  var calls: [(path: String, body: JSON?)] { sent.withLock { $0 } }

  /// The next event of the open conversation.
  func say(_ event: JSON) { conversation.withLock { _ = $0?.yield(event) } }

  func states() async -> AsyncStream<LinkState> { links }
  func start() async {}
  func pause() async {}
  func stop() async {}
  func wake() async {}
  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    while isSlow.withLock({ $0 }) { try? await Task.sleep(for: .milliseconds(1)) }
    if isOffline.withLock({ $0 }) { throw .disconnected }
    if let error = fails.withLock({ error in defer { error = nil }; return error }) { throw error }
    sent.withLock { $0.append((path, body)) }
    for (suffix, answer) in answers where path.hasSuffix(suffix) { return answer }
    throw .refused(message: "No such route.", code: "E_NOT_FOUND", reason: nil, status: 404)
  }
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON> {
    guard topic != .host else { return host }
    return AsyncStream { events in
      guard let sync else { return events.finish() }
      events.yield(sync)
      conversation.withLock { $0 = events }
    }
  }
}

@MainActor @Suite struct HostSessionTests {
  private static let host = SavedHost(
    id: "h", name: "Mac", addresses: [], port: 1, fingerprint: "f", identityPublicKeyPem: "",
    deviceKind: nil, hasRelay: false, pairedAt: .now)

  /// Creates the conversation on a host whose Settings have `start` and returns the bodies of its calls.
  private func create(_ new: NewConversation, start: PermissionMode) async throws -> [(path: String, body: JSON?)] {
    let channel = FakeChannel([
      "/permission-mode": ["mode": .string(new.permissionMode.rawValue)],
      "/conversations": ["conversation": ["id": "c", "mode": "work"]],
    ])
    let session = HostSession(host: Self.host, channel: channel)
    session.start()
    channel.hostEvents.yield(["type": "state", "state": ["permissionDefault": .string(start.rawValue)]])
    for _ in 0..<2_000 where session.state == nil { try await Task.sleep(for: .milliseconds(1)) }
    #expect(session.state?.permissionDefault == start)
    _ = try await session.create(new)
    await session.stop()
    return channel.calls
  }

  /// Gives the session a state of the link and waits until it has it.
  private func go(_ state: LinkState, _ channel: FakeChannel, _ session: HostSession) async throws {
    channel.link.yield(state)
    try await eventually("\(state)") { await session.link == state }
  }

  @Test func aReturnToTheAppSaysNothingForFiveSeconds() async throws {
    let clock = ManualClock(), channel = FakeChannel([:])
    let session = HostSession(host: Self.host, channel: channel, clock: clock)
    session.start()
    try await go(.online(.direct), channel, session)
    await session.pause()
    try await go(.connecting, channel, session)
    clock.advance(by: .seconds(600))
    #expect(clock.waits.isEmpty)
    await session.resume()
    try await go(.offline(.unreachable, retryAt: nil), channel, session)
    try await go(.connecting, channel, session)
    #expect(!session.tellsLinkIsDown)
    try await clock.pass(HostSession.lateAfter)
    try await eventually("the line") { await session.tellsLinkIsDown }
    #expect(session.linkProblem == .unreachable)
    try await go(.online(.direct), channel, session)
    #expect(!session.tellsLinkIsDown)
    await session.stop()
  }

  @Test func aLinkThatComesBackInTimeSaysNothing() async throws {
    let clock = ManualClock(), channel = FakeChannel([:])
    let session = HostSession(host: Self.host, channel: channel, clock: clock)
    session.start()
    try await go(.offline(.unreachable, retryAt: nil), channel, session)
    try await eventually("the wait") { clock.waits == [HostSession.lateAfter] }
    clock.advance(by: .seconds(4))
    try await go(.online(.direct), channel, session)
    try await eventually("no wait") { clock.waits.isEmpty }
    clock.advance(by: .seconds(4))
    #expect(!session.tellsLinkIsDown)
    try await go(.offline(.sharingOff, retryAt: nil), channel, session)
    #expect(session.tellsLinkIsDown)
    await session.stop()
  }

  /// The state of Personal comes in the events of the computer, so no page has to ask for it.
  @Test func theComputerSaysWhatPersonalDoes() async throws {
    let channel = FakeChannel(["/personal/jobs": ["jobs": []]])
    let session = HostSession(host: Self.host, channel: channel)
    session.start()
    channel.hostEvents.yield([
      "type": "personal", "state": ["on": true, "isSetUp": true, "needs": 2, "rev": ["jobs": 4], "agentName": "Ada"],
    ])
    try await eventually("the count") { await session.personal.needs == 2 }
    let page = Task { await session.personal.use(.jobs) }
    try await eventually("the jobs") { await session.personal.jobs != nil }
    #expect(session.personal.state?.agentName == "Ada" && session.state == nil)
    #expect(!channel.calls.contains { $0.path == "/api/personal/state" })
    page.cancel()
    await session.stop()
  }

  @Test func aChatHasNoPermissionMode() async throws {
    let calls = try await create(NewConversation(place: .chat, text: "Hi"), start: .auto)
    #expect(calls.count == 1)
    #expect(calls[0].body == ["mode": "chat", "text": "Hi"])
  }

  @Test func theDefaultModeNeedsNoPick() async throws {
    let calls = try await create(
      NewConversation(place: .folder("/a"), text: "Go", permissionMode: .auto), start: .auto)
    #expect(calls.count == 1)
    #expect(calls[0].body?.shownMode == "auto")
    #expect(calls[0].body?.draft.string != nil)
  }

  @Test func aHigherModeNamesItsPlace() async throws {
    let calls = try await create(
      NewConversation(place: .folder("/a"), text: "Go", permissionMode: .auto, temp: "/tmp"), start: .ask)
    #expect(calls.count == 2)
    #expect(calls[0].body == ["mode": "auto", "up": true, "cwd": "/a", "temp": "/tmp"])
    let draft = try #require(calls[1].body?.draft.string)
    #expect(calls[0].path == "/api/chat/drafts/\(draft)/permission-mode")
    #expect(
      calls[1].body
        == ["mode": "work", "text": "Go", "cwd": "/a", "draft": .string(draft), "shownMode": "auto"])
  }

  @Test func bypassWithoutAFolder() async throws {
    let calls = try await create(
      NewConversation(place: .noFolder, text: "Go", permissionMode: .bypass, temp: "/tmp"), start: .ask)
    #expect(calls[0].body == ["mode": "bypass", "up": true, "noFolder": true])
  }

  @Test func aLowerModeNamesNoPlace() async throws {
    let calls = try await create(
      NewConversation(place: .folder("/a"), text: "Go", permissionMode: .ask, temp: "/tmp"), start: .bypass)
    #expect(calls[0].body == ["mode": "ask", "up": false])
    #expect(calls[1].body?.shownMode == "ask")
  }

  @Test func emailRecordsComeFromTheHost() async throws {
    let channel = FakeChannel([
      "/copy/drafts": ["drafts": ["a": ["state": "sent", "at": 1], "b": ["state": "unknown", "at": 1]]],
      "/not-sent": [:],
    ])
    let thread = HostSession(host: Self.host, channel: channel).thread("copy")
    #expect(await thread.refreshMail())
    #expect(thread.mail?.mapValues(\.state) == ["a": .sent, "b": .unknown])
    try await thread.markMailNotSent("b")
    #expect(channel.calls.last?.path == "/api/gmail/conversations/copy/drafts/b/not-sent")
    #expect(thread.mail?["b"] == nil)
  }

  /// A page reads `state`, so a word must not change it.
  @Test func wordsThatGrowLeaveTheStateAlone() async throws {
    func text(_ index: Double, _ more: String) -> JSON {
      ["op": "text", "index": .number(index), "append": .string(more), "endTs": 2]
    }
    let channel = FakeChannel(
      [
        "/subagents/a/watch": [
          "entries": [["kind": "thinking", "ts": 1, "text": "Look"]], "live": true,
        ]
      ],
      sync: [
        "type": "sync", "seq": 0, "conversation": ["id": "c", "mode": "work"],
        "entries": [
          ["kind": "user", "ts": 1, "text": "Hi"], ["kind": "assistant", "ts": 1, "text": ""],
        ],
      ])
    let thread = HostSession(host: Self.host, channel: channel).thread("c")
    let following = Task { await thread.follow() }
    func until(_ what: String, _ condition: @MainActor () -> Bool) async throws {
      for _ in 0..<2_000 where !condition() { try await Task.sleep(for: .milliseconds(1)) }
      #expect(condition(), "\(what)")
    }
    try await until("loaded") { thread.state.isLoaded }

    // The first words make the row.
    channel.say(["type": "ops", "seq": 1, "ops": [text(1, " He")]])
    try await until("the row") { thread.state.entries[1].words == " He" }
    #expect(thread.words(of: 1) == nil)

    channel.say(["type": "ops", "seq": 2, "ops": [text(1, "l"), text(1, "lo")]])
    try await until("more words") { thread.words(of: 1) == " Hello" }
    #expect(thread.state.entries[1].words == " He" && thread.words(of: 0) == nil)

    // Any other change brings all words along.
    channel.say(["type": "ops", "seq": 3, "ops": [text(1, "!"), ["op": "context", "used": 7]]])
    try await until("the whole state") { thread.state.contextUsed == 7 }
    #expect(thread.state.entries[1].words == " Hello!" && thread.words(of: 1) == nil)

    let watching = Task { await thread.watch("a") }
    try await until("the agent") { thread.feeds["a"]?.phase == .live }
    let window = try #require(channel.calls.last?.body?.window)
    let seen = Mutex(false)
    withObservationTracking {
      _ = thread.state
    } onChange: {
      seen.withLock { $0 = true }
    }
    channel.say([
      "type": "agent-entries", "seq": 4, "window": window, "childId": "a",
      "ops": [text(0, " here")],
    ])
    try await until("the agent's words") { thread.words(of: 0, agent: "a") == "Look here" }
    #expect(thread.feeds["a"]?.entries[0].words == "Look" && thread.words(of: 0) == nil)
    channel.say([
      "type": "agent-entries", "seq": 5, "window": window, "childId": "a", "ops": [],
      "stored": [["kind": "thinking", "ts": 1, "text": "Look here."]],
    ])
    try await until("the agent's end") { thread.feeds["a"]?.phase == .ended }
    #expect(
      thread.feeds["a"]?.entries[0].words == "Look here." && thread.words(of: 0, agent: "a") == nil)
    #expect(!seen.withLock { $0 })

    // The old watch still talks while the host reads the file for the new one.
    channel.say([
      "type": "sync", "seq": 0, "conversation": ["id": "c", "mode": "work"], "entries": [],
    ])
    try await until("the second watch") {
      thread.feeds["a"]?.phase == .live && channel.calls.last?.path.hasSuffix("window=\(window.string ?? "")") == true
    }
    let again = try #require(channel.calls.last { $0.body?.window.string != nil }?.body?.window)
    #expect(again != window)
    for (seq, name) in [(1.0, window), (2.0, again)] {
      channel.say([
        "type": "agent-entries", "seq": .number(seq), "window": name, "childId": "a", "ops": [text(0, " once")],
      ])
    }
    try await until("the new watch's words") { thread.words(of: 0, agent: "a") == "Look once" }

    // A page that closes without a connection ends its watch later.
    channel.isOffline.withLock { $0 = true }
    watching.cancel()
    await watching.value
    try await Task.sleep(for: .milliseconds(20))
    channel.isOffline.withLock { $0 = false }
    channel.say([
      "type": "sync", "seq": 0, "conversation": ["id": "c", "mode": "work"], "entries": [],
    ])
    try await until("the late end") { channel.calls.last?.path.hasSuffix("window=\(again.string ?? "")") == true }
    #expect(thread.feeds["a"] == nil)
    following.cancel()
  }

  /// The host drops the hold of an edit when the phone sleeps.
  @Test func anOpenEditHoldsTheQueueAgain() async throws {
    let channel = FakeChannel(
      ["/queue/q1": [:]],
      sync: [
        "type": "sync", "seq": 0, "entries": [], "conversation": ["id": "c", "mode": "work"],
        "queue": ["items": [["id": "q1", "text": "Go", "files": [], "queuedAt": 1, "editing": false]], "count": 1],
      ])
    let thread = HostSession(host: Self.host, channel: channel).thread("c")
    try await thread.startEdit("q1")
    let following = Task { await thread.follow() }
    for _ in 0..<2_000 where channel.calls.count < 2 { try await Task.sleep(for: .milliseconds(1)) }
    #expect(channel.calls.map(\.body) == [["editing": true], ["editing": true]])
    following.cancel()
  }

  @Test func anEditThatEndsOfflineReleasesTheQueueLater() async throws {
    let channel = FakeChannel(["/queue/q1": [:]])
    let thread = HostSession(host: Self.host, channel: channel).thread("c")
    try await thread.startEdit("q1")
    channel.isOffline.withLock { $0 = true }
    await thread.endEdit("q1")
    await thread.releaseEdits()
    channel.isOffline.withLock { $0 = false }
    await thread.releaseEdits()
    await thread.releaseEdits()
    #expect(channel.calls.map(\.body) == [["editing": true], ["editing": false]])
  }

  /// The host refuses a body with any other field. An older one answers without the number.
  @Test func theOutputLimitIsReadAndSavedAlone() async throws {
    let path = "/api/chat/work/settings"
    let channel = FakeChannel([path: ["claudeCode": true, "maxAnswerTokens": 32_768]])
    let session = HostSession(host: Self.host, channel: channel)
    #expect(try await session.maxOutputTokens() == 32_768)
    #expect(try await session.setMaxOutputTokens(32_768) == 32_768)
    #expect(channel.calls.map(\.path) == [path, path])
    #expect(channel.calls[0].body == nil)
    #expect(channel.calls[1].body?.encodedText() == #"{"maxAnswerTokens":32768}"#)
    let old = HostSession(host: Self.host, channel: FakeChannel([path: ["claudeCode": true]]))
    #expect(try await old.maxOutputTokens() == nil)
  }

  /// The key is the whole body. A rejected key comes back unsaved, with the computer's state.
  @Test func aKeyGoesToItsProvider() async throws {
    let reply: JSON = [
      "saved": false, "check": "rejected",
      "providers": [
        "search": "duckduckgo", "firecrawl": false, "keychain": "ok",
        "providers": [
          ["id": "duckduckgo", "role": "search", "auth": "none", "configured": true],
          [
            "id": "exa", "role": "search", "auth": "key", "configured": true, "linked": false, "check": "ok",
            "checkedAt": 1_766_300_000_000,
          ],
          ["id": "firecrawl", "role": "crawl", "auth": "key", "configured": true, "linked": true],
        ],
      ],
    ]
    let channel = FakeChannel(["/api/providers/exa/key": reply])
    let session = HostSession(host: Self.host, channel: channel)
    let exa = try #require(WebProviders(reply.providers).provider("exa"))
    let save = try await session.saveKey("exa-new-key", for: exa)
    #expect(channel.calls.map(\.path) == ["/api/providers/exa/key"])
    #expect(channel.calls[0].body?.encodedText() == #"{"key":"exa-new-key"}"#)
    #expect(!save.isSaved && save.check == .rejected)
    #expect(save.providers.keyed.map(\.id) == ["exa", "firecrawl"])
    #expect(save.providers.searches.map(\.id) == ["duckduckgo", "exa"])
    #expect(save.providers.provider("exa")?.check == .ok)
    #expect(save.providers.provider("exa")?.checkedAt == Date(timeIntervalSince1970: 1_766_300_000))
    #expect(save.providers.provider("firecrawl")?.isLinked == true && save.providers.canFirecrawl)
    #expect(!save.providers.isKeyStoreDown)
  }

  private static func keyed(_ picked: String) -> JSON {
    [
      "search": .string(picked), "firecrawl": false, "keychain": "ok",
      "providers": [
        ["id": "duckduckgo", "role": "search", "auth": "none", "configured": true],
        ["id": "exa", "role": "search", "auth": "key", "configured": true, "linked": false, "check": "ok"],
      ],
    ]
  }

  /// A key saved from a choice row picks its provider before the check ends: no other choice can come between.
  @Test func aKeyFromAChoicePicksItsProvider() async throws {
    let channel = FakeChannel([
      "/api/providers/exa/key": ["saved": true, "check": "ok", "providers": Self.keyed("duckduckgo")],
      "/api/providers/selection": Self.keyed("exa"),
    ])
    let session = HostSession(host: Self.host, channel: channel)
    let exa = try #require(WebProviders(Self.keyed("duckduckgo")).provider("exa"))
    channel.isSlow.withLock { $0 = true }
    let save = Task { try await session.saveKey("exa-new-key", for: exa, picks: true) }
    try await eventually("the check") { await session.keyChecks == ["exa"] }
    channel.isSlow.withLock { $0 = false }
    #expect(try await save.value.providers.picked == "exa")
    #expect(channel.calls.map(\.path) == ["/api/providers/exa/key", "/api/providers/selection"])
    #expect(channel.calls[1].body == ["search": "exa"])
    #expect(session.keyChecks.isEmpty)
    #expect(try await session.saveKey("exa-new-key", for: exa).providers.picked == "duckduckgo")
    #expect(channel.calls.count == 3)
  }

  /// A pick that fails after the key was saved still answers with the saved key, so the page does not offer Save again.
  @Test func aFailedPickKeepsTheSavedKey() async throws {
    let channel = FakeChannel([
      "/api/providers/exa/key": ["saved": true, "check": "ok", "providers": Self.keyed("duckduckgo")]
    ])
    let session = HostSession(host: Self.host, channel: channel)
    let exa = try #require(WebProviders(Self.keyed("duckduckgo")).provider("exa"))
    let save = try await session.saveKey("exa-new-key", for: exa, picks: true)
    #expect(save.isSaved && save.providers.picked == "duckduckgo")
    #expect(channel.calls.map(\.path) == ["/api/providers/exa/key", "/api/providers/selection"])
    #expect(session.keyChecks.isEmpty)
  }

  /// A lost answer keeps the provider in its check until the host has surely ended; a refusal ends it at once.
  @Test func aLostKeyAnswerWaitsForTheHost() async throws {
    let clock = ManualClock(), channel = FakeChannel([:])
    let session = HostSession(host: Self.host, channel: channel, clock: clock)
    let exa = try #require(WebProviders(Self.keyed("duckduckgo")).provider("exa"))
    channel.fails.withLock { $0 = .unknownOutcome }
    await #expect(throws: RemoteError.unknownOutcome) { try await session.saveKey("exa-new-key", for: exa) }
    #expect(session.keyChecks == ["exa"])
    try await clock.pass(HostSession.keySaveBound)
    try await eventually("the end") { await session.keyChecks.isEmpty }
    channel.fails.withLock { $0 = .timeout }
    await #expect(throws: RemoteError.timeout) { try await session.saveKey("exa-new-key", for: exa) }
    #expect(session.keyChecks.isEmpty && clock.waits.isEmpty)
  }

  /// Send again must not drop the files or "Plan first".
  @Test func aSentMessageIsKept() async throws {
    let channel = FakeChannel([
      "/conversations": ["conversation": ["id": "c", "mode": "work"]], "/prompt": [:],
    ])
    let session = HostSession(host: Self.host, channel: channel)
    let file = PortatoKit.Attachment(.text(name: "a.txt", text: "a"))
    _ = try await session.create(NewConversation(place: .noFolder, text: "Plan it", plan: true, attachments: [file]))
    let thread = session.thread("c")
    #expect(thread.sent("Plan it ")?.plan == true && thread.sent("Plan it")?.attachments == [file])
    try await thread.send("Go", plan: false)
    #expect(thread.sent("Go")?.plan == false && thread.sent("Other") == nil)
  }

  @Test func theLastConversationsAreKept() {
    let session = HostSession(host: Self.host, channel: FakeChannel([:]))
    weak let first = session.thread("0")
    weak let second = session.thread("1")
    for id in 2..<HostSession.keptThreads { _ = session.thread("\(id)") }
    #expect(first != nil && second != nil)
    // The first one becomes the newest again.
    _ = session.thread("0")
    _ = session.thread("new")
    #expect(first != nil && second == nil)
  }

  @Test func aConversationInUseIsNotDropped() async throws {
    let channel = FakeChannel(
      ["/queue/q1": [:]], sync: ["type": "sync", "seq": 0, "entries": [], "conversation": ["id": "shown", "mode": "chat"]])
    let session = HostSession(host: Self.host, channel: channel)
    let edited = session.thread("edited")
    try await edited.startEdit("q1")
    #expect(!edited.isInUse)
    channel.isSlow.withLock { $0 = true }
    let ending = Task { await edited.endEdit("q1") }
    for _ in 0..<2_000 where !edited.isInUse { try await Task.sleep(for: .milliseconds(1)) }
    weak let shown = session.thread("shown")
    let following = Task { [shown] in await shown?.follow() }
    for _ in 0..<2_000 where shown?.state.isLoaded != true { try await Task.sleep(for: .milliseconds(1)) }

    func openOthers() { for id in 0..<HostSession.keptThreads { _ = session.thread("\(id)") } }
    openOthers()
    #expect(session.thread("edited") === edited && session.thread("shown") === shown)
    channel.isOffline.withLock { $0 = true }
    channel.isSlow.withLock { $0 = false }
    await ending.value
    openOthers()
    #expect(session.thread("edited") === edited)

    following.cancel()
    await following.value
    channel.isOffline.withLock { $0 = false }
    await edited.releaseEdits()
    openOthers()
    #expect(shown == nil && session.thread("edited") !== edited)
  }
}
