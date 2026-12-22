import Foundation
import Synchronization
import Testing

@testable import PortatoKit
@testable import PortatoPush

/// A computer that answers the routes of Personal.
private final class PersonalHost: HostChannel {
  typealias Call = (route: String, body: JSON?)
  typealias Answer = @Sendable (_ route: String, _ body: JSON?) -> Result<JSON, RemoteError>

  private let answer: Mutex<Answer>
  private let sent = Mutex<[Call]>([])
  /// Every call fails with this.
  let failure = Mutex<RemoteError?>(nil)
  /// A call of this route waits until it is no longer here.
  let held = Mutex<String?>(nil)
  let isStopped = Mutex(false)
  private let links: AsyncStream<LinkState>
  let link: AsyncStream<LinkState>.Continuation

  init(_ answer: @escaping Answer = { _, _ in .success([:]) }) {
    self.answer = Mutex(answer)
    (links, link) = AsyncStream<LinkState>.makeStream()
  }

  /// `GET /api/personal/jobs` is `GET jobs`.
  var routes: [String] { sent.withLock { $0.map(\.route) } }
  func body(of route: String) -> JSON? { sent.withLock { $0.last { $0.route == route }?.body } }
  func forgetCalls() { sent.withLock { $0 = [] } }
  func answers(_ answer: @escaping Answer) { self.answer.withLock { $0 = answer } }

  func states() async -> AsyncStream<LinkState> { links }
  func start() async {}
  func pause() async {}
  func stop() async {
    isStopped.withLock { $0 = true }
    failure.withLock { $0 = .disconnected }
    link.finish()
  }
  func wake() async {}
  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    let route = "\(method) \(path.replacing("/api/personal/", with: ""))"
    if let error = failure.withLock({ $0 }) { throw error }
    sent.withLock { $0.append((route, body)) }
    while held.withLock({ $0 == route }) { await Task.yield() }
    if let error = failure.withLock({ $0 }) { throw error }
    return try answer.withLock { $0 }(route, body).get()
  }
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON> { AsyncStream { $0.finish() } }
}

private let gone = RemoteError.refused(message: "It is gone.", code: "E_NOT_FOUND", reason: nil, status: 404)

private func note(_ id: String, _ text: String = "") -> JSON {
  ["id": .string(id), "kind": "fact", "text": .string(text), "updatedAt": 1]
}

@MainActor @Suite struct PersonalStoreTests {
  private final class Clock { var now = Date(timeIntervalSince1970: 1_798_000_000) }
  private let clock = Clock()
  private let defaults = MemoryDefaults()
  private var outbox: TellOutbox { TellOutbox(defaults: defaults, now: { clock.now }) }
  private static let host = String(repeating: "a", count: 32)

  private func store(_ host: PersonalHost, copies: URL? = nil) -> PersonalStore {
    let store = PersonalStore(outbox: outbox, copies: copies, now: { [clock] in clock.now })
    store.connect(host, host: Self.host)
    return store
  }

  private func state(_ rev: JSON = [:], _ more: [String: JSON] = [:]) -> JSON {
    let base: [String: JSON] = ["on": true, "isSetUp": true, "agentName": "Ada", "rev": rev]
    return .object(base.merging(more) { $1 })
  }

  /// Lets the tasks of the store end, also those that run beside this one on a busy computer.
  private func rest() async {
    for _ in 0..<10 {
      for _ in 0..<40 { await Task.yield() }
      try? await Task.sleep(for: .milliseconds(2))
    }
  }

  private func message(_ id: String, _ at: Double, state: String = "open") -> JSON {
    ["id": .string(id), "kind": "monitor", "title": "T", "text": "Hi", "at": .number(at), "state": .string(state)]
  }

  /// The words in the copy on the disk, once it has or no longer has `text`.
  private func copy(in folder: URL, with text: String, _ isThere: Bool) async throws -> String {
    let file = folder.appending(path: "\(Self.host).json")
    var words = ""
    for _ in 0..<400 {
      words = (try? Data(contentsOf: file)).map { String(decoding: $0, as: UTF8.self) } ?? ""
      if !words.isEmpty, words.contains(text) == isThere { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    return words
  }

  // MARK: Lists

  @Test func onlyAListOnTheScreenIsReadAndOnlyWhenItMoved() async {
    let host = PersonalHost(), store = store(host)
    store.take(state(["jobs": 1, "notes": 1]))
    await rest()
    #expect(host.routes.isEmpty)
    let page = Task { await store.use(.jobs) }
    await rest()
    #expect(host.routes == ["GET jobs"])
    store.take(state(["jobs": 1, "notes": 2]))
    await rest()
    #expect(host.routes == ["GET jobs"])
    store.take(state(["jobs": 2, "notes": 2]))
    await rest()
    #expect(host.routes == ["GET jobs", "GET jobs"])
    page.cancel()
    await rest()
    store.take(state(["jobs": 3, "notes": 2]))
    await rest()
    #expect(host.routes.count == 2)
  }

  /// A number that moves while the list is on its way: the answer can be from before.
  @Test func aChangeDuringALoadReadsTheListAgain() async {
    let host = PersonalHost(), store = store(host)
    store.take(state(["jobs": 1]))
    host.held.withLock { $0 = "GET jobs" }
    let page = Task { await store.use(.jobs) }
    await rest()
    store.take(state(["jobs": 2]))
    store.take(state(["jobs": 3]))
    await rest()
    #expect(host.routes == ["GET jobs"])
    host.held.withLock { $0 = nil }
    await rest()
    #expect(host.routes == ["GET jobs", "GET jobs"])
    page.cancel()
  }

  @Test func aListThatFailsIsNotAskedInALoop() async {
    let host = PersonalHost { _, _ in .failure(.refused(message: "No.", code: "E", reason: nil, status: 500)) }
    let store = store(host)
    store.take(state(["jobs": 1]))
    let page = Task { await store.use(.jobs) }
    await rest()
    #expect(host.routes == ["GET jobs"] && store.failures[.jobs] == "No.")
    host.answers { _, _ in .success(["jobs": []]) }
    store.take(state(["jobs": 2]))
    await rest()
    #expect(store.failures[.jobs] == nil && store.jobs == [])
    page.cancel()
  }

  @Test func todayIsReadAtMostOnceInFiveSeconds() async {
    let host = PersonalHost(), store = store(host)
    store.take(state(["jobs": 1]))
    let page = Task { await store.use(.today) }
    await rest()
    for rev in 2..<6 {
      store.take(state(["jobs": .number(Double(rev))]))
      await rest()
    }
    #expect(host.routes == ["GET today"])
    clock.now += PersonalStore.todayPause
    store.take(state(["jobs": 9]))
    await rest()
    #expect(host.routes == ["GET today", "GET today"])
    page.cancel()
  }

  /// While it is off, only the notes have a page.
  @Test func anOffPersonalAsksForNothingButNotes() async {
    let host = PersonalHost(), store = store(host)
    store.take(state([:], ["on": false]))
    let pages = PersonalStore.List.allCases.map { list in Task { await store.use(list) } }
    await rest()
    #expect(Set(host.routes) == ["GET notes", "GET changes"] && store.needs == 0)
    pages.forEach { $0.cancel() }
  }

  // MARK: An old computer

  @Test func aComputerWithoutPersonal() async {
    let host = PersonalHost { _, _ in .failure(gone) }, store = store(host)
    let page = Task { await store.use(.thread) }
    await rest()
    #expect(store.problem == .tooOld && host.routes == ["GET state"])
    // Its Portato was updated: the next link asks again.
    host.answers { [state = state()] route, _ in .success(route == "GET state" ? ["state": state] : [:]) }
    store.linked()
    await rest()
    #expect(store.problem == nil && store.state?.agentName == "Ada")
    page.cancel()
  }

  @Test func aLinkThatIsDownIsNoOldComputer() async {
    let host = PersonalHost(), store = store(host)
    host.failure.withLock { $0 = .disconnected }
    let page = Task { await store.use(.thread) }
    await rest()
    #expect(store.problem == nil && store.state == nil)
    page.cancel()
  }

  // MARK: The copy

  @Test func withoutALinkTheLastListsStay() async throws {
    let folder = FileManager.default.temporaryDirectory.appending(path: "personal-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: folder) }
    let host = PersonalHost { [message = message("m", 5)] route, _ in
      switch route {
      case "GET notes": .success(["notes": [["id": "n", "kind": "rule", "text": "Always short."]], "total": 1])
      case "GET messages": .success(["messages": [message], "hasMore": false])
      default: .success([:])
      }
    }
    let first = store(host, copies: folder)
    first.take(state(["notes": 1], ["unread": ["m"]]))
    let pages = [PersonalStore.List.notes, .messages].map { list in Task { await first.use(list) } }
    let file = folder.appending(path: "\(Self.host).json")
    for _ in 0..<400 {
      if let copy = try? Data(contentsOf: file), String(decoding: copy, as: UTF8.self).contains("Always") { break }
      try await Task.sleep(for: .milliseconds(10))
    }
    pages.forEach { $0.cancel() }

    let away = PersonalHost()
    away.failure.withLock { $0 = .disconnected }
    let heard = clock.now
    clock.now += 3600
    let later = store(away, copies: folder)
    #expect(later.notes?.first?.text == "Always short." && later.messages?.map(\.id) == ["m"])
    // The page says from when the lists are, and a notification is not taken for old.
    #expect(later.heardAt == heard && later.stateAt == nil && later.state?.unread == ["m"])

    later.forget()
    for _ in 0..<400 where FileManager.default.fileExists(atPath: file.path) { try await Task.sleep(for: .milliseconds(5)) }
    #expect(!FileManager.default.fileExists(atPath: file.path) && later.notes == nil && later.state == nil)
  }

  @Test func aDeletedPersonalLeavesNothing() async {
    let host = PersonalHost { _, _ in .success(["jobs": []]) }, store = store(host)
    store.take(state(["jobs": 1], ["conversationId": "s"]))
    let page = Task { await store.use(.jobs) }
    await rest()
    #expect(store.jobs == [] && store.thread.live != nil)
    store.take(state([:], ["isSetUp": false, "on": false]))
    #expect(store.jobs == nil && store.thread.live == nil && store.rows().isEmpty)
    page.cancel()
  }

  /// The answers were on their way when the person deleted everything on the computer.
  @Test(arguments: [
    (PersonalStore.List.jobs, "GET jobs"), (.notes, "GET notes"), (.today, "GET today"), (.messages, "GET messages"),
    (.thread, "GET thread"), (.thread, "GET thread/s"),
  ])
  func aLateAnswerBringsNothingBack(_ list: PersonalStore.List, _ route: String) async {
    let host = PersonalHost { [message = message("m", 5)] route, _ in
      switch route {
      case "GET jobs": .success(["jobs": [["id": "j", "kind": "task", "state": "on", "plan": ["type": "once", "at": 0]]]])
      case "GET notes": .success(["notes": [note("n")]])
      case "GET today": .success(["brief": message])
      case "GET thread": .success(["parts": [["sessionId": "s", "startedAt": 1]], "hasMore": false])
      case "GET thread/s": .success(["part": ["sessionId": "s", "startedAt": 1], "messages": [message]])
      default: .success(["messages": [message]])
      }
    }
    let store = store(host)
    host.held.withLock { $0 = route }
    store.take(state([:], ["conversationId": "s"]))
    let page = Task { await store.use(list) }
    await rest()
    #expect(host.routes.last == route)
    store.take(state([:], ["isSetUp": false, "on": false]))
    host.held.withLock { $0 = nil }
    await rest()
    #expect(store.jobs == nil && store.notes == nil && store.today == nil && store.messages == nil)
    #expect(store.message("m") == nil && !store.thread.isLoaded && !store.hasEarlier && store.rows().isEmpty)
    // Personal starts again, and the page has the new lists.
    store.take(state([:], ["conversationId": "s"]))
    await rest()
    #expect(host.routes.count { $0 == route } == 2 && !store.rows().isEmpty == [.thread, .messages].contains(list))
    page.cancel()
  }

  /// Notes that are gone from the computer must not stay on the disk of the phone.
  @Test func aDeletedNoteLeavesTheCopy() async throws {
    let folder = FileManager.default.temporaryDirectory.appending(path: "personal-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: folder) }
    let host = PersonalHost { route, _ in
      let notes: JSON = [note("n1", "Tea"), note("n2", "Bins"), note("n3", "Keys")]
      return .success(route == "GET notes" ? ["notes": notes, "total": 3] : ["change": ["id": 1, "noteId": "n1"]])
    }
    let store = store(host, copies: folder)
    store.take(state(["notes": 1]))
    let page = Task { await store.use(.notes) }
    #expect(try await copy(in: folder, with: "Tea", true).contains("Bins"))
    _ = try await store.delete(note: "n1")
    let left = try await copy(in: folder, with: "Tea", false)
    #expect(left.contains("Bins") && !left.contains("Tea"))
    page.cancel()
    await rest()
    // Another device deletes one while the page is closed.
    host.answers { _, _ in .success(["notes": [note("n3", "Keys")], "total": 1]) }
    host.forgetCalls()
    store.take(state(["notes": 2]))
    #expect(try await !copy(in: folder, with: "Bins", false).contains("Tea") && host.routes == ["GET notes"])
    #expect(store.notes?.map(\.id) == ["n3"])
    // The link is gone in that moment.
    host.failure.withLock { $0 = .disconnected }
    store.take(state(["notes": 3]))
    #expect(try await !copy(in: folder, with: "Keys", false).contains("Keys") && store.notes == nil)
  }

  // MARK: Messages

  /// They were deleted while this phone was away.
  @Test(arguments: [false, true]) func deletedMessagesGo(_ hasMore: Bool) async {
    let first = (1...4).reversed().map { message("m\($0)", Double($0)) }
    let host = PersonalHost { _, _ in .success(["messages": .array(first), "hasMore": .bool(hasMore)]) }
    let store = store(host)
    store.take(state(["messages": 1]))
    let page = Task { await store.use(.messages) }
    await rest()
    #expect(store.messages?.count == 4)
    host.answers { _, _ in .success(["messages": [first[0], first[2]], "hasMore": .bool(hasMore)]) }
    store.take(state(["messages": 2]))
    await rest()
    #expect(store.message("m3") == nil && store.message("m2") != nil && (store.message("m1") != nil) == hasMore)
    #expect(store.rows().count { if case .card = $0.body { true } else { false } } == (hasMore ? 3 : 2))
    page.cancel()
  }

  /// The computer orders messages of one moment by their numbers.
  @Test func messagesOfOneMomentKeepTheirOrder() async {
    let ids = (1...30).map { "m_\($0)" }
    let host = PersonalHost { [all = ids.reversed().map { message($0, 5000) }] route, _ in
      switch route {
      case "GET thread": .success(["parts": [["sessionId": "s", "startedAt": 1000]], "hasMore": false])
      default: .success(["part": ["sessionId": "s", "startedAt": 1000], "messages": .array(all)])
      }
    }
    let store = store(host)
    store.take(state(["thread": 1], ["conversationId": "s"]))
    let page = Task { await store.use(.thread) }
    await rest()
    #expect(store.rows().compactMap { if case .card(let message) = $0.body { message.id } else { nil } } == ids)
    page.cancel()
  }

  @Test func anAnswerWithoutALinkWaitsAndGoesWithTheNextOne() async throws {
    let host = PersonalHost(), store = store(host)
    store.take(state([:], ["unread": ["m", "o"]]))
    host.failure.withLock { $0 = .disconnected }
    #expect(try await store.answer("m", .later(.hour)) == .waits)
    #expect(store.state?.unread == ["o"] && outbox.waiting(for: Self.host).count == 1)
    // Another answer to the same message takes its place.
    #expect(try await store.answer("m", .done) == .waits)
    host.failure.withLock { $0 = nil }
    store.linked()
    await rest()
    #expect(host.routes == ["POST messages/m/answer"] && host.body(of: "POST messages/m/answer") == ["answer": "done"])
    #expect(outbox.waiting(for: Self.host).isEmpty)
  }

  /// The link stays up, so no new one sends the answer.
  @Test func anAnswerThatTookTooLongGoesWithTheNextState() async throws {
    let host = PersonalHost { _, _ in .failure(.unknownOutcome) }, store = store(host)
    store.take(state())
    #expect(try await store.answer("m", .done) == .waits)
    host.answers { _, _ in .success([:]) }
    store.take(state(["messages": 2]))
    store.take(state(["messages": 3]))
    await rest()
    #expect(host.routes == ["POST messages/m/answer", "POST messages/m/answer"] && outbox.waiting(for: Self.host).isEmpty)
  }

  /// The app starts again, and the lists are from before the answer.
  @Test func anAnswerThatWaitsStaysOnItsCard() async {
    outbox.add(.done, to: "m", host: Self.host)
    let host = PersonalHost { [message = message("m", 5)] route, _ in
      route == "GET messages" ? .success(["messages": [message]]) : .failure(.timeout)
    }
    let store = store(host)
    store.take(state(["messages": 1], ["unread": ["m", "o"]]))
    let page = Task { await store.use(.messages) }
    await rest()
    #expect(store.message("m")?.state == .done && store.message("m")?.isRead == true && store.state?.unread == ["o"])
    page.cancel()
  }

  @Test func aRefusedAnswerComesBack() async throws {
    let host = PersonalHost { [message = message("m", 5)] route, _ in
      route == "GET messages"
        ? .success(["messages": [message]])
        : .failure(.refused(message: "No.", code: "E", reason: "personal-off", status: 409))
    }
    let store = store(host)
    store.take(state(["messages": 1]))
    let page = Task { await store.use(.messages) }
    await rest()
    await #expect(throws: RemoteError.self) { try await store.answer("m", .done) }
    #expect(store.message("m")?.state == .open && outbox.waiting(for: Self.host).isEmpty)
    page.cancel()
  }

  /// The answer of a list has no report, so an open one must not go.
  @Test func anOpenReportStays() async throws {
    let report: JSON = ["id": "m", "at": 5, "report": "Long", "hasReport": true]
    let host = PersonalHost { route, _ in
      let listed: JSON = ["id": "m", "at": 5, "report": nil, "hasReport": true]
      return .success(route == "GET messages/m" ? ["message": report] : ["messages": [listed]])
    }
    let store = store(host)
    store.take(state(["messages": 1]))
    let page = Task { await store.use(.messages) }
    await rest()
    #expect(store.message("m")?.report == nil && store.message("m")?.hasReport == true)
    #expect(try await store.open(message: "m").report == "Long")
    store.take(state(["messages": 2]))
    await rest()
    #expect(store.message("m")?.report == "Long")
    page.cancel()
  }

  @Test func onlyUnreadCardsAreMarkedRead() async {
    let host = PersonalHost(), store = store(host)
    store.take(state([:], ["unread": ["b", "a"]]))
    store.markRead(["x"])
    store.markRead(["a", "x"])
    store.markRead(["a"])
    await rest()
    #expect(host.routes == ["POST messages/read"] && host.body(of: "POST messages/read") == ["ids": ["a"]])
    #expect(store.hasNews && store.state?.unread == ["b"])
  }

  @Test func aCardThatWasReadWithoutALinkStaysRead() async {
    let host = PersonalHost(), store = store(host)
    store.take(state([:], ["unread": ["b", "a"]]))
    host.failure.withLock { $0 = .disconnected }
    store.markRead(["a"])
    await rest()
    host.failure.withLock { $0 = nil }
    store.linked()
    // This state is from before the call.
    store.take(state([:], ["unread": ["b", "a"]]))
    #expect(store.state?.unread == ["b"])
    await rest()
    #expect(host.routes == ["POST messages/read"] && host.body(of: "POST messages/read") == ["ids": ["a"]])
    // The computer knows it now, so its word counts again: the card came back after Later.
    store.take(state([:], ["unread": ["a"]]))
    #expect(store.state?.unread == ["a"])
  }

  // MARK: Thread

  @Test func theMessageOfThePerson() async throws {
    let host = PersonalHost { _, _ in .success(["conversationId": "s"]) }, store = store(host)
    store.take(state())
    try await store.send("Hello", pasted: [])
    #expect(host.body(of: "POST prompt") == ["text": "Hello", "pasted": []])
    #expect(store.thread.live?.id == "s")
    let job = try #require(
      PersonalJob(["id": "j", "kind": "task", "state": "on", "title": "T", "plan": ["type": "once", "at": 0]]))
    let file = PortatoKit.Attachment(.text(name: "a.txt", text: "x"))
    try await store.send("Do it", attachments: [file], pasted: ["it"], about: PersonalSubject(job))
    let sent = host.body(of: "POST prompt")
    #expect(sent?.about.string == "job:j" && sent?.pasted == ["it"] && sent?.attachments.array.count == 1)
    // Send again has all of it. Another text is not from here, and the computer decides what of it was typed.
    try await store.send(again: "Do it")
    #expect(host.body(of: "POST prompt") == sent)
    try await store.send(again: "From the desktop")
    #expect(host.body(of: "POST prompt") == ["text": "From the desktop"])
  }

  /// "Nothing was set" stays away once the person did it here, and comes for the next message.
  @Test func nothingWasSetUntilItIs() async {
    func state(_ at: Double) -> JSON {
      self.state([:], ["notSet": ["sessionId": "s", "text": "Remind me", "at": .number(at)]])
    }
    let store = store(PersonalHost())
    store.take(state(5000))
    #expect(store.notSet?.text == "Remind me")
    if let at = store.notSet?.at { store.settle(at) }
    #expect(store.notSet == nil)
    store.take(state(6000))
    #expect(store.notSet != nil)
  }

  @Test func aQuestionIsAnsweredByAMessage() async throws {
    let host = PersonalHost { [message = message("m", 5)] route, _ in
      .success(route == "GET messages" ? ["messages": [message]] : ["conversationId": "s"])
    }
    let store = store(host)
    store.take(state(["messages": 1], ["unread": ["m"]]))
    let page = Task { await store.use(.messages) }
    await rest()
    let question = try #require(store.message("m"))
    try await store.send("The blue one", pasted: [], about: PersonalSubject(question))
    #expect(host.body(of: "POST prompt")?.about == "message:m" && store.message("m")?.state == .done && !store.hasNews)
    page.cancel()
  }

  /// Older parts of the thread stay in place while new ones come.
  @Test func thePartsOfTheThread() async throws {
    func part(_ number: Int) -> JSON {
      ["sessionId": .string("s\(number)"), "startedAt": .number(Double(number) * 1000), "endedAt": number < 9 ? 1 : nil]
    }
    @Sendable func turn(_ text: String, _ at: Double) -> [JSON] {
      [["kind": "user", "ts": .number(at), "text": .string(text)], ["kind": "assistant", "ts": .number(at), "text": "Yes"]]
    }
    let list = Mutex((3...9).reversed().map(part))
    let host = PersonalHost { route, _ in
      switch route {
      case "GET thread": .success(["parts": .array(Array(list.withLock { $0 }.prefix(4))), "hasMore": true])
      case "GET thread?before=s6": .success(["parts": .array(list.withLock { $0 }.suffix(3)), "hasMore": false])
      default:
        .success([
          "part": ["sessionId": .string(String(route.split(separator: "/").last ?? "")), "startedAt": 1],
          "entries": .array(turn(route, 1)), "about": ["0": "job:j"],
        ])
      }
    }
    let store = store(host)
    store.take(state(["thread": 1], ["conversationId": "s9"]))
    let page = Task { await store.use(.thread) }
    await rest()
    #expect(host.routes == ["GET thread", "GET thread/s9", "GET thread/s8", "GET thread/s7"])
    #expect(store.thread.isLoaded && store.hasEarlier && turns(store) == ["s7", "s8", "s9"])
    #expect(store.thread.subject(of: 0, in: "s9") == "job:j" && store.thread.subject(of: 1, in: "s9") == nil)
    try await store.showEarlier()
    try await store.showEarlier()
    #expect(turns(store) == ["s5", "s6", "s7", "s8", "s9"] && store.hasEarlier)
    try await store.showEarlier()
    try await store.showEarlier()
    #expect(turns(store).first == "s3" && !store.hasEarlier)

    // A new session: the rows above stay, and only it and the ended one are read.
    list.withLock { $0.insert(part(10), at: 0) }
    host.forgetCalls()
    store.take(state(["thread": 2], ["conversationId": "s10"]))
    await rest()
    #expect(host.routes == ["GET thread", "GET thread/s10"])
    #expect(turns(store).count == 8 && turns(store).last == "s10")
    page.cancel()
  }

  private func oneTurn(_ about: JSON = [:]) -> JSON {
    [
      "part": ["sessionId": "s", "startedAt": 1000], "about": about,
      "entries": [["kind": "user", "ts": 1000, "text": "Hi"], ["kind": "assistant", "ts": 1001, "text": "Yes"]],
    ]
  }

  /// "Show earlier" and a deleted Personal, while the first rows are on their way.
  @Test func theFirstLoadIsNotDisturbed() async throws {
    let host = PersonalHost { [body = oneTurn()] route, _ in
      .success(route == "GET thread" ? ["parts": [["sessionId": "s", "startedAt": 1000]], "hasMore": false] : body)
    }
    let store = store(host)
    host.held.withLock { $0 = "GET thread/s" }
    store.take(state(["thread": 1], ["conversationId": "s"]))
    let page = Task { await store.use(.thread) }
    await rest()
    #expect(!store.hasEarlier && !store.thread.isLoaded)
    try await store.showEarlier()
    store.take(state([:], ["isSetUp": false, "on": false]))
    store.take(state(["thread": 2], ["conversationId": "s"]))
    await rest()
    host.held.withLock { $0 = nil }
    await rest()
    store.take(state(["thread": 3], ["conversationId": "s"]))
    await rest()
    #expect(turns(store) == ["s"] && !store.hasEarlier && store.thread.isLoaded)
    page.cancel()
  }

  /// The saved cards stand there until the parts are here.
  @Test func thePageIsNeverEmptyMeanwhile() async {
    let host = PersonalHost { [body = oneTurn(), message = message("m", 5000)] route, _ in
      switch route {
      case "GET messages": .success(["messages": [message]])
      case "GET thread": .success(["parts": [["sessionId": "s", "startedAt": 1000]], "hasMore": false])
      default: .success(body)
      }
    }
    let store = store(host)
    host.held.withLock { $0 = "GET thread/s" }
    store.take(state([:], ["conversationId": "s"]))
    let pages = [PersonalStore.List.messages, .thread].map { list in Task { await store.use(list) } }
    await rest()
    #expect(store.rows().contains { $0.id == "card:m" } && turns(store).isEmpty)
    host.held.withLock { $0 = nil }
    await rest()
    #expect(store.rows().contains { $0.id == "card:m" } && turns(store) == ["s"])
    pages.forEach { $0.cancel() }
  }

  /// The person answered a card on the computer: the line above that message comes with the next number.
  @Test func aMessageOfAnotherDeviceGetsItsSubject() async {
    let host = PersonalHost { [body = oneTurn()] route, _ in
      .success(route == "GET thread" ? ["parts": [["sessionId": "s", "startedAt": 1000]], "hasMore": false] : body)
    }
    let store = store(host)
    store.take(state(["thread": 1], ["conversationId": "s"]))
    let page = Task { await store.use(.thread) }
    await rest()
    #expect(host.routes == ["GET thread", "GET thread/s"] && store.thread.subject(of: 0, in: "s") == nil)
    host.answers { [body = oneTurn(["0": "message:m"])] route, _ in
      .success(route == "GET thread" ? ["parts": [["sessionId": "s", "startedAt": 1000]], "hasMore": false] : body)
    }
    store.take(state(["thread": 2], ["conversationId": "s"]))
    await rest()
    #expect(store.thread.subject(of: 0, in: "s") == "message:m")
    page.cancel()
  }

  private func turns(_ store: PersonalStore) -> [String] {
    store.rows(now: clock.now).compactMap { if case .turn(let session, _) = $0.body { session } else { nil } }
  }

  // MARK: Jobs and notes

  @Test func turnOnSendsWhatThePersonSaw() async throws {
    let json: JSON = [
      "id": "j", "kind": "routine", "state": "draft", "title": "T", "plan": ["type": "every", "minutes": 60],
      "updatedAt": 1_798_000_000_123,
    ]
    let job = try #require(PersonalJob(json))
    let moved = RemoteError.refused(message: "It changed.", code: "E", reason: nil, status: 409)
    let host = PersonalHost { route, _ in route == "GET jobs" ? .success(["jobs": [json]]) : .failure(moved) }
    let store = store(host)
    store.take(state(["jobs": 1]))
    await #expect(throws: moved) { try await store.answer(proposal: job, accept: true) }
    #expect(host.body(of: "POST jobs/j/proposal") == ["accept": true, "seen": 1_798_000_000_123])
    await rest()
    // The card must show the new one at once.
    #expect(host.routes.last == "GET jobs" && store.jobs?.count == 1)
  }

  @Test func onlyWhatChangedIsSent() async throws {
    let json: JSON = ["id": "j", "kind": "reminder", "state": "on", "title": "T", "plan": ["type": "every", "minutes": 60]]
    let job = try #require(PersonalJob(json))
    let host = PersonalHost { _, _ in .success(["job": json]) }, store = store(host)
    try await store.change(job, title: "T", plan: job.input.plan)
    #expect(host.routes.isEmpty)
    try await store.change(job, title: "U", plan: job.input.plan)
    #expect(host.body(of: "PATCH jobs/j") == ["title": "U"])
    try await store.change(job, title: "T", plan: .every(minutes: 90))
    #expect(host.body(of: "PATCH jobs/j") == ["plan": ["type": "every", "minutes": 90]])
  }

  /// The export has every note.
  @Test func theExportGoesWithThePairing() throws {
    let vault = HostVault(defaults: MemoryDefaults(), secrets: MemorySecretStore())
    let portato = Portato(vault: vault, defaults: MemoryDefaults(), copies: nil)
    let file = PersonalExport.folder.appending(path: "Personal.md")
    try FileManager.default.createDirectory(at: PersonalExport.folder, withIntermediateDirectories: true)
    try Data("a note".utf8).write(to: file)
    portato.forget(
      SavedHost(
        id: "h", name: "Mac", addresses: [], port: 1, fingerprint: "AB", identityPublicKeyPem: "pem", deviceKind: nil,
        hasRelay: false, pairedAt: .distantPast))
    #expect(!FileManager.default.fileExists(atPath: file.path))
  }

  @Test func aNewTimeTurnsAJobOnThatEnded() async throws {
    let json: JSON = ["id": "j", "kind": "reminder", "state": "ended", "title": "T", "plan": ["type": "once", "at": 1000]]
    let job = try #require(PersonalJob(json))
    let host = PersonalHost { _, _ in .success(["job": json]) }, store = store(host)
    try await store.change(job, title: "U", plan: job.input.plan)
    #expect(host.routes == ["PATCH jobs/j"])
    try await store.change(job, title: "T", plan: .once(at: .now.addingTimeInterval(3600)))
    #expect(host.routes == ["PATCH jobs/j", "PATCH jobs/j", "POST jobs/j/state"])
    #expect(host.body(of: "POST jobs/j/state") == ["state": "on"])
  }

  @Test func theAnswerOfAnEarlierSearchIsNotShown() async throws {
    let host = PersonalHost { route, _ in
      .success(["notes": [note(route.contains("cat") ? "cat" : "all")], "total": 1])
    }
    let store = store(host), first = "GET notes?query=c%26a", second = "GET notes?kind=fact&query=cat"
    store.take(state(["notes": 1]))
    host.held.withLock { $0 = first }
    store.find(PersonalStore.NoteFilter(query: "c&a"))
    await rest()
    store.find(PersonalStore.NoteFilter(query: "cat ", kind: .fact))
    await rest()
    #expect(store.notes == nil && host.routes == [first])
    // The first answer comes, and the second one is still on its way.
    host.held.withLock { $0 = second }
    await rest()
    #expect(store.notes == nil && host.routes == [first, second])
    host.held.withLock { $0 = nil }
    await rest()
    #expect(store.notes?.map(\.id) == ["cat"])
  }

  @Test func aSearchWithoutALinkLooksInTheSavedNotes() async {
    let host = PersonalHost { route, _ in
      .success(
        route.contains("query")
          ? ["notes": [note("n1", "Tea at five"), note("n9", "Teapot")], "total": 2]
          : ["notes": [note("n1", "Tea at five"), note("n2", "Bins")], "total": 2])
    }
    let store = store(host)
    store.take(state(["notes": 1]))
    let page = Task { await store.use(.notes) }
    await rest()
    host.failure.withLock { $0 = .disconnected }
    store.find(PersonalStore.NoteFilter(query: "five TEA"))
    await rest()
    #expect(store.notes?.map(\.id) == ["n1"] && store.noteCount == 1 && store.failures.isEmpty)
    store.find(PersonalStore.NoteFilter())
    await rest()
    #expect(store.notes?.count == 2)
    store.find(PersonalStore.NoteFilter(query: "tea"))
    await rest()
    // The next link asks the computer, although no number moved.
    host.failure.withLock { $0 = nil }
    store.linked()
    store.take(state(["notes": 1]))
    await rest()
    #expect(host.routes.last == "GET notes?query=tea" && store.notes?.map(\.id) == ["n1", "n9"])
    page.cancel()
  }

  /// A list that did not load is asked for again with the next link, and when its page opens again.
  @Test func aFailedListComesWithTheNextLink() async {
    let host = PersonalHost { _, _ in .failure(.timeout) }, store = store(host)
    store.take(state(["jobs": 1]))
    let page = Task { await store.use(.jobs) }
    await rest()
    store.take(state(["jobs": 1]))
    await rest()
    #expect(host.routes == ["GET jobs"] && store.failures[.jobs] != nil)
    store.linked()
    store.take(state(["jobs": 1]))
    await rest()
    #expect(host.routes.count == 2)
    page.cancel()
    host.answers { _, _ in .success(["jobs": []]) }
    let next = Task { await store.use(.jobs) }
    await rest()
    #expect(host.routes.count == 3 && store.jobs == [] && store.failures.isEmpty)
    next.cancel()
  }

  /// A change of one note does not take away what the person loaded.
  @Test func aLongListOfNotesStaysLong() async throws {
    let host = PersonalHost { route, _ in
      let query = URLComponents(string: String(route.dropFirst(4)))?.queryItems ?? []
      func number(_ name: String) -> Int? { query.first { $0.name == name }?.value.flatMap { Int($0.trimmingPrefix("n")) } }
      let from = (number("before") ?? 0) + 1, end = min(250, from + (number("limit") ?? 100) - 1)
      return .success([
        "notes": .array((from...end).map { note("n\($0)") }), "hasMore": .bool(end < 250), "total": 250,
      ])
    }
    let store = store(host)
    store.take(state(["notes": 1]))
    let page = Task { await store.use(.notes) }
    await rest()
    #expect(store.notes?.count == 100)
    try await store.loadMoreNotes()
    store.take(state(["notes": 2]))
    await rest()
    #expect(host.routes.last == "GET notes?limit=200" && store.notes?.count == 200 && store.hasMoreNotes)
    page.cancel()
  }

  /// The computer would look at the target, and the person did not turn this one on.
  @Test func theTimesOfAProposalNameNoTarget() async throws {
    let input = try #require(
      JobInput([
        "kind": "monitor", "title": "T", "reads": "nothing", "delivery": "message",
        "plan": ["type": "month", "day": 1, "time": "09:00"], "target": ["type": "page", "url": "https://a.example/?q=me"],
      ]))
    let host = PersonalHost { _, _ in .success(["when": "W", "next": [1], "problem": "Choose what the monitor watches."]) }
    let store = store(host)
    let times = try await store.times(of: input)
    #expect(host.body(of: "POST jobs/preview")?.target.isNull == true && times.next.count == 1 && times.problem == nil)
    // The person chose this one.
    #expect(try await store.preview(input).problem != nil)
    #expect(host.body(of: "POST jobs/preview")?.target.url == "https://a.example/?q=me")
  }

  // MARK: Answers that wait

  @Test func theOutboxKeepsFiftyForADay() async {
    for number in 0..<60 { outbox.add(.done, to: "m\(number)", host: "a") }
    #expect(outbox.waiting(for: "a").count == TellOutbox.most && outbox.waiting(for: "a").first?.message == "m10")
    #expect(outbox.waiting(for: "b").isEmpty)
    clock.now += TellOutbox.life - 1
    outbox.add(.later(.hour), to: "late", host: "a")
    clock.now += 2
    #expect(outbox.waiting(for: "a").map(\.message) == ["late"])
    // The hour counts from the press, not from the link.
    #expect(outbox.waiting(for: "a").first?.answer == .later(.at(clock.now + 3598)))
    outbox.forget(host: "a")
    #expect(outbox.waiting(for: "a").isEmpty)
  }

  @Test func oneAnswerThatIsRefusedDoesNotHoldTheOthers() async {
    let host = PersonalHost { route, _ in
      switch route {
      case "POST messages/gone/answer": .failure(gone)
      case "POST messages/off/answer":
        .failure(.refused(message: "", code: "E", reason: "personal-off", status: 409))
      default: .success([:])
      }
    }
    for id in ["gone", "off", "good"] { outbox.add(.done, to: id, host: "a") }
    #expect(await !outbox.flush(host: "a", over: host))
    #expect(host.routes.count == 3 && outbox.waiting(for: "a").map(\.message) == ["off"])
  }

  /// A call that this phone cancelled looks like a refused one.
  @Test func aCancelledCallKeepsTheAnswer() async {
    let cut = RemoteError.refused(message: "", code: "E_BAD_REQUEST", reason: "aborted", status: 400)
    let host = PersonalHost { _, _ in .failure(cut) }
    outbox.add(.done, to: "m", host: "a")
    #expect(await !outbox.flush(host: "a", over: host) && outbox.waiting(for: "a").count == 1)
  }

  @Test func aButtonOfANotificationUsesItsOwnConnection() async {
    let host = PersonalHost()
    outbox.add(.done, to: "m", host: "a")
    host.link.yield(.connecting)
    host.link.yield(.offline(.unreachable, retryAt: nil))
    host.link.yield(.online(.relay))
    #expect(await outbox.deliver(host: "a", over: host))
    #expect(outbox.waiting(for: "a").isEmpty && host.isStopped.withLock { $0 })
  }

  @Test func aButtonGivesUpInTime() async throws {
    let host = PersonalHost(), time = ManualClock()
    outbox.add(.done, to: "m", host: "a")
    host.link.yield(.connecting)
    let work = Task { await outbox.deliver(host: "a", over: host, clock: time) }
    try await time.pass(.seconds(20))
    #expect(await !work.value && host.isStopped.withLock { $0 } && outbox.waiting(for: "a").count == 1)
    // The pairing ended: no try can help.
    let refusing = PersonalHost()
    refusing.link.yield(.offline(.sharingOff, retryAt: nil))
    #expect(await !outbox.deliver(host: "a", over: refusing) && outbox.waiting(for: "a").count == 1)
  }

  @Test func aNotificationOfAnotherComputerDoesNothing() async {
    let vault = HostVault(defaults: MemoryDefaults(), secrets: MemorySecretStore())
    await outbox.press(.done, on: PushNotice(host: "x", subject: "tell:m", id: "i", role: .tell), vault: vault)
    #expect(outbox.all.isEmpty)
  }
}
