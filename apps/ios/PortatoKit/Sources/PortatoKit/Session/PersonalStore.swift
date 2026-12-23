import Foundation
import Observation

/// Personal of one computer: its state, the lists that a page shows, and the actions on them. The computer has the
/// records. This store keeps the last known ones, so that a page has something to show without a link.
@MainActor @Observable
public final class PersonalStore {
  /// What a page can show. A list is loaded again only while a page uses it and its number in the state moved.
  public enum List: Sendable, Hashable, CaseIterable { case thread, today, messages, jobs, notes, changes, settings }

  public enum Problem: Sendable, Equatable {
    /// The host has no Personal.
    case tooOld
    case failed(String)
  }

  /// Which notes the Memory page shows.
  public struct NoteFilter: Sendable, Equatable {
    public var query = ""
    public var kind: NoteKind?
    public init(query: String = "", kind: NoteKind? = nil) { (self.query, self.kind) = (query, kind) }
  }

  /// Nil until the first answer, or the copy of an earlier one.
  public private(set) var state: PersonalState?
  public private(set) var problem: Problem?
  /// When the computer last said its state; nil for a state from the copy.
  public private(set) var stateAt: Date?
  /// When the computer last said something. Without a link the lists are from then.
  public private(set) var heardAt: Date?
  public private(set) var today: PersonalToday?
  public private(set) var jobs: [PersonalJob]?
  public private(set) var notes: [PersonalNote]?
  public private(set) var noteCount = 0
  public private(set) var hasMoreNotes = false
  public private(set) var filter = NoteFilter()
  /// By their number.
  public private(set) var changes: [Int: NoteChange] = [:]
  /// What is for the brief comes as a message without a notification then.
  public private(set) var isBriefOff = false
  /// The model that the person chose for Personal; nil for the one that the computer starts with.
  public private(set) var modelId: String?
  /// What came with the last list of the messages while a page had them open, oldest first. VoiceOver says it.
  public private(set) var arrived: [PersonalMessage] = []
  /// The time of the newest message that such a page has. Nil: the next list is its first.
  @ObservationIgnored private var newestAt: Date?
  /// The messages that made their job quieter on this phone.
  public private(set) var quieted: Set<String> = []
  /// Newest first: the ids of ``messages``.
  private var newest: [String]?
  public private(set) var hasMoreMessages = false
  /// Every message that the app read since it opened the computer.
  private var known: [String: PersonalMessage] = [:]
  /// Why a list could not load.
  public private(set) var failures: [List: String] = [:]
  public let thread = PersonalThread()
  /// What the next message is about.
  public var subject: PersonalSubject?

  /// A message that did not go while the person already wrote the next one.
  public struct Unsent: Identifiable {
    public let id = UUID()
    public let draft: Draft.Sent
    public let about: PersonalSubject?
  }
  /// Oldest first. Each one stays until it goes or the person throws it away.
  public private(set) var unsent: [Unsent] = []

  /// A message that is on its way. The first one of a session waits until its agent runs.
  public struct Sending: Equatable {
    public let message: UserMessage
    /// What it answers or changes, in words.
    public let about: String?
    /// The live part when it was sent, and how many rows that one had: nil when they were not here yet.
    fileprivate let from: String?
    fileprivate let rows: Int?
    fileprivate let number: Int
    /// The part and the turn that took it. Nil until the computer answers.
    fileprivate var session: String?
    fileprivate var turn: String?
  }
  private var out: Sending?
  /// Goes up with each message that the person sends here, also when it fails. The page then shows its end.
  public private(set) var sends = 0
  private struct KeptEdit {
    var edit: PlanEdit
    var version: Date?
  }
  /// What the person typed in the small editor of a job, by its id, while a notification took them to another page.
  @ObservationIgnored private var edits: [String: KeptEdit] = [:]

  private struct Load {
    var users = 0
    var isRunning = false
    var isStale = false
    /// The numbers of the state that the list is from.
    var seen: [Int]?
  }
  @ObservationIgnored private var loads: [List: Load] = [:]
  @ObservationIgnored private var todayAt: Date?
  @ObservationIgnored private var laterToday: Task<Void, Never>?
  static let todayPause: TimeInterval = 5
  private var settled: Date?
  @ObservationIgnored private var typedAt: Date?
  /// Opened on this phone, and the computer did not say yet that it knows.
  @ObservationIgnored private var read: Set<String> = []
  @ObservationIgnored private var isFlushing = false
  /// Goes up when the lists start again. An answer to a question from before it does not count.
  @ObservationIgnored private var round = 0
  /// Which notes ``notes`` has.
  @ObservationIgnored private var listed: NoteFilter?
  private struct Sent {
    var text: String
    var attachments: [Attachment]
    var pasted: [String]?
    var about: PersonalSubject?
  }
  @ObservationIgnored private var lastSent: Sent?
  @ObservationIgnored private var isAsking = false
  @ObservationIgnored private var channel: (any HostChannel)?
  @ObservationIgnored private var host = ""
  @ObservationIgnored private let outbox: TellOutbox
  @ObservationIgnored private let copyFolder: URL?
  @ObservationIgnored private var copy: PersonalCopy?
  /// The answers behind the lists, as the copy keeps them.
  @ObservationIgnored private var raw: [String: JSON] = [:]
  /// The number of the notes in ``raw``.
  @ObservationIgnored private var savedNotes: Int?
  @ObservationIgnored private var writing: Task<Void, Never>?
  @ObservationIgnored private var isCopyOld = false
  @ObservationIgnored private let now: () -> Date

  /// `copies`: the folder of the copies; nil keeps none.
  public init(
    outbox: TellOutbox = TellOutbox(), copies: URL? = nil, now: @escaping () -> Date = { .now }
  ) {
    self.outbox = outbox
    copyFolder = copies
    self.now = now
  }

  /// The folder of the app's own copies.
  public nonisolated static var copies: URL? { PersonalCopy.folder }

  /// How many things wait for the person.
  public var needs: Int { state?.isRunning == true ? state?.needs ?? 0 : 0 }
  /// A message that nobody opened.
  public var hasNews: Bool { state?.isRunning == true && state?.unread.isEmpty == false }

  // MARK: The host

  func connect(_ channel: any HostChannel, host: String) {
    self.channel = channel
    self.host = host
    round += 1
    (isAsking, isFlushing, todayAt) = (false, false, nil)
    loads = loads.mapValues { Load(users: $0.users) }
    out = nil
    thread.connect(channel)
    guard copy == nil, let copyFolder else { return }
    copy = PersonalCopy(host: host, folder: copyFolder)
    if state == nil, let saved = copy?.read() { restore(saved) }
  }

  /// After a new link: what waited, and the state for a page that still has none. A list that did not load is asked for
  /// again with the state that the link brings.
  func linked() {
    Task {
      await sendWaiting()
      await sendRead()
    }
    for list in failures.keys { loads[list]?.seen = nil }
    if let live = thread.live { Task { await live.releaseEdits() } }
    if isInUse, state == nil || problem != nil { ask() }
  }

  private var isInUse: Bool { loads.values.contains { $0.users > 0 } }

  /// The page opened: asks a computer that did not say its state by itself. An older one never does.
  public func ask() {
    guard !isAsking else { return }
    isAsking = true
    Task {
      defer { isAsking = false }
      do throws(RemoteError) {
        take(try await call("GET", "/api/personal/state").state)
      } catch {
        switch error {
        case .refused(_, _, _, 404): (problem, state) = (.tooOld, nil)
        case .disconnected: break
        default: if state == nil { problem = .failed(error.message) }
        }
      }
    }
  }

  /// The state as the event `personal` or an answer has it.
  func take(_ json: JSON) {
    guard json.object != nil else { return }
    var next = PersonalState(json)
    let waiting = outbox.waiting(for: host), old = state
    next.unread.removeAll { id in read.contains(id) || waiting.contains { $0.message == id } }
    problem = nil
    (stateAt, heardAt) = (now(), now())
    if next != old { state = next }
    raw["state"] = json
    if !next.isSetUp {
      if old?.isSetUp != false { forgetLists() }
    } else {
      thread.follow(next.conversationId)
      if next.problem == nil, next.rev.notes != savedNotes { renewNotes() }
    }
    save()
    for list in List.allCases { check(list) }
    // The computer was too slow for these, and the link is still the same.
    if !waiting.isEmpty { Task { await sendWaiting() } }
  }

  private func forgetLists() {
    round += 1
    (today, jobs, notes, noteCount, hasMoreNotes, listed) = (nil, nil, nil, 0, false, nil)
    (newest, hasMoreMessages, known, changes, failures) = (nil, false, [:], [:], [:])
    (subject, read, todayAt, isBriefOff, quieted, unsent, edits) = (nil, [], nil, false, [], [], [:])
    (arrived, newestAt, modelId, out) = ([], nil, nil, nil)
    thread.clear()
    raw = raw.filter { $0.key == "state" }
    loads = loads.mapValues { Load(users: $0.users) }
  }

  /// The pairing ended: nothing of the computer stays on this phone.
  func forget() {
    writing?.cancel()
    Task { [writing, copy] in
      await writing?.value
      copy?.remove()
    }
    copy = nil
    forgetLists()
    (state, stateAt, heardAt) = (nil, nil, nil)
  }

  private func call(_ method: String, _ path: String, _ body: JSON? = nil) async throws(RemoteError) -> JSON {
    guard let channel else { throw .disconnected }
    let start = round
    let answer = try await channel.call(method, path, body)
    // Personal was deleted meanwhile: nothing of it may come back.
    guard start == round else { throw .disconnected }
    return answer
  }

  private func path(_ route: String, _ query: [String: String?]) -> String {
    var parts = URLComponents()
    parts.path = "/api/personal/" + route
    let items = query.compactMap { name, value in value.map { URLQueryItem(name: name, value: $0) } }
    if !items.isEmpty { parts.queryItems = items.sorted { $0.name < $1.name } }
    return parts.portatoPath
  }

  // MARK: Lists

  /// Keeps a list current until the calling task ends.
  public func use(_ list: List) async {
    if list == .messages, loads[list, default: Load()].users == 0, loads[list]?.seen != numbers(list) { newestAt = nil }
    loads[list, default: Load()].users += 1
    defer { loads[list, default: Load(users: 1)].users -= 1 }
    if failures[list] != nil { loads[list]?.seen = nil }
    if state == nil || problem != nil { ask() }
    check(list)
    while !Task.isCancelled { try? await Task.sleep(for: .seconds(3600)) }
  }

  /// The numbers of the state that say whether a list is old.
  private func numbers(_ list: List) -> [Int]? {
    guard let rev = state?.rev else { return nil }
    return switch list {
    case .thread: [rev.thread]
    case .messages: [rev.messages]
    case .jobs: [rev.jobs]
    case .notes, .changes: [rev.notes]
    case .settings: [rev.settings]
    case .today: [rev.messages, rev.jobs, rev.notes, rev.settings]
    }
  }

  private func check(_ list: List) {
    guard let load = loads[list], load.users > 0, let state, state.problem == nil, state.isSetUp,
      state.isOn || list == .notes || list == .changes, load.seen != numbers(list)
    else { return }
    if list == .today, let last = todayAt, case let wait = Self.todayPause - now().timeIntervalSince(last), wait > 0 {
      guard laterToday == nil else { return }
      laterToday = Task { [weak self] in
        try? await Task.sleep(for: .seconds(wait))
        self?.laterToday = nil
        self?.check(.today)
      }
      return
    }
    reload(list)
  }

  public func reload(_ list: List) {
    guard channel != nil else { return }
    if loads[list, default: Load()].isRunning { return loads[list, default: Load()].isStale = true }
    loads[list, default: Load()].isRunning = true
    if list == .today { todayAt = now() }
    let start = round
    Task {
      var isAgain = true, isCut = false
      while isAgain {
        loads[list, default: Load()].isStale = false
        let numbers = numbers(list)
        do throws(RemoteError) {
          try await load(list)
          guard start == round else { return }
          failures[list] = nil
          heardAt = now()
          loads[list, default: Load()].seen = numbers
          save()
        } catch {
          guard start == round else { return }
          isCut = error == .disconnected
          if list == .notes { findHere() }
          if !isCut {
            // Not again before the number moves or the person asks.
            failures[list] = error.message
            loads[list, default: Load()].seen = numbers
          }
        }
        isAgain = loads[list, default: Load()].isStale
      }
      loads[list, default: Load()].isRunning = false
      // The next link brings a new state, and that asks again.
      if !isCut { check(list) }
    }
  }

  private func load(_ list: List) async throws(RemoteError) {
    switch list {
    case .thread: try await thread.load { [weak self] in self?.keep($0) }
    case .today: showToday(try await call("GET", "/api/personal/today"))
    case .messages: try await loadMessages()
    case .jobs: showJobs(try await call("GET", "/api/personal/jobs"))
    case .notes: try await loadNotes()
    case .changes:
      let answer = try await call("GET", "/api/personal/changes")
      for change in answer.changes.array.compactMap(NoteChange.init) { changes[change.id] = change }
    case .settings:
      let settings = try await call("GET", "/api/personal/settings").settings
      showSettings(brief: settings.brief.on, model: settings.modelId)
    }
  }

  /// The phone keeps only these two of the settings.
  private func showSettings(brief: JSON, model: JSON) {
    (raw["brief"], raw["model"]) = (brief, model)
    if isBriefOff != (brief.bool == false) { isBriefOff.toggle() }
    if modelId != model.string { modelId = model.string }
  }

  /// The times of Personal in words.
  public func times(at now: Date = .now) -> PersonalTimes { PersonalTimes(zone: state?.zone, now: now) }

  /// A look that found nothing moves no number. So `list` is read again while the calling task runs, at most once in
  /// each `pause`.
  public func lookAgain(_ list: List, each pause: Duration = .seconds(60)) async {
    while !Task.isCancelled {
      try? await Task.sleep(for: pause)
      if !Task.isCancelled, isOutOfDate(list), loads[list]?.isRunning != true { reload(list) }
    }
  }

  /// A monitor looked since the list came, or it can have looked.
  private func isOutOfDate(_ list: List) -> Bool {
    switch list {
    case .jobs:
      jobs?.contains { $0.kind == .monitor && $0.state == .on && $0.nextAt.map { $0 <= now() } == true } == true
    case .today: today.map { $0.watching > 0 } == true
    default: false
    }
  }

  private func showToday(_ json: JSON) {
    let next = PersonalToday(json)
    raw["today"] = json
    if next != today { today = next }
    if let brief = next.brief { keep([brief]) }
  }

  private func showJobs(_ json: JSON) {
    raw["jobs"] = json
    let next = json.jobs.array.compactMap(PersonalJob.init)
    if next != jobs { jobs = next }
  }

  // MARK: Messages

  /// Newest first.
  public var messages: [PersonalMessage]? { newest.map { $0.compactMap { known[$0] } } }
  public func message(_ id: String) -> PersonalMessage? { known[id] }

  private func keep(_ messages: [PersonalMessage]) {
    let waiting = outbox.waiting(for: host)
    for var message in messages {
      let old = known[message.id]
      // Lists come without the report.
      if message.report == nil, message.hasReport { message.report = old?.report }
      if read.contains(message.id) { message.isRead = true }
      if let answer = waiting.last(where: { $0.message == message.id })?.answer { show(answer, on: &message) }
      if message != old { known[message.id] = message }
    }
  }

  private func loadMessages() async throws(RemoteError) {
    var answer = try await call("GET", "/api/personal/messages")
    var list = answer.messages.array.compactMap(PersonalMessage.init)
    // An open card further up can have an answer from another device by now.
    if answer.hasMore.bool == true, let last = list.last?.at,
      known.values.contains(where: { $0.state != .done && $0.at < last })
    {
      answer = try await call("GET", path("messages", ["limit": "100"]))
      list = answer.messages.array.compactMap(PersonalMessage.init)
    }
    raw["messages"] = answer
    showMessages(list, hasMore: answer.hasMore.bool ?? false)
    if let last = newestAt, case let new = list.filter({ $0.at > last }), !new.isEmpty { arrived = new.reversed() }
    newestAt = max(newestAt ?? .distantPast, list.first?.at ?? .distantPast)
  }

  private func showMessages(_ list: [PersonalMessage], hasMore: Bool) {
    let ids = Set(list.map(\.id)), last = list.last?.at ?? .distantPast
    // What the computer deleted: the page has everything that is newer than its end.
    for (id, message) in known where !ids.contains(id) && (!hasMore || message.at > last) { known[id] = nil }
    keep(list)
    let older = (messages ?? []).filter { !ids.contains($0.id) && $0.at < last }
    // The end of the new page touches the older ones only when nothing is between them.
    let isWhole = !older.isEmpty && newest.map { !ids.isDisjoint(with: $0) } == true
    let next = list.map(\.id) + (isWhole ? older.map(\.id) : [])
    if next != newest { newest = next }
    if !isWhole { hasMoreMessages = hasMore }
  }

  public func loadMoreMessages() async throws(RemoteError) {
    guard hasMoreMessages, let last = newest?.last else { return }
    let answer = try await call("GET", path("messages", ["before": last]))
    guard newest?.last == last else { return }
    let list = answer.messages.array.compactMap(PersonalMessage.init)
    keep(list)
    let ids = Set(newest ?? [])
    newest = (newest ?? []) + list.map(\.id).filter { !ids.contains($0) }
    hasMoreMessages = !list.isEmpty && answer.hasMore.bool ?? false
  }

  /// The message with its long form.
  @discardableResult
  public func open(message id: String) async throws(RemoteError) -> PersonalMessage {
    let answer = try await call("GET", "/api/personal/messages/\(id)")
    guard let message = PersonalMessage(answer.message) else { throw .unknownOutcome }
    keep([message])
    return known[id] ?? message
  }

  public func isUnread(_ id: String) -> Bool { state?.unread.contains(id) ?? false }

  /// The cards that were on the screen.
  public func markRead(_ ids: [String]) {
    let unread = ids.filter(isUnread)
    guard !unread.isEmpty else { return }
    state?.unread.removeAll { unread.contains($0) }
    for id in unread { known[id]?.isRead = true }
    read.formUnion(unread)
    Task { await sendRead() }
  }

  /// Without a link the ids wait for the next one.
  private func sendRead() async {
    let ids = read.sorted()
    guard !ids.isEmpty else { return }
    do throws(RemoteError) {
      _ = try await call("POST", "/api/personal/messages/read", ["ids": .array(ids.map(JSON.string))])
    } catch {
      guard case .refused = error else { return }
    }
    read.subtract(ids)
  }

  public enum Delivery: Sendable, Equatable {
    case sent
    /// The computer gets it with the next link.
    case waits
  }

  /// Answers a message. Without a link the answer waits on this phone for a day.
  @discardableResult
  public func answer(_ id: String, _ answer: MessageAnswer) async throws(RemoteError) -> Delivery {
    let before = known[id]
    // "This evening" is that of the computer, also when it hears of it later.
    let fixed = answer.fixed(now: now(), calendar: times().hostCalendar)
    show(fixed, on: id)
    outbox.drop(message: id, host: host)
    do throws(RemoteError) {
      let result = try await call("POST", "/api/personal/messages/\(id)/answer", answer.json)
      if let message = PersonalMessage(result.message) { keep([message]) }
      if answer == .quieter { quieted.insert(id) }
      return .sent
    } catch {
      switch error {
      case .disconnected, .unknownOutcome, .timeout:
        outbox.add(fixed, to: id, host: host)
        // The link can still be there, and then no new one sends it.
        if error != .disconnected { sendLater() }
        return .waits
      case .refused(_, _, _, 404): return .sent
      case .refused:
        if let before { known[id] = before }
        throw error
      }
    }
  }

  /// What the answer does, before the computer says so.
  private func show(_ answer: MessageAnswer, on id: String) {
    state?.unread.removeAll { $0 == id }
    guard var message = known[id] else { return }
    show(answer, on: &message)
    known[id] = message
  }

  private func show(_ answer: MessageAnswer, on message: inout PersonalMessage) {
    message.isRead = true
    switch answer {
    case .done, .quieter: message.state = .done
    case .later(let until):
      guard message.state != .done else { return }
      message.state = .later
      if case .at(let date) = until { message.laterUntil = date }
    }
  }

  public func finish(_ ids: [String]) async throws(RemoteError) {
    _ = try await call("POST", "/api/personal/messages/done", ["ids": .array(ids.map(JSON.string))])
    for id in ids { show(.done, on: id) }
  }

  func sendWaiting() async {
    guard let channel, !isFlushing, !outbox.waiting(for: host).isEmpty else { return }
    isFlushing = true
    defer { isFlushing = false }
    await outbox.flush(host: host, over: channel)
  }

  private func sendLater() {
    Task { [weak self] in
      try? await Task.sleep(for: .seconds(10))
      await self?.sendWaiting()
    }
  }

  // MARK: Thread

  /// The message for which nothing was set, until the person takes care of it here.
  public var notSet: PersonalState.NotSet? { state?.notSet.flatMap { $0.at == settled ? nil : $0 } }

  /// The person set the reminder or saved the note of the message of `at`.
  public func settle(_ at: Date) { settled = at }

  /// The rows of the page, oldest first. Before the first session, and until the parts are here, these are the messages
  /// alone.
  public func rows(now: Date = .now) -> [PersonalRow] {
    if thread.isEmpty || !thread.isLoaded {
      let part = ThreadPart(new: "", startedAt: .distantPast)
      let piece = ThreadPiece(part: part, entries: [], messages: messages ?? [])
      return PersonalRow.make([piece], news: thread.news, now: now)
    }
    return PersonalRow.make(thread.pieces(known.values), news: thread.news, now: now)
  }

  public var hasEarlier: Bool { thread.isLoaded && (thread.isEmpty ? hasMoreMessages : thread.hasEarlier) }

  /// The newest message that nobody opened is here, and with it the others that are new.
  public var hasNewestUnread: Bool { state?.unread.first.map { known[$0] != nil } ?? true }

  /// The page opened, and its cards are here: the first one that nobody saw gets the line above it, once for each
  /// visit. An older one that is not on the page gets none.
  public func beginVisit() {
    guard thread.isLoaded, !thread.hasNews, hasNewestUnread, let unread = state?.unread else { return }
    let shown = Set(rows().map(\.id))
    thread.open(unread: unread.filter { shown.contains("card:\($0)") })
  }

  public func showEarlier() async throws(RemoteError) {
    if thread.isEmpty { return try await loadMoreMessages() }
    try await thread.earlier { [weak self] in self?.keep($0) }
  }

  /// Sends a message of the person. The computer picks the session. `pasted` are the parts that were not typed; without
  /// the list the computer takes every long text as pasted.
  public func send(
    _ text: String, attachments: [Attachment] = [], pasted: [String]?, about: PersonalSubject? = nil
  ) async throws(RemoteError) {
    let sent = Sent(text: text, attachments: attachments, pasted: pasted, about: about), live = thread.live
    // One that waits for the end of an answer shows in the queue.
    if let live, live.state.isBusy || live.state.isCompacting {
      try await post(sent)
      return
    }
    let entries = live?.state.entries ?? [], place = entries.count(where: \.isFromPerson), number = sends
    let isKnown = live?.state.isLoaded ?? true
    var message = UserMessage(["text": .string(text)])
    message.attachments = attachments.map(\.shown)
    out = Sending(
      message: message, about: about?.title, from: live?.id, rows: isKnown ? entries.count : nil, number: number)
    if let live, isKnown { thread.keep(subject: about?.title, at: place, in: live.id) }
    do throws(RemoteError) {
      let (session, turn, isQueued) = try await post(sent)
      if session != live?.id, !isQueued { thread.keep(subject: about?.title, at: 0, in: session) }
      guard out?.number == number else { return }
      out?.session = session
      out?.turn = turn
      if isQueued { out = nil }
    } catch {
      if out?.number == number { out = nil }
      if let live, isKnown { thread.keep(subject: nil, at: place, in: live.id) }
      throw error
    }
  }

  /// The message that is on its way, as long as the live part does not have it.
  public var sending: Sending? {
    guard let out else { return nil }
    guard let live = thread.live else { return out.session == nil ? out : nil }
    if let session = out.session, session != live.id { return nil }
    // Its turn ended, also when the agent never took the message.
    if let turn = out.turn, live.state.lastEnd?.turnId == turn { return nil }
    guard let rows = live.id == out.from ? out.rows : 0 else {
      guard case .user(let last) = live.state.entries.last(where: \.isFromPerson)?.body else { return out }
      return last.text == out.message.text ? nil : out
    }
    return live.state.entries.dropFirst(rows).contains(where: \.isFromPerson) ? nil : out
  }

  /// The result: the session and the turn that took the message, and whether it waits there for the end of an answer.
  @discardableResult
  private func post(_ message: Sent) async throws(RemoteError) -> (session: String, turn: String?, isQueued: Bool) {
    sends += 1
    lastSent = message
    var body: [String: JSON] = ["text": .string(message.text)]
    if let pasted = message.pasted { body["pasted"] = .array(pasted.map(JSON.string)) }
    if !message.attachments.isEmpty { body["attachments"] = .array(message.attachments.map(\.json)) }
    if let about = message.about { body["about"] = .string(about.about) }
    let sent = ThreadStore.Sent(text: message.text, attachments: message.attachments, plan: nil)
    thread.live?.remember(sent)
    let answer = try await call("POST", "/api/personal/prompt", .object(body))
    guard let session = answer.conversationId.string else { throw .unknownOutcome }
    if thread.live?.id != session {
      thread.follow(session)
      thread.live?.remember(sent)
    }
    if let about = message.about, about.kind == .message { show(.done, on: about.id) }
    return (session, answer.reply.turnId.string, answer.reply.queued.string != nil)
  }

  /// Lets an answer that was too long go on.
  public func goOn() async throws(RemoteError) {
    try await post(Sent(text: "continue", attachments: [], pasted: nil, about: nil))
  }

  /// Keeps a message that did not go beside the one in the message box.
  public func keep(unsent draft: Draft.Sent, about: PersonalSubject?) {
    unsent.append(Unsent(draft: draft, about: about))
  }

  public func discard(unsent id: Unsent.ID) { unsent.removeAll { $0.id == id } }

  /// Sends a kept message again.
  public func send(unsent item: Unsent) async throws(RemoteError) {
    try await send(item.draft.text, attachments: item.draft.attachments, pasted: item.draft.pasted, about: item.about)
    discard(unsent: item.id)
  }

  /// Sends a message of the thread once more, as this phone sent it when it was the last one from here.
  public func send(again text: String) async throws(RemoteError) {
    guard let sent = lastSent, sent.text == text else { return try await send(text, pasted: nil) }
    try await send(text, attachments: sent.attachments, pasted: sent.pasted, about: sent.about)
  }

  /// Tells the computer that the person writes, so that no background run starts now.
  public func typing() {
    guard state?.isRunning == true, typedAt.map({ now().timeIntervalSince($0) > 10 }) ?? true else { return }
    typedAt = now()
    Task { _ = try? await call("POST", "/api/personal/typing") }
  }

  // MARK: Jobs

  public func job(_ id: String?) -> PersonalJob? { id.flatMap { id in jobs?.first { $0.id == id } } }

  /// When a job that is on comes next. The pause of Personal holds routines and monitors, but no reminder and no task.
  public func next(_ job: PersonalJob, at now: Date) -> String? {
    let times = times(at: now), isHeld = job.kind == .routine || job.kind == .monitor
    guard let state, state.isPaused, isHeld, job.state == .on else { return times.next(job) }
    return times.paused(until: state.pausedUntil)
  }

  private func take(job json: JSON) throws(RemoteError) {
    guard let job = PersonalJob(json) else { throw .unknownOutcome }
    guard var list = jobs else { return }
    if let index = list.firstIndex(where: { $0.id == job.id }) { list[index] = job } else { list.insert(job, at: 0) }
    jobs = list
  }

  /// Turn on and Not now, for a draft and for a change of a job that is on. The computer refuses with 409 when the job
  /// is not the one that the person saw.
  public func answer(proposal job: PersonalJob, accept: Bool) async throws(RemoteError) {
    let body: JSON = ["accept": .bool(accept), "seen": job.updatedAt.milliseconds]
    do throws(RemoteError) {
      try take(job: try await call("POST", "/api/personal/jobs/\(job.id)/proposal", body).job)
    } catch {
      if case .refused(_, _, _, 404 ... 409) = error { reload(.jobs) }
      throw error
    }
  }

  public func setJob(_ id: String, _ state: JobState, until: When? = nil) async throws(RemoteError) {
    var body: [String: JSON] = ["state": .string(state.rawValue)]
    if let until { body["until"] = until.json }
    try take(job: try await call("POST", "/api/personal/jobs/\(id)/state", .object(body)).job)
    if state == .on { editMessages(of: id) { $0.hasEndedJob = false } }
  }

  /// What an action did to a job, on its messages, before the computer says so.
  private func editMessages(of job: String, _ edit: (inout PersonalMessage) -> Void) {
    for (id, message) in known where message.jobId == job {
      var next = message
      edit(&next)
      if next != message { known[id] = next }
    }
  }

  /// Changes the title and the plan. What stays the same is not sent. A new time turns a job on that ended: the computer
  /// keeps the time and nothing else.
  public func change(_ job: PersonalJob, title: String, plan: JobPlan) async throws(RemoteError) {
    var body: [String: JSON] = [:]
    if title != job.title { body["title"] = .string(title) }
    if plan != job.input.plan { body["plan"] = plan.json }
    guard !body.isEmpty else { return }
    try take(job: try await call("PATCH", "/api/personal/jobs/\(job.id)", .object(body)).job)
    if job.state == .ended, body["plan"] != nil { try await setJob(job.id, .on) }
  }

  /// Undo of Less of this: the job tells with messages again.
  public func tellAgain(_ jobId: String) async throws(RemoteError) {
    try take(job: try await call("PATCH", "/api/personal/jobs/\(jobId)", ["delivery": "message"]).job)
    quieted = quieted.filter { known[$0]?.jobId != jobId }
  }

  public func add(_ input: JobInput) async throws(RemoteError) {
    try take(job: try await call("POST", "/api/personal/jobs", input.json).job)
  }

  /// The next times of a plan. `job`: the stored job that asks. The computer looks at a target in a question, and one
  /// that the agent wrote may get nothing before the person turned the job on. By its id the computer knows this.
  public func preview(_ input: JobInput, of job: String? = nil) async throws(RemoteError) -> JobPreview {
    var body = input.json.object ?? [:]
    if let job { body["jobId"] = .string(job) }
    return JobPreview(try await call("POST", "/api/personal/jobs/preview", .object(body)))
  }

  /// What the person typed in the editor of `job` and did not save. Nil when the job changed since then.
  public func keptEdit(of job: String, version: Date?) -> PlanEdit? {
    edits[job].flatMap { $0.version == version ? $0.edit.again(now: now()) : nil }
  }

  /// Nil: the person saved it or cancelled.
  public func keep(_ edit: PlanEdit?, of job: String, version: Date?) {
    edits[job] = edit.map { KeptEdit(edit: $0, version: version) }
  }

  /// A job with its last runs, newest first. One that ended long ago is in no list.
  public func open(job id: String) async throws(RemoteError) -> (job: PersonalJob, runs: [PersonalRun]) {
    let answer = try await call("GET", "/api/personal/jobs/\(id)")
    guard let job = PersonalJob(answer.job) else { throw .unknownOutcome }
    if self.job(id) != nil { try take(job: answer.job) }
    return (job, answer.runs.array.compactMap(PersonalRun.init))
  }

  public func run(_ jobId: String) async throws(RemoteError) {
    _ = try await call("POST", "/api/personal/jobs/\(jobId)/run")
  }

  /// What a run did and wrote.
  public func open(run id: String) async throws(RemoteError) -> RunDetail {
    guard let detail = RunDetail(try await call("GET", "/api/personal/runs/\(id)")) else { throw .unknownOutcome }
    return detail
  }

  public func stop(run id: String) async throws(RemoteError) {
    _ = try await call("POST", "/api/personal/runs/\(id)/stop")
  }

  /// Undo is ``restore(job:)``, for a day.
  public func delete(job id: String) async throws(RemoteError) {
    do throws(RemoteError) {
      _ = try await call("DELETE", "/api/personal/jobs/\(id)")
    } catch {
      guard case .refused(_, _, _, 404) = error else { throw error }
    }
    jobs?.removeAll { $0.id == id }
    editMessages(of: id) { $0.isJobGone = true }
  }

  public func restore(job id: String) async throws(RemoteError) {
    try take(job: try await call("POST", "/api/personal/jobs/\(id)/restore").job)
    editMessages(of: id) { $0.isJobGone = false }
  }

  // MARK: Notes

  public func find(_ filter: NoteFilter) {
    guard filter != self.filter else { return }
    self.filter = filter
    // Without a link the next one asks for it.
    loads[.notes]?.seen = nil
    reload(.notes)
  }

  private func query(before: String? = nil, limit: Int? = nil) -> String {
    let words = filter.query.trimmingCharacters(in: .whitespacesAndNewlines)
    return path(
      "notes",
      [
        "query": words.isEmpty ? nil : words, "kind": filter.kind?.rawValue, "before": before,
        "limit": limit.map(String.init),
      ])
  }

  /// The most notes in one answer, and how many come without a number.
  static let mostNotes = 500, notePage = 100

  private func loadNotes() async throws(RemoteError) {
    let asked = filter, numbers = numbers(.notes)
    // What the person loaded with Show more stays on the page.
    let count = asked == listed ? min(notes?.count ?? 0, Self.mostNotes) : 0
    let answer = try await call("GET", query(limit: count > Self.notePage ? count : nil))
    guard asked == filter else { return }
    if asked == NoteFilter(), numbers == self.numbers(.notes) {
      raw["notes"] = answer
      savedNotes = state?.rev.notes
    }
    showNotes(answer)
  }

  private func showNotes(_ json: JSON) {
    let next = json.notes.array.compactMap(PersonalNote.init)
    if next != notes { notes = next }
    noteCount = json.total.int ?? next.count
    hasMoreNotes = json.hasMore.bool ?? false
    listed = filter
  }

  /// The computer did not answer: the notes of the copy that have the words.
  private func findHere() {
    guard filter != listed, let saved = raw["notes"] else { return }
    let words = filter.query.split(whereSeparator: \.isWhitespace)
    let found = saved.notes.array.compactMap(PersonalNote.init).filter { note in
      (filter.kind == nil || note.kind == filter.kind) && words.allSatisfy { note.text.localizedStandardContains($0) }
    }
    (notes, noteCount, hasMoreNotes, listed) = (found, found.count, false, filter)
  }

  /// The notes changed. One that is gone from the computer must go from the copy too, so it is made again.
  private func renewNotes() {
    guard raw["notes"] != nil else { return }
    raw["notes"] = nil
    guard loads[.notes]?.users ?? 0 == 0 else { return }
    (notes, noteCount, hasMoreNotes, filter, listed) = (nil, 0, false, NoteFilter(), nil)
    reload(.notes)
  }

  public func loadMoreNotes() async throws(RemoteError) {
    guard hasMoreNotes, let last = notes?.last?.id else { return }
    let asked = filter
    let answer = try await call("GET", query(before: last))
    guard asked == filter, notes?.last?.id == last else { return }
    let more = answer.notes.array.compactMap(PersonalNote.init), ids = Set((notes ?? []).map(\.id))
    notes = (notes ?? []) + more.filter { !ids.contains($0.id) }
    hasMoreNotes = !more.isEmpty && answer.hasMore.bool ?? false
  }

  public func add(note text: String, _ kind: NoteKind) async throws(RemoteError) {
    _ = try await call("POST", "/api/personal/notes", ["kind": .string(kind.rawValue), "text": .string(text)])
    if loads[.notes]?.users ?? 0 > 0 { reload(.notes) }
  }

  /// The words of the person become the note that the answer did not make.
  public func saveNote(
    _ notSet: PersonalState.NotSet, as text: String? = nil, _ kind: NoteKind = .fact
  ) async throws(RemoteError) {
    try await add(note: text ?? notSet.text, kind)
    settle(notSet.at)
  }

  public func change(note id: String, text: String) async throws(RemoteError) {
    let answer = try await call("PATCH", "/api/personal/notes/\(id)", ["text": .string(text)])
    guard let note = PersonalNote(answer.note) else { throw .unknownOutcome }
    if let index = notes?.firstIndex(where: { $0.id == note.id }) { notes?[index] = note }
  }

  /// The result is the change that Undo takes back; nil when the note was gone.
  public func delete(note id: String) async throws(RemoteError) -> Int? {
    var change: NoteChange?
    do throws(RemoteError) {
      change = NoteChange(try await call("DELETE", "/api/personal/notes/\(id)").change)
    } catch {
      guard case .refused(_, _, _, 404) = error else { throw error }
    }
    if notes?.contains(where: { $0.id == id }) == true { noteCount = max(0, noteCount - 1) }
    notes?.removeAll { $0.id == id }
    if var copy = raw["notes"]?.object {
      copy["notes"] = copy["notes"].map { .array($0.array.filter { $0.id.string != id }) }
      raw["notes"] = .object(copy)
      save()
    }
    return change?.id
  }

  public func undo(change id: Int) async throws(RemoteError) {
    _ = try await call("POST", "/api/personal/changes/\(id)/undo")
    changes[id]?.isUndone = true
    for list in [List.notes, .changes] where loads[list]?.users ?? 0 > 0 { reload(list) }
  }

  // MARK: Personal itself

  public func start(_ answers: PersonalStart) async throws(RemoteError) {
    take(try await call("POST", "/api/personal/start", answers.json).state)
  }

  public func turn(on isOn: Bool) async throws(RemoteError) {
    take(try await call("POST", "/api/personal/power", ["on": .bool(isOn)]).state)
  }

  /// Nil: until the person resumes it.
  public func pause(until: When?) async throws(RemoteError) {
    take(try await call("POST", "/api/personal/pause", ["until": until?.json ?? .null]).state)
  }

  public func resume() async throws(RemoteError) {
    take(try await call("POST", "/api/personal/resume").state)
  }

  /// The notes and jobs as a Markdown file.
  public func export() async throws(RemoteError) -> (name: String, text: String) {
    let answer = try await call("GET", "/api/personal/export")
    guard let text = answer.text.string else { throw .unknownOutcome }
    return (answer.name.string ?? "Personal.md", text)
  }

  // MARK: The copy on this phone

  private func restore(_ saved: JSON) {
    raw = (saved.lists.object ?? [:])
    guard let state = raw["state"] else { return }
    let waiting = outbox.waiting(for: host)
    self.state = PersonalState(state)
    self.state?.unread.removeAll { id in waiting.contains { $0.message == id } }
    heardAt = saved.at.date
    if let today = raw["today"] { showToday(today) }
    if let jobs = raw["jobs"] { showJobs(jobs) }
    if let brief = raw["brief"] { showSettings(brief: brief, model: raw["model"] ?? .null) }
    if let notes = raw["notes"] {
      showNotes(notes)
      savedNotes = self.state?.rev.notes
    }
    if let messages = raw["messages"] {
      showMessages(messages.messages.array.compactMap(PersonalMessage.init), hasMore: messages.hasMore.bool ?? false)
    }
  }

  /// Writes a moment later: the lists of one change come one after another.
  private func save() {
    isCopyOld = true
    guard let copy, writing == nil else { return }
    writing = Task { [weak self] in
      while let self, isCopyOld {
        try? await Task.sleep(for: .seconds(1))
        guard !Task.isCancelled else { return }
        isCopyOld = false
        await Self.write(["at": (heardAt ?? now()).milliseconds, "lists": .object(raw)], to: copy)
      }
      self?.writing = nil
    }
  }

  @concurrent
  private static func write(_ json: JSON, to copy: PersonalCopy) async { copy.write(json) }
}
