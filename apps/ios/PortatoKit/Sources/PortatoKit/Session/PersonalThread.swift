import Foundation
import Observation

/// The one conversation of Personal: a chain of sessions, loaded from the newest back. Only the newest one is live.
@MainActor @Observable
public final class PersonalThread {
  /// The page starts with this many rows, or this many parts.
  static let firstRows = 20
  static let firstParts = 3

  /// Newest first, as far back as this app asked.
  private var parts: [ThreadPart] = []
  private var hasMoreParts = false
  /// How many of the newest parts are on the page.
  private var shown = 0
  /// What a message of the person was about, by its place in its part.
  private var about: [String: [Int: String]] = [:]
  public private(set) var isLoaded = false
  public private(set) var isLoadingEarlier = false
  /// The live session. Its page follows it.
  public private(set) var live: ThreadStore?
  /// The first card that nobody had opened when the page opened. The line above it stays while the page is open.
  public private(set) var news: String?
  private var hasNews = false

  @ObservationIgnored private var stores: [String: ThreadStore] = [:]
  /// The parts whose rows are from after their end.
  @ObservationIgnored private var closed: Set<String> = []
  @ObservationIgnored private var channel: (any HostChannel)?

  func connect(_ channel: any HostChannel) {
    self.channel = channel
    // A store keeps its channel, so the parts are read again with the new one.
    clear()
  }

  /// Personal was deleted, or another pairing took its place.
  func clear() {
    (parts, hasMoreParts, shown, about, isLoaded) = ([], false, 0, [:], false)
    (live, news, hasNews) = (nil, nil, false)
    stores = [:]
    closed = []
  }

  public var hasEarlier: Bool { shown < parts.count || hasMoreParts }
  public var isEmpty: Bool { parts.isEmpty && live == nil }

  /// The store of one part: its rows, its pictures, and the actions of the live one.
  public func store(of session: String) -> ThreadStore? { stores[session] }

  func follow(_ session: String?) {
    guard live?.id != session else { return }
    live = session.flatMap { store($0) }
  }

  private func store(_ session: String) -> ThreadStore? {
    if let store = stores[session] { return store }
    guard let channel else { return nil }
    let store = ThreadStore(id: session, channel: channel)
    stores[session] = store
    return store
  }

  // MARK: Load

  /// Reads the list of parts and the rows of those that are on the page and not read yet. `keep` takes the cards.
  func load(_ keep: ([PersonalMessage]) -> Void) async throws(RemoteError) {
    guard let channel else { throw .disconnected }
    let answer = try await channel.call("GET", "/api/personal/thread", nil)
    guard self.channel === channel else { return }
    merge(answer.parts.array.compactMap(ThreadPart.init), hasMore: answer.hasMore.bool ?? false)
    if !isLoaded {
      try await fill(keep)
      isLoaded = true
    }
    for part in parts.prefix(shown) where needsRows(part) { try await read(part, keep) }
  }

  private func needsRows(_ part: ThreadPart) -> Bool {
    stores[part.id] == nil || about[part.id] == nil || (part.endedAt != nil && !closed.contains(part.id))
  }

  /// The first rows of the page.
  private func fill(_ keep: ([PersonalMessage]) -> Void) async throws(RemoteError) {
    var rows = 0
    shown = 0
    while rows < Self.firstRows, shown < Self.firstParts, shown < parts.count {
      rows += try await read(parts[shown], keep)
      shown += 1
    }
  }

  @discardableResult
  private func read(_ part: ThreadPart, _ keep: ([PersonalMessage]) -> Void) async throws(RemoteError) -> Int {
    guard let channel else { throw .disconnected }
    let answer: JSON
    do throws(RemoteError) {
      answer = try await channel.call("GET", "/api/personal/thread/\(part.id)", nil)
    } catch {
      // Deleted meanwhile: the next list does not have it.
      guard case .refused(_, _, _, 404) = error else { throw error }
      about[part.id] = [:]
      closed.insert(part.id)
      return 0
    }
    guard self.channel === channel, let body = await Self.body(answer) else { return 0 }
    keep(body.messages)
    about[part.id] = body.about
    if part.endedAt != nil { closed.insert(part.id) }
    store(part.id)?.show(
      ThreadState(entries: body.entries, metrics: body.metrics, transcriptError: body.transcriptError))
    return body.entries.count + body.messages.count
  }

  @concurrent
  private static func body(_ json: JSON) async -> ThreadPartBody? { ThreadPartBody(json) }

  /// Puts the newest page of the list before the parts that are known from an earlier page.
  private func merge(_ page: [ThreadPart], hasMore: Bool) {
    let oldest = shown > 0 ? parts[shown - 1].startedAt : nil
    let known = Set(parts.map(\.id))
    guard let end = page.last, hasMore else {
      (parts, hasMoreParts) = (page, false)
      return keepShown(from: oldest)
    }
    if parts.isEmpty || page.contains(where: { known.contains($0.id) }) {
      let older = parts.filter { $0.startedAt < end.startedAt }
      if older.isEmpty { hasMoreParts = true }
      parts = page + older
      keepShown(from: oldest)
    } else {
      // Between this page and the known parts are others: the page starts again.
      (parts, hasMoreParts, isLoaded) = (page, true, false)
    }
  }

  private func keepShown(from oldest: Date?) {
    guard let oldest else { return }
    shown = parts.count { $0.startedAt >= oldest }
  }

  /// One more part above the others.
  func earlier(_ keep: ([PersonalMessage]) -> Void) async throws(RemoteError) {
    guard hasEarlier, !isLoadingEarlier, let channel else { return }
    isLoadingEarlier = true
    defer { isLoadingEarlier = false }
    if shown == parts.count, let last = parts.last {
      var path = URLComponents()
      path.path = "/api/personal/thread"
      path.queryItems = [URLQueryItem(name: "before", value: last.id)]
      let answer = try await channel.call("GET", path.portatoPath, nil)
      guard self.channel === channel, parts.last == last else { return }
      let known = Set(parts.map(\.id))
      let more = answer.parts.array.compactMap(ThreadPart.init).filter { !known.contains($0.id) }
      parts += more
      hasMoreParts = !more.isEmpty && answer.hasMore.bool ?? false
    }
    guard shown < parts.count else { return }
    let part = parts[shown]
    if needsRows(part) { try await read(part, keep) }
    if shown < parts.count, parts[shown].id == part.id { shown += 1 }
  }

  // MARK: Rows

  /// Oldest first. `messages` are all that the app knows.
  func pieces(_ messages: some Collection<PersonalMessage>) -> [ThreadPiece] {
    var visible = Array(parts.prefix(shown).reversed())
    if let live, !visible.contains(where: { $0.id == live.id }) {
      visible.append(ThreadPart(new: live.id, startedAt: live.state.entries.first { $0.ts > 0 }?.at ?? .now))
    }
    let cards = PersonalRow.messages(messages, of: visible, hasOlder: hasEarlier)
    return visible.map { part in
      ThreadPiece(part: part, entries: stores[part.id]?.state.entries ?? [], messages: cards[part.id] ?? [])
    }
  }

  /// `message:<id>` or `job:<id>` of the person's message at `entry`.
  public func subject(of entry: Int, in session: String) -> String? {
    guard let known = about[session], !known.isEmpty, let entries = stores[session]?.state.entries,
      entries.indices.contains(entry)
    else { return nil }
    let place = entries[..<entry].count { $0.isFromPerson }
    return entries[entry].isFromPerson ? known[place] : nil
  }

  /// Reads the live part again: a message of the person got a subject.
  func readSubjects() async {
    guard let live, let part = parts.first(where: { $0.id == live.id }) else { return }
    _ = try? await read(part) { _ in }
  }

  /// The page opened: the first card that nobody saw gets the line above it.
  public func open(unread: [String]) {
    guard !hasNews else { return }
    hasNews = true
    news = unread.last
  }

  /// The page is gone. The next visit has its own line.
  public func leave() { (news, hasNews) = (nil, false) }

  /// The tool call whose card is the newest one of its job, by job.
  public var newestProposals: [String: String] {
    var found: [String: String] = [:]
    let stores = parts.prefix(shown).reversed().compactMap { self.stores[$0.id] } + [live].compactMap { $0 }
    for store in stores {
      for entry in store.state.entries {
        if let call = entry.personalCall, let job = call.head?.draft { found[job] = call.call }
      }
    }
    return found
  }
}

extension TranscriptEntry {
  /// A message that the person typed. The note on a refused call and the hidden `continue` are none.
  var isFromPerson: Bool {
    if case .user(let message) = body { !message.isNote && !message.isContinue } else { false }
  }
}
