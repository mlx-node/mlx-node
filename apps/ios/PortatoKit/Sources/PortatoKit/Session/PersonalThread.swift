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
  /// The same for the messages from this phone, until the computer says it.
  private var ownAbout: [String: [Int: String]] = [:]
  public private(set) var isLoaded = false
  public private(set) var isLoadingEarlier = false
  /// The live session. Its page follows it.
  public private(set) var live: ThreadStore?
  /// The first card that nobody had opened when the page opened. The line above it stays while the page is open.
  public private(set) var news: String?
  private(set) var hasNews = false

  @ObservationIgnored private var stores: [String: ThreadStore] = [:]
  /// The parts whose rows are from after their end.
  @ObservationIgnored private var closed: Set<String> = []
  @ObservationIgnored private var channel: (any HostChannel)?
  /// Goes up with each new start. An answer to a question from before it does not count.
  @ObservationIgnored private var round = 0

  func connect(_ channel: any HostChannel) {
    self.channel = channel
    // A store keeps its channel, so the parts are read again with the new one.
    clear()
  }

  /// Personal was deleted, or another pairing took its place.
  func clear() {
    round += 1
    (parts, hasMoreParts, shown, about, ownAbout, isLoaded) = ([], false, 0, [:], [:], false)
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
    let store = ThreadStore(id: session, channel: channel, hasViews: false)
    stores[session] = store
    return store
  }

  // MARK: Load

  /// Reads the list of parts and the rows of those that are on the page and not read yet. `keep` takes the cards.
  func load(_ keep: ([PersonalMessage]) -> Void) async throws(RemoteError) {
    guard let channel else { throw .disconnected }
    let start = round
    let answer = try await channel.call("GET", "/api/personal/thread", nil)
    guard start == round else { return }
    let page = answer.parts.array.compactMap(ThreadPart.init), hasMore = answer.hasMore.bool ?? false
    var fresh: Set<String> = []
    if isLoaded, let known = merge(page, hasMore: hasMore) {
      (parts, hasMoreParts, shown) = known
    } else {
      // What is on the page stays there until the new rows are here.
      var count = 0, rows = 0
      while rows < Self.firstRows, count < Self.firstParts, count < page.count {
        rows += try await read(page[count], keep)
        guard start == round else { return }
        fresh.insert(page[count].id)
        count += 1
      }
      (parts, hasMoreParts, shown, isLoaded) = (page, hasMore, count, true)
    }
    // A message of the person can come from another device, so the live part is read again for what it was about.
    for part in parts.prefix(shown) where !fresh.contains(part.id) && (needsRows(part) || part.id == live?.id) {
      try await read(part, keep)
      guard start == round else { return }
    }
  }

  private func needsRows(_ part: ThreadPart) -> Bool {
    stores[part.id] == nil || about[part.id] == nil || (part.endedAt != nil && !closed.contains(part.id))
  }

  @discardableResult
  private func read(_ part: ThreadPart, _ keep: ([PersonalMessage]) -> Void) async throws(RemoteError) -> Int {
    guard let channel else { throw .disconnected }
    let start = round
    let answer: JSON
    do throws(RemoteError) {
      answer = try await channel.call("GET", "/api/personal/thread/\(part.id)", nil)
    } catch {
      // Deleted meanwhile: the next list does not have it.
      guard case .refused(_, _, _, 404) = error else { throw error }
      guard start == round else { return 0 }
      about[part.id] = [:]
      closed.insert(part.id)
      return 0
    }
    guard start == round, let body = await Self.body(answer), start == round else { return 0 }
    keep(body.messages)
    about[part.id] = body.about
    // The host knows what its messages are about. The one of a turn that begins can be missing there still.
    let sent = body.entries.count { $0.isFromPerson }
    let isOpen = part.id == live?.id && live?.state.isBusy == true
    ownAbout[part.id] = ownAbout[part.id]?.filter { $0.key >= (isOpen ? sent - 1 : sent) }
    if part.endedAt != nil { closed.insert(part.id) }
    store(part.id)?.show(
      ThreadState(entries: body.entries, metrics: body.metrics, transcriptError: body.transcriptError))
    return body.entries.count + body.messages.count
  }

  @concurrent
  private static func body(_ json: JSON) async -> ThreadPartBody? { ThreadPartBody(json) }

  private typealias Parts = (parts: [ThreadPart], hasMore: Bool, shown: Int)

  /// The newest page of the list before the parts that are known from an earlier page. Nil when others are between
  /// them, or when there were none: the page then starts again.
  private func merge(_ page: [ThreadPart], hasMore: Bool) -> Parts? {
    guard let oldest = parts.prefix(shown).last?.startedAt else { return nil }
    let known = Set(parts.map(\.id))
    guard page.contains(where: { known.contains($0.id) }), let end = page.last else { return nil }
    let older = hasMore ? parts.filter { $0.startedAt < end.startedAt } : []
    let next = page + older, count = next.count { $0.startedAt >= oldest }
    return count == 0 ? nil : (next, hasMore && (older.isEmpty || hasMoreParts), count)
  }

  /// One more part above the others.
  func earlier(_ keep: ([PersonalMessage]) -> Void) async throws(RemoteError) {
    guard hasEarlier, !isLoadingEarlier, let channel else { return }
    isLoadingEarlier = true
    defer { isLoadingEarlier = false }
    let start = round
    if shown == parts.count, let last = parts.last {
      var path = URLComponents()
      path.path = "/api/personal/thread"
      path.queryItems = [URLQueryItem(name: "before", value: last.id)]
      let answer = try await channel.call("GET", path.portatoPath, nil)
      guard start == round, parts.last == last else { return }
      let known = Set(parts.map(\.id))
      let more = answer.parts.array.compactMap(ThreadPart.init).filter { !known.contains($0.id) }
      parts += more
      hasMoreParts = !more.isEmpty && answer.hasMore.bool ?? false
    }
    guard shown < parts.count else { return }
    let part = parts[shown]
    if needsRows(part) { try await read(part, keep) }
    if start == round, shown < parts.count, parts[shown].id == part.id { shown += 1 }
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

  /// What the person's message at `entry` answers or changes, in words.
  public func subject(of entry: Int, in session: String) -> String? {
    let known = about[session] ?? [:], own = ownAbout[session] ?? [:]
    guard !known.isEmpty || !own.isEmpty, let entries = stores[session]?.state.entries, entries.indices.contains(entry),
      entries[entry].isFromPerson
    else { return nil }
    let place = entries[..<entry].count { $0.isFromPerson }
    return known[place] ?? own[place]
  }

  /// `place` counts the person's messages of the session. Nil: the message there is about nothing.
  func keep(subject: String?, at place: Int, in session: String) {
    if ownAbout[session]?[place] != subject { ownAbout[session, default: [:]][place] = subject }
  }

  /// The page opened: the first card of `unread`, which are newest first, gets the line above it.
  public func open(unread: [String]) {
    guard !hasNews else { return }
    hasNews = true
    news = unread.last
  }

  /// The page is gone. The next visit has its own line.
  public func leave() { (news, hasNews) = (nil, false) }
}

extension TranscriptEntry {
  /// A message that the person typed. The note on a refused call and the hidden `continue` are none.
  var isFromPerson: Bool {
    if case .user(let message) = body { !message.isNote && !message.isContinue } else { false }
  }
}
