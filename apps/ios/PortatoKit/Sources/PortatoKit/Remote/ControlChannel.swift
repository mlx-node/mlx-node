import Foundation

/// The channel of a host with Full control: the dashboard's RPC over one WebSocket, with the rules of
/// `packages/desktop/src/remote/control-bridge.ts` and the deadlines of `packages/dashboard/src/rpc/client.ts`.
actor ControlChannel: LinkHolder {
  struct Source: Sendable {
    var open: @Sendable () async throws(LinkFailure) -> (link: any MessageLink, path: LinkPath)
    /// The same connection without the relay, or nil when the host has no direct way now.
    var openDirect: @Sendable () async -> (any MessageLink)? = { nil }
    var refresh: @Sendable () async -> Void = {}
    var networkChanged: @Sendable () async -> Void = {}
    /// The host builds views from `ui` fences: its conversation streams then carry them.
    var drawsUi: @Sendable () async -> Bool = { false }
  }

  private struct Pending {
    var isRead: Bool
    var isWithdrawn = false
    var deadline: Task<Void, Never>?
    var answer: CheckedContinuation<Result<JSON, RemoteError>, Never>
  }

  private struct Reader {
    var topic: StreamTopic
    var events: AsyncStream<JSON>.Continuation
    var remoteId: Int?
  }

  static let callLimit = Duration.seconds(30)
  /// A picture has some megabytes, and the host saves the given ones before it answers a run.
  static let pictureLimit = Duration.seconds(120)
  /// The first message of a session of Personal waits until its agent runs.
  static let agentLimit = Duration.seconds(180)
  /// The host looks at the page of a monitor before it answers.
  static let lookLimit = Duration.seconds(60)
  static let withdrawLimit = Duration.seconds(5)
  /// How long a pause waits for the answers of open changes. iOS gives an app about 30 seconds in the background.
  static let pauseLimit = Duration.seconds(20)
  static let pingEvery = Duration.seconds(15)
  static let pongLimit = Duration.seconds(10)
  static let checkLimit = Duration.seconds(3)
  static let refreshEvery = Duration.seconds(60)
  /// The short try of the direct way can fail while the Wi-Fi wakes up. So a new link on the relay tries it again soon.
  static let directAfter = Duration.seconds(5)
  /// The host closed the connection because its owner turned Full control or all sharing off.
  private static let policyClose = 1008

  var loop = LinkLoop()
  nonisolated let clock: any Clock<Duration>
  nonisolated let networkChanges: @Sendable () -> AsyncStream<Void>
  private let source: Source
  private var link: (any MessageLink)?
  /// The direct link that took the place of the relay, until ``connect()`` reports it.
  private var next: (any MessageLink)?
  /// A direct link that does not count yet.
  private var candidate: (any MessageLink)?
  private var isImproving = false
  private var nextId = 1
  private var pending: [Int: Pending] = [:]
  /// Changes whose message is not written yet. A large file takes a moment.
  private var unwritten = 0
  /// The pause that waits for ``finishChanges()``.
  private var waitingPause: CheckedContinuation<Bool, Never>?
  private var readers: [Int: Reader] = [:]
  private var readerOf: [Int: Int] = [:]
  private var drawsUi = false

  init(
    source: Source, clock: any Clock<Duration> = ContinuousClock(),
    networkChanges: @escaping @Sendable () -> AsyncStream<Void> = NetworkWatch.changes
  ) {
    self.source = source
    self.clock = clock
    self.networkChanges = networkChanges
  }

  // MARK: Calls

  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    guard let link else { throw .disconnected }
    let id = takeId(), isRead = method == "GET"
    if !isRead { unwritten += 1 }
    let message = await Self.callMessage(id, method, path, body)
    if !isRead { unwritten -= 1 }
    guard self.link === link, !Task.isCancelled else {
      if !hasOpenChanges { endWait(true) }
      throw self.link === link ? Self.cancelled : .disconnected
    }
    let result = await withTaskCancellationHandler {
      await withCheckedContinuation { answer in
        pending[id] = Pending(isRead: isRead, answer: answer)
        pending[id]?.deadline = after(Self.limit(path)) { await $0.withdraw(id) }
        link.post(message)
      }
    } onCancel: {
      Task { await withdraw(id) }
    }
    return try result.get()
  }

  private static func limit(_ path: String) -> Duration {
    if path == "/api/images/run" || path.hasSuffix("/file?variant=full") { return pictureLimit }
    if path == "/api/personal/prompt" { return agentLimit }
    return path.hasPrefix("/api/personal/jobs") ? lookLimit : callLimit
  }

  private static var cancelled: RemoteError {
    .refused(message: "The request was cancelled.", code: "E_BAD_REQUEST", reason: "aborted", status: 400)
  }

  /// Asks the host to drop a call. Its answer still counts for a short time, because the host may have started.
  private func withdraw(_ id: Int) {
    guard var call = pending[id], !call.isWithdrawn else { return }
    call.isWithdrawn = true
    call.deadline?.cancel()
    call.deadline = after(Self.withdrawLimit) { await $0.expire(id) }
    pending[id] = call
    post(["kind": "cancel", "id": .number(Double(id))])
  }

  private func expire(_ id: Int) { settle(id, .failure(pending[id]?.isRead == true ? .timeout : .unknownOutcome)) }

  private func settle(_ id: Int, _ result: Result<JSON, RemoteError>) {
    guard let call = pending.removeValue(forKey: id) else { return }
    call.deadline?.cancel()
    call.answer.resume(returning: result)
    if !hasOpenChanges { endWait(true) }
  }

  /// No call needs the link it began with.
  private var isQuiet: Bool { pending.isEmpty && unwritten == 0 }
  private var hasOpenChanges: Bool { unwritten > 0 || pending.values.contains { !$0.isRead } }

  /// The computer sends no notification to a phone that still reads its streams, so they end first.
  func finishChanges() async -> Bool {
    guard hasOpenChanges else { return true }
    for (key, reader) in readers {
      guard let id = reader.remoteId else { continue }
      readers[key]?.remoteId = nil
      post(["kind": "unsubscribe", "id": .number(Double(id))])
    }
    readerOf = [:]
    let limit = after(Self.pauseLimit) { await $0.endWait(true) }
    defer { limit.cancel() }
    return await withCheckedContinuation { waitingPause = $0 }
  }

  private func endWait(_ isOver: Bool) {
    waitingPause?.resume(returning: isOver)
    waitingPause = nil
  }

  func readAgain() {
    endWait(false)
    for key in readers.keys.sorted() where readers[key]?.remoteId == nil { open(key) }
  }

  private func after(_ delay: Duration, _ work: @escaping @Sendable (ControlChannel) async -> Void) -> Task<Void, Never>
  {
    Task {
      do { try await clock.sleep(for: delay) } catch { return }
      await work(self)
    }
  }

  // MARK: Streams

  func stream(_ topic: StreamTopic) -> AsyncStream<JSON> {
    let (stream, events) = AsyncStream<JSON>.makeStream(
      bufferingPolicy: topic == .live ? .bufferingNewest(4) : .unbounded)
    guard loop.phase != .stopped else {
      events.finish()
      return stream
    }
    let key = takeId()
    readers[key] = Reader(topic: topic, events: events)
    events.onTermination = { _ in Task { await self.closeReader(key) } }
    if loop.phase == .running { open(key) }
    return stream
  }

  private func open(_ key: Int) {
    guard let link, let id = ask(key, on: link) else { return }
    readers[key]?.remoteId = id
    readerOf[id] = key
  }

  /// Asks for the events of a reader. They come with the id that this returns.
  private func ask(_ key: Int, on link: any MessageLink) -> Int? {
    guard let reader = readers[key] else { return nil }
    let id = takeId()
    let number = JSON.number(Double(id))
    let message: JSON =
      switch reader.topic {
      case .host: ["kind": "chat", "id": number, "scope": "host"]
      case .conversation(let conversation, let views):
        views && drawsUi
          ? ["kind": "chat", "id": number, "scope": "conversation", "conversationId": .string(conversation), "ui": 1]
          : ["kind": "chat", "id": number, "scope": "conversation", "conversationId": .string(conversation)]
      case .live: ["kind": "watch", "id": number, "topic": "live"]
      case .images: ["kind": "images", "id": number]
      }
    link.post(message.encodedData())
    return id
  }

  /// A host answers a ping without views until it knows that it builds them. Once a later ping says so, every
  /// conversation that can have views asks again and starts from a new sync.
  private func readViewsAgain() async {
    let draws = await source.drawsUi()
    guard draws != drawsUi, link != nil else { return }
    drawsUi = draws
    for (key, reader) in readers.sorted(by: { $0.key < $1.key }) {
      guard case .conversation(_, views: true) = reader.topic, let id = reader.remoteId else { continue }
      readerOf[id] = nil
      post(["kind": "unsubscribe", "id": .number(Double(id))])
      open(key)
    }
  }

  private func closeReader(_ key: Int) {
    guard let reader = readers.removeValue(forKey: key), let id = reader.remoteId else { return }
    readerOf[id] = nil
    post(["kind": "unsubscribe", "id": .number(Double(id))])
  }

  func endStreams() {
    for reader in readers.values { reader.events.finish() }
    readers = [:]
  }

  // MARK: The link

  func connect() async throws(LinkFailure) -> LinkPath {
    if next != nil, !Task.isCancelled {
      next = nil
      return .direct
    }
    let opened = try await source.open()
    let drawsUi = await source.drawsUi()
    if Task.isCancelled {
      opened.link.close()
      throw LinkFailure(problem: .unreachable)
    }
    link = opened.link
    self.drawsUi = drawsUi
    for key in readers.keys.sorted() { open(key) }
    return opened.path
  }

  func hold() async -> LinkProblem {
    guard let link else { return .unreachable }
    let beat = Task { await self.beat(link) }
    var pause = loop.state == .online(.relay) ? Self.directAfter : Self.refreshEvery
    let refresh = Task {
      while true {
        do { try await clock.sleep(for: pause) } catch { return }
        pause = Self.refreshEvery
        await improve()
        if Task.isCancelled { return }
        await source.refresh()
        await readViewsAgain()
      }
    }
    defer {
      beat.cancel()
      refresh.cancel()
    }
    do {
      while true {
        let data = try await link.receive()
        if let message = await Self.decoded(data) { receive(message) }
      }
    } catch {
      // Only a new dial tells which of the two it is.
      if (error as? SocketClosed)?.code == Self.policyClose { loop.skipsNap = true }
      return .unreachable
    }
  }

  func check() async -> Bool {
    guard let link else { return false }
    if await answers(link, within: Self.checkLimit) { return true }
    link.abort()
    return false
  }

  /// Takes a link on the relay to the direct way: without it the link stays on the relay until the app opens again.
  /// The relay stays in use until each open conversation came on the new link: the host ends an open edit of the queue
  /// when a conversation has no reader left. A call that waits for its answer keeps the relay, and so does a new reader.
  func improve() async {
    guard loop.state == .online(.relay), let old = link, !isImproving else { return }
    isImproving = true
    defer { isImproving = false }
    guard let direct = await source.openDirect() else { return }
    guard link === old, isQuiet, loop.phase == .running else { return direct.close() }
    candidate = direct
    var asked: [Int: Int] = [:]
    for key in readers.keys.sorted() { if let id = ask(key, on: direct) { asked[id] = key } }
    let heard = await start(of: asked, on: direct)
    if candidate === direct { candidate = nil }
    guard let heard, link === old, isQuiet, loop.phase == .running,
      readers.keys.allSatisfy(asked.values.contains)
    else { return direct.close() }
    loop.skipsNap = true
    next = direct
    link = direct
    readerOf = [:]
    for (id, key) in asked {
      if readers[key] == nil {
        post(["kind": "unsubscribe", "id": .number(Double(id))])
      } else {
        readers[key]?.remoteId = id
        readerOf[id] = key
      }
    }
    for message in heard { receive(message) }
    old.abort()
  }

  /// The messages on `link` until each conversation in `asked` came; nil when the link failed or was too slow.
  private func start(of asked: [Int: Int], on link: any MessageLink) async -> [JSON]? {
    var waiting = Set(
      asked.compactMap { id, key in if case .conversation = readers[key]?.topic { id } else { nil } })
    var messages: [JSON] = []
    let limit = after(Self.checkLimit) { _ in link.abort() }
    defer { limit.cancel() }
    while !waiting.isEmpty {
      guard let data = try? await link.receive() else { return nil }
      guard let message = await Self.decoded(data) else { continue }
      messages.append(message)
      if let id = message.id.int { waiting.remove(id) }
    }
    return messages
  }

  func drop() {
    if next != nil, loop.phase == .running || loop.phase == .closing { return }
    next = nil
    candidate?.close()
    candidate = nil
    link?.close()
    link = nil
    readerOf = [:]
    for key in readers.keys { readers[key]?.remoteId = nil }
    for (id, call) in pending { settle(id, .failure(call.isRead ? .disconnected : .unknownOutcome)) }
  }

  func networkChanged() async { await source.networkChanged() }

  private func beat(_ link: any MessageLink) async {
    while true {
      do { try await clock.sleep(for: Self.pingEvery) } catch { return }
      if await !answers(link, within: Self.pongLimit) { return link.abort() }
    }
  }

  private nonisolated func answers(_ link: any MessageLink, within limit: Duration) async -> Bool {
    (try? await within(limit, clock: clock) { try await link.ping() }) != nil
  }

  private func receive(_ message: JSON) {
    guard let id = message.id.int else { return }
    switch message.kind.string {
    case "response": settle(id, Self.result(message.response))
    case "live":
      // The host's own list of paired devices is not for a paired device.
      if message.event.type.string != "remote" { deliver(id, message.event) }
    case "chat", "images": deliver(id, message.event)
    default: break
    }
  }

  private func deliver(_ id: Int, _ event: JSON) {
    if let key = readerOf[id] { readers[key]?.events.yield(event) }
  }

  private static func result(_ response: JSON) -> Result<JSON, RemoteError> {
    if response.ok.bool == true { return .success(response.body) }
    return .failure(
      .refused(
        message: response.message.string ?? "The host refused.", code: response.code.string ?? "E_INTERNAL",
        reason: response.reason.string, status: response.status.int ?? 500))
  }

  private func takeId() -> Int {
    defer { nextId += 1 }
    return nextId
  }

  private func post(_ message: JSON) { link?.post(message.encodedData()) }

  @concurrent
  private static func callMessage(_ id: Int, _ method: String, _ path: String, _ body: JSON?) async -> Data {
    var call: [String: JSON] = ["method": .string(method), "path": .string(path)]
    if let body { call["body"] = body }
    let message: JSON = ["kind": "call", "id": .number(Double(id)), "call": .object(call)]
    return message.encodedData()
  }

  @concurrent
  private static func decoded(_ data: Data) async -> JSON? { try? JSON(data: data) }
}
