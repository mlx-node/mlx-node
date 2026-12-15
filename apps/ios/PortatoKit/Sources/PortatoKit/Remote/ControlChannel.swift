import Foundation

/// The channel of a host with Full control: the dashboard's RPC over one WebSocket, with the rules of
/// `packages/desktop/src/remote/control-bridge.ts` and the deadlines of `packages/dashboard/src/rpc/client.ts`.
actor ControlChannel: LinkHolder {
  struct Source: Sendable {
    var open: @Sendable () async throws(LinkFailure) -> (link: any MessageLink, path: LinkPath)
    var refresh: @Sendable () async -> Void = {}
    var networkChanged: @Sendable () async -> Void = {}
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
  static let withdrawLimit = Duration.seconds(5)
  static let pingEvery = Duration.seconds(15)
  static let pongLimit = Duration.seconds(10)
  static let checkLimit = Duration.seconds(3)
  static let refreshEvery = Duration.seconds(60)
  /// The host closed the connection because its owner turned Full control or all sharing off.
  private static let policyClose = 1008

  var loop = LinkLoop()
  nonisolated let clock: any Clock<Duration>
  nonisolated let networkChanges: @Sendable () -> AsyncStream<Void>
  private let source: Source
  private var link: (any MessageLink)?
  private var nextId = 1
  private var pending: [Int: Pending] = [:]
  private var readers: [Int: Reader] = [:]
  private var readerOf: [Int: Int] = [:]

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
    let id = takeId()
    let message = await Self.callMessage(id, method, path, body)
    guard self.link === link else { throw .disconnected }
    if Task.isCancelled { throw Self.cancelled }
    let result = await withTaskCancellationHandler {
      await withCheckedContinuation { answer in
        pending[id] = Pending(isRead: method == "GET", answer: answer)
        pending[id]?.deadline = after(Self.callLimit) { await $0.withdraw(id) }
        link.post(message)
      }
    } onCancel: {
      Task { await withdraw(id) }
    }
    return try result.get()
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
    if link != nil { open(key) }
    return stream
  }

  private func open(_ key: Int) {
    guard var reader = readers[key] else { return }
    let id = takeId()
    reader.remoteId = id
    readers[key] = reader
    readerOf[id] = key
    let number = JSON.number(Double(id))
    switch reader.topic {
    case .host: post(["kind": "chat", "id": number, "scope": "host"])
    case .conversation(let conversation):
      post(["kind": "chat", "id": number, "scope": "conversation", "conversationId": .string(conversation)])
    case .live: post(["kind": "watch", "id": number, "topic": "live"])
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
    let opened = try await source.open()
    if Task.isCancelled {
      opened.link.close()
      throw LinkFailure(problem: .unreachable)
    }
    link = opened.link
    for key in readers.keys.sorted() { open(key) }
    return opened.path
  }

  func hold() async -> LinkProblem {
    guard let link else { return .unreachable }
    let beat = Task { await self.beat(link) }
    let refresh = Task {
      while true {
        do { try await clock.sleep(for: Self.refreshEvery) } catch { return }
        await source.refresh()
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

  func drop() {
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
    case "chat": deliver(id, message.event)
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
