import Foundation

/// A host that is not there. It answers the app from scripts, keeps everything in memory and opens no connection.
actor DemoChannel: HostChannel {
  static let refusal = "The demo cannot do this."

  let scene: DemoScene
  /// Seconds of the clock for one second of a script. Tests use 0.
  private let pace: Double
  var threads: [String: DemoThread]
  private var readers: [UUID: (topic: StreamTopic, out: AsyncStream<JSON>.Continuation)] = [:]
  private var links: [AsyncStream<LinkState>.Continuation] = []
  private var isOver = false
  private var work: [String: Task<Void, Never>] = [:]
  private var engine: DemoEngine?
  var isEngineOn: Bool { engine != nil }
  var shelf: DemoImages
  private var personal: DemoPersonal
  /// The picture that is drawn now.
  var painting: Task<Void, Never>?
  /// The start that runs now. Stop ends it.
  private var starting: UUID?
  private var isStarting: Bool { starting != nil }
  /// The second of the engine whose reading is the next one.
  private var nextReading = 0
  private var providers = DemoData.providers
  private var workSettings: JSON = ["claudeCode": false, "defaultPermissionMode": "ask", "maxAnswerTokens": 65_536]
  private var branches: [String: String] = [:]
  private var modes: [String: PermissionMode] = [:]
  /// The bytes that came of each upload. The demo keeps no file.
  private var uploads: [String: Int] = [:]
  /// Only the first answer of Personal sets a reminder.
  private var hasReminded = false
  /// Base64 by key and block.
  private(set) var pictures: [String: String]

  init(_ scene: DemoScene = DemoScene(), picture: Data, pace: Double = 1) {
    self.scene = scene
    self.pace = pace
    threads = Dictionary(scene.threads.map { ($0.id, $0) }) { $1 }
    engine = scene.isEngineOn ? DemoEngine() : nil
    shelf = DemoImages(scene.images)
    personal = DemoPersonal(scene.personal)
    if [.ready, .off, .paused, .draft, .unset].contains(scene.personal) {
      threads[DemoPersonal.live] = DemoPersonal.liveThread
    }
    pictures = ["\(DemoData.pictureRef).0": picture.base64EncodedString()]
  }

  // MARK: The link

  func states() -> AsyncStream<LinkState> {
    let (stream, link) = AsyncStream<LinkState>.makeStream()
    if isOver { link.finish() } else { links.append(link) }
    link.yield(scene.isOffline ? .offline(.unreachable, retryAt: .now + 25) : .online(.direct))
    return stream
  }

  func start() {}
  func pause() {}
  func wake() { for link in links { link.yield(.online(.direct)) } }

  func stop() {
    isOver = true
    for task in work.values { task.cancel() }
    painting?.cancel()
    work = [:]
    for reader in readers.values { reader.out.finish() }
    readers = [:]
    for link in links { link.finish() }
  }

  func stream(_ topic: StreamTopic) -> AsyncStream<JSON> {
    let (stream, out) = AsyncStream<JSON>.makeStream()
    guard !isOver else {
      out.finish()
      return stream
    }
    let id = UUID()
    // With views or without, a conversation has the same events here: the demo builds no view for Personal.
    let same: StreamTopic = if case .conversation(let id, _) = topic { .conversation(id) } else { topic }
    readers[id] = (same, out)
    var clock: Task<Void, Never>?
    switch topic {
    case .host:
      out.yield(hostState)
      if scene.personal != .old { out.yield(personalState) }
    case .conversation(let id, _):
      guard let thread = threads[id] else {
        out.yield(["type": "gone", "reason": "unknown"])
        break
      }
      out.yield(thread.sync)
      if thread.isBusy, thread.cards.isEmpty, !thread.steps.isEmpty, work[id] == nil { go(id) }
    case .live: clock = Task { await self.readEngine() }
    case .images: out.yield(shelf.event(images: true))
    }
    out.onTermination = { [weak self, clock] _ in
      clock?.cancel()
      Task { await self?.forget(id) }
    }
    return stream
  }

  private func forget(_ reader: UUID) { readers[reader] = nil }

  func send(_ topic: StreamTopic, _ event: JSON) {
    for reader in readers.values where reader.topic == topic { reader.out.yield(event) }
  }

  func wait(_ seconds: Double) async { try? await Task.sleep(for: .seconds(seconds * pace)) }

  // MARK: The host

  private var hostState: JSON {
    let active = threads.values.filter { $0.isBusy && $0.mode != .personal }.map { thread -> JSON in
      [
        "conversationId": .string(thread.id), "mode": .string(thread.mode.rawValue), "busy": true,
        "waiting": .bool(!thread.cards.isEmpty), "asks": .number(Double(thread.cards.count)),
      ]
    }
    return [
      "type": "state",
      "state": [
        "inference": engine != nil ? "ready" : isStarting ? "starting" : "stopped", "loading": [],
        "resident": engine != nil ? [["modelId": .string(DemoData.defaultModel)]] : [], "requests": scene.requests,
        "models": DemoData.models, "defaultModelId": .string(DemoData.defaultModel), "agent": ["binary": "ok"],
        "active": .array(active), "unlisted": [], "permissionDefault": "ask",
        "scratchRoot": .string(DemoData.home + "/Portato"), "tempRoot": "/tmp", "tempTop": "/private/tmp",
        "gmail": scene.gmail, "providers": providers,
      ],
    ]
  }

  private func sendHost() { send(.host, hostState) }
  private var personalState: JSON {
    ["type": "personal", "state": personal.state(isAnswering: threads[DemoPersonal.live]?.isBusy == true)]
  }
  private func sendPersonal() { send(.host, personalState) }
  private func sendLists() { send(.host, ["type": "conversations-changed"]) }

  // MARK: The engine

  /// The first readings are older than now, so that the chart of the last two minutes is not empty.
  private func readEngine() async {
    while !Task.isCancelled {
      if let engine {
        for second in engine.seconds(from: nextReading) {
          send(.live, engine.reading(second))
          nextReading = second + 1
        }
      } else {
        send(.live, DemoEngine.stopped(isStarting ? "starting" : "stopped"))
      }
      try? await Task.sleep(for: .seconds(1))
    }
  }

  private func startEngine() async {
    guard engine == nil, !isStarting else { return }
    let this = UUID()
    starting = this
    sendHost()
    send(.live, DemoEngine.stopped("starting"))
    await wait(1.2)
    guard starting == this else { return }
    starting = nil
    nextReading = 0
    engine = DemoEngine(pid: Int.random(in: 4_100...9_000), startedAt: .now)
    sendHost()
  }

  private func stopEngine() {
    engine = nil
    starting = nil
    send(.live, DemoEngine.stopped())
    for thread in threads.values where thread.isBusy { finish(thread.id, "inference-lost") }
    painting?.cancel()
    shelf.loaded = nil
    shelf.jobs = []
    sendImages()
    sendHost()
  }

  // MARK: Calls

  static func refuse(_ message: String = refusal, status: Int = 400) -> RemoteError {
    .refused(message: message, code: "E_DEMO", reason: nil, status: status)
  }

  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    await wait(0.25)
    guard !isOver else { throw .disconnected }
    let url = URLComponents(string: path), body = body ?? .null
    let route = (url?.path ?? "").split(separator: "/").map(String.init)
    func query(_ name: String) -> String? { url?.queryItems?.first { $0.name == name }?.value }
    #if DEBUG
      if let answer = try debug(method, route, body) { return answer }
    #endif
    switch "\(method) /\(route.joined(separator: "/"))" {
    case "GET /api/chat/conversations":
      let rows = threads.values.filter { $0.mode.rawValue == query("mode") }.sorted { $0.updatedAt > $1.updatedAt }
      return ["conversations": .array(rows.map(\.conversation))]
    case "POST /api/chat/conversations": return try create(body)
    case "GET /api/chat/work/hooks": return ["userHooks": false]
    case "GET /api/chat/work/settings": return workSettings
    case "PUT /api/chat/work/settings":
      workSettings = .object((workSettings.object ?? [:]).merging(body.object ?? [:]) { $1 })
      return workSettings
    case "GET /api/chat/work/git": return git(query("cwd") ?? "")
    case "POST /api/chat/work/git/switch":
      await wait(0.6)
      let folder = body.cwd.string ?? ""
      branches[folder] = body.branch.string
      return ["outcome": "switched", "git": git(folder)]
    case "GET /api/chat/work/attach-folder": return DemoData.check(query("path") ?? "/")
    case "GET /api/remote/fs": return DemoData.listing(of: query("path"))
    case "GET /api/providers": return providers
    case "PUT /api/providers/selection":
      providers = .object((providers.object ?? [:]).merging(body.object ?? [:]) { $1 })
      sendHost()
      return providers
    case "POST /api/engine/start": await startEngine()
    case "POST /api/engine/stop": stopEngine()
    default:
      switch (route.dropFirst().first, route.dropFirst(2).first) {
      case ("sessions", _) where route.last == "prompt-pictures":
        guard let data = pictures[query("keys") ?? ""] else { throw Self.refuse(status: 404) }
        return ["pictures": [["data": .string(data)]]]
      case ("images", _): return try images(method, route, body)
      case ("personal", _): return try answerPersonal(method, Array(route.dropFirst(2)), query, body)
      case ("providers", let id?) where method == "PUT" && route.count == 4 && route[3] == "key":
        return try await saveKey(id, body)
      case ("chat", "drafts") where route.last == "permission-mode":
        modes[route[3]] = body.mode.string.flatMap(PermissionMode.init)
      case ("chat", "work") where route.count == 5 && route[3] == "uploads": return upload(method, route[4], body)
      case ("chat", "conversations") where route.count > 3:
        guard threads[route[3]] != nil else { throw Self.refuse("This conversation is gone.", status: 404) }
        return try change(method, route[3], Array(route.dropFirst(4)), body)
      default: throw Self.refuse()
      }
    }
    return [:]
  }

  /// Any key of the host's format is valid here. The demo sends it nowhere and forgets it.
  private func saveKey(_ id: String, _ body: JSON) async throws(RemoteError) -> JSON {
    guard providers.providers.array.contains(where: { $0.id.string == id && $0.auth.string == "key" }) else {
      throw Self.refuse(status: 404)
    }
    let key = (body.key.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines).unicodeScalars
    guard (8...512).contains(key.count), key.allSatisfy({ (0x21..<0x7F).contains($0.value) }) else {
      throw Self.refuse("That does not look like an API key.")
    }
    await wait(0.8)
    // Read again after the wait: another save can have changed the rows meanwhile.
    var state = providers.object ?? [:]
    state["providers"] = .array(
      providers.providers.array.map { row in
        guard row.id.string == id, var fields = row.object else { return row }
        fields["configured"] = true
        fields["check"] = "ok"
        fields["checkedAt"] = .number((Date.now.timeIntervalSince1970 * 1000).rounded())
        return .object(fields)
      })
    if id == "firecrawl" {
      state["firecrawl"] = true
    } else if state["search"]?.isNull ?? true {
      state["search"] = .string(id)
    }
    providers = .object(state)
    sendHost()
    return ["saved": true, "check": "ok", "providers": providers]
  }

  private func upload(_ method: String, _ id: String, _ body: JSON) -> JSON {
    guard method == "PUT" else {
      uploads[id] = nil
      return [:]
    }
    var received = uploads[id] ?? 0
    if body.offset.int == received {
      received += body.data.string.flatMap { Data(base64Encoded: $0) }?.count ?? 0
      uploads[id] = received
    }
    let path = "\(DemoData.home)/Portato/Uploads/\(body.name.string ?? "")"
    let isWhole = received == body.bytes.int
    return [
      "received": .number(Double(received)),
      "file": isWhole ? ["path": .string(path), "name": body.name, "bytes": body.bytes] : nil,
    ]
  }

  private func answerPersonal(
    _ method: String, _ route: [String], _ query: (String) -> String?, _ body: JSON
  ) throws(RemoteError) -> JSON {
    guard scene.personal != .old else { throw Self.refuse(status: 404) }
    let live = DemoPersonal.live
    switch (method, route.first, route.count) {
    case ("GET", "thread", 1): return personal.parts
    case ("GET", "thread", 2): return try personal.body(of: route[1], entries: threads[live]?.entries ?? [])
    case ("POST", "prompt", 1):
      guard engine != nil else { throw Self.refuse("The engine is off. Start it first.") }
      if threads[live] == nil { threads[live] = DemoThread(live, .personal, "Personal") }
      let isBusy = threads[live]?.isBusy == true
      try prompt(live, body)
      // One that waits comes after the others in the queue.
      let place = threads[live].map { $0.prompts.count + $0.queue.count - 1 } ?? 0
      personal.prompt(about: body.about.string, at: place)
      sendPersonal()
      return ["conversationId": .string(live), "reply": isBusy ? ["queued": "q"] : ["turnId": "t"]]
    default:
      let answer = try personal.answer(method, route, query, body)
      sendPersonal()
      if route.last == "run" { tell(route[1], after: 3) }
      return answer
    }
  }

  private func tell(_ job: String, after seconds: Double) {
    Task {
      await wait(seconds)
      guard !isOver else { return }
      personal.tell(job)
      sendPersonal()
    }
  }

  private func git(_ folder: String) -> JSON {
    DemoData.git(
      in: folder, on: branches[folder], busy: threads.values.count { $0.folder == folder && $0.isBusy })
  }

  private func create(_ body: JSON) throws(RemoteError) -> JSON {
    guard engine != nil else { throw Self.refuse("The engine is off. Start it first.") }
    let text = body.text.string ?? ""
    let title = text.split(whereSeparator: \.isNewline).first.map { String($0.prefix(60)) } ?? "New conversation"
    var thread = DemoThread("demo-\(UUID().uuidString.lowercased())", body.mode.string == "work" ? .work : .chat, title)
    thread.folder = body.cwd.string
    thread.model = body.modelId.string ?? thread.model
    thread.thinking = body.thinking.string ?? thread.thinking
    thread.permission = body.draft.string.flatMap { modes.removeValue(forKey: $0) } ?? .ask
    threads[thread.id] = thread
    begin(thread.id, body)
    return ["conversation": threads[thread.id]?.conversation ?? .null]
  }

  private func change(_ method: String, _ id: String, _ rest: [String], _ body: JSON) throws(RemoteError) -> JSON {
    switch (method, rest.first, rest.count) {
    case ("PATCH", nil, _):
      if let model = body.modelId.string { threads[id]?.model = model }
      if let level = body.thinking.string { threads[id]?.thinking = level }
      if let title = body.title.string { threads[id]?.title = title }
      sendConversation(id)
    case ("DELETE", nil, _):
      work.removeValue(forKey: id)?.cancel()
      threads[id] = nil
      send(.conversation(id), ["type": "gone", "reason": "deleted"])
      sendHost()
      sendLists()
    case ("POST", "prompt", 1):
      try prompt(id, body)
      markSent(id, body.uiEvent)
    case ("POST", "ui", 2) where rest[1] == "input": try takeInput(id, body)
    case ("POST", "ui", 2) where rest[1] == "pass": throw Self.refuse("The demo cannot build a view again.")
    case ("POST", "cancel", 1): if threads[id]?.isBusy == true { finish(id, "cancelled") }
    case ("POST", "permission-mode", 1): setMode(id, body.mode.string.flatMap(PermissionMode.init) ?? .ask)
    case ("POST", "interactions", 2): try answer(id, rest[1], body)
    case (_, "queue", _): try changeQueue(method, id, Array(rest.dropFirst()), body)
    case ("GET", "context", 1): return threads[id]?.context ?? .null
    case ("POST", "rewind", 2): return rewindPlan(id, to: body.entry.int ?? 0)
    case ("POST", "rewind", 1): try rewind(id, body)
    case ("POST", "fork", 1): return fork(id, at: body.entry.int)
    default: throw Self.refuse()
    }
    return [:]
  }

  // MARK: Events of a conversation

  func send(_ id: String, _ event: [String: JSON]) {
    guard let seq = threads[id]?.seq else { return }
    threads[id]?.seq = seq + 1
    send(.conversation(id), .object(event.merging(["seq": .number(Double(seq + 1))]) { $1 }))
  }

  private func sendConversation(_ id: String) {
    if let thread = threads[id] { send(id, ["type": "conversation", "conversation": thread.conversation]) }
    sendLists()
  }

  private func sendQueue(_ id: String) {
    if let thread = threads[id] { send(id, ["type": "queue", "queue": thread.queueState]) }
  }

  func push(_ id: String, _ kind: String, _ fields: [String: JSON]) {
    let entry = DemoData.entry(kind, 0, fields)
    threads[id]?.entries.append(entry)
    send(id, ["type": "ops", "ops": [["op": "push", "entry": entry]]])
  }

  func set(_ id: String, _ index: Int, _ fields: [String: JSON]) {
    guard let old = threads[id]?.entries[index].object else { return }
    let entry = JSON.object(old.merging(fields) { $1 })
    threads[id]?.entries[index] = entry
    send(id, ["type": "ops", "ops": [["op": "set", "index": .number(Double(index)), "entry": entry]]])
  }

  private func append(_ id: String, _ index: Int, _ text: String) {
    guard var entry = threads[id]?.entries[index].object else { return }
    let end = DemoData.time(0)
    entry["text"] = .string((entry["text"]?.string ?? "") + text)
    entry["endTs"] = end
    threads[id]?.entries[index] = .object(entry)
    let op: JSON = ["op": "text", "index": .number(Double(index)), "append": .string(text), "endTs": end]
    send(id, ["type": "ops", "ops": [op]])
  }

  private func mark(_ id: String, _ fields: [String: JSON]) {
    let mark = JSON.object(fields.merging(["at": DemoData.time(0)]) { $1 })
    threads[id]?.marks.append(mark)
    send(id, ["type": "permission-mark", "mark": mark])
  }

  // MARK: The answer

  private func prompt(_ id: String, _ body: JSON) throws(RemoteError) {
    guard engine != nil else { throw Self.refuse("The engine is off. Start it first.") }
    guard let thread = threads[id], thread.isBusy else { return begin(id, body) }
    if body.whenBusy.string == "now" { return interject(id, body.text) }
    guard thread.queue.count < QueueState.max else {
      throw Self.refuse("\(QueueState.max) messages wait already. Wait for the answer.")
    }
    var item = take(body)
    item["id"] = .string(UUID().uuidString)
    item["files"] = item.removeValue(forKey: "attachments") ?? []
    item["queuedAt"] = DemoData.time(0)
    if body.plan.bool == true { item["plan"] = true }
    threads[id]?.queue.append(.object(item))
    sendQueue(id)
  }

  /// The message as the transcript shows it. Its pictures stay in memory.
  private func take(_ body: JSON) -> [String: JSON] {
    let ref = UUID().uuidString
    var message: [String: JSON] = ["text": body.text]
    let files = body.attachments.array.enumerated().map { block, file -> JSON in
      switch file.kind.string {
      case "image":
        message["picturesRef"] = .string(ref)
        pictures["\(ref).\(block)"] = file.data.string
        let bytes = Double((file.data.string?.utf8.count ?? 0) / 4 * 3)
        return ["kind": "image", "bytes": .number(bytes), "block": .number(Double(block))]
      case "pdf": return ["kind": "pdf", "name": file.name, "pages": .number(Double(file.images.array.count))]
      case "folder":
        let path = file.path.string ?? ""
        return ["kind": "folder", "path": .string(path), "name": .string((path as NSString).lastPathComponent)]
      case "path":
        let name = ((file.path.string ?? "") as NSString).lastPathComponent
        return ["kind": "file", "name": .string(name), "bytes": file.bytes, "path": file.path]
      default: return ["kind": "file", "name": file.name, "bytes": .number(Double(file.text.string?.utf8.count ?? 0))]
      }
    }
    if !files.isEmpty { message["attachments"] = .array(files) }
    return message
  }

  private func begin(_ id: String, _ body: JSON) { begin(id, take(body), plan: body.plan.bool == true) }

  private func begin(_ id: String, _ message: [String: JSON], plan: Bool) {
    push(id, "user", message)
    guard var thread = threads[id] else { return }
    if thread.mode == .personal {
      let job = hasReminded ? nil : personal.addReminder()
      thread.steps = DemoPersonal.steps(reminder: job)
      if let job { tell(job, after: DemoPersonal.wait) }
      hasReminded = true
    } else {
      thread.steps = DemoScript.steps(for: thread, plan: plan)
    }
    thread.turn = DemoData.turn()
    thread.lastEnd = nil
    thread.updatedAt = .now
    threads[id] = thread
    send(id, ["type": "turn", "turn": thread.turn])
    sendConversation(id)
    sendHost()
    go(id)
  }

  /// Work: the message goes into the answer that runs.
  private func interject(_ id: String, _ text: JSON) {
    push(id, "user", ["text": text, "interjection": true])
    threads[id]?.steps.append(
      .say("Your message went into this answer. A real agent reads it at its next step."))
  }

  private func go(_ id: String) {
    work[id]?.cancel()
    work[id] = Task { await self.play(id) }
  }

  /// Runs the steps until one waits for the person. Only a task that was not cancelled may change the conversation.
  private func play(_ id: String) async {
    while !Task.isCancelled, let thread = threads[id], let step = thread.steps.first {
      switch step {
      case .think(let text):
        threads[id]?.steps.removeFirst()
        if thread.thinking != "none" { await write(id, "thinking", text) }
      case .say(let text):
        threads[id]?.steps.removeFirst()
        await write(id, "assistant", text)
      case .entry(let kind, let fields):
        threads[id]?.steps.removeFirst()
        push(id, kind, fields)
      case .call(let call):
        threads[id]?.steps[0] = .run(call)
        if !call.card.isNull, thread.asks(for: call) { return await ask(id, call.card) }
      case .run(let call):
        threads[id]?.steps.removeFirst()
        await run(id, call)
      case .ask(let card, let ifNot):
        threads[id]?.steps[0] = .answered(ifNot: ifNot)
        return await ask(id, card)
      case .answered: return
      case .replay(let name, let seconds):
        threads[id]?.steps.removeFirst()
        await replay(id, UiFixture(name), every: seconds)
      }
    }
    if !Task.isCancelled, threads[id] != nil { finish(id, "completed") }
  }

  private func write(_ id: String, _ kind: String, _ text: String) async {
    await wait(0.3)
    guard !Task.isCancelled, let index = threads[id]?.entries.count else { return }
    push(id, kind, ["text": ""])
    if kind == "thinking" { await wait(1.2) }
    guard !Task.isCancelled, threads[id] != nil else { return }
    var left = Substring(text)
    while !left.isEmpty {
      append(id, index, String(left.prefix(7)))
      left = left.dropFirst(7)
      await wait(0.03)
      guard !Task.isCancelled, threads[id] != nil else { return }
    }
  }

  private func run(_ id: String, _ call: DemoCall) async {
    guard let thread = threads[id] else { return }
    let index = thread.entries.count, callId = UUID().uuidString
    let row = DemoData.tool(callId, call.name, call.input, 0, status: "in_progress").object ?? [:]
    push(id, "tool", row)
    if !call.card.isNull, thread.permission == .bypass {
      mark(id, ["kind": "allowed", "mode": "bypass", "toolCallId": .string(callId)])
    }
    await wait(call.seconds)
    guard !Task.isCancelled, threads[id] != nil else { return }
    set(
      id, index,
      call.fields.merging(["status": "completed", "output": .string(call.output), "endTs": DemoData.time(0)]) { $1 })
  }

  private func ask(_ id: String, _ card: JSON) async {
    await wait(0.4)
    guard !Task.isCancelled, threads[id] != nil else { return }
    work[id] = nil
    let card = DemoData.open(card, id: UUID().uuidString)
    threads[id]?.cards.append(card)
    send(id, ["type": "interaction", "interaction": card])
    sendHost()
  }

  /// A recorded answer ended, and the recording goes on with another prompt.
  func endTurn(_ id: String) {
    push(id, "turn-end", ["stopReason": "end_turn"])
    threads[id]?.turn = nil
    send(id, ["type": "turn", "turn": nil, "outcome": "completed"])
  }

  func startTurn(_ id: String) {
    let turn = DemoData.turn()
    threads[id]?.turn = turn
    send(id, ["type": "turn", "turn": turn])
  }

  /// `outcome` is a word of ``TurnEnd/outcome``.
  private func finish(_ id: String, _ outcome: String) {
    work.removeValue(forKey: id)?.cancel()
    guard let thread = threads[id], thread.isBusy else { return }
    for card in thread.cards { close(id, card.id) }
    for (index, entry) in thread.entries.enumerated() where entry.status.string == "in_progress" && entry.kind == "tool" {
      set(id, index, ["status": "failed", "endTs": DemoData.time(0)])
    }
    push(id, "turn-end", ["stopReason": outcome == "completed" ? "end_turn" : "cancelled"])
    threads[id]?.steps = []
    threads[id]?.turn = nil
    threads[id]?.lastEnd = ["outcome": .string(outcome)]
    threads[id]?.updatedAt = .now
    if outcome != "completed", !thread.queue.isEmpty {
      threads[id]?.held = outcome == "cancelled" ? "stopped" : "failed"
      sendQueue(id)
    }
    send(id, ["type": "turn", "turn": nil, "outcome": .string(outcome)])
    sendConversation(id)
    sendHost()
    if thread.mode == .personal { sendPersonal() }
    sendNext(id)
  }

  // MARK: The person's answer

  private func close(_ id: String, _ card: JSON) {
    threads[id]?.cards.removeAll { $0.id == card }
    send(id, ["type": "interaction-closed", "id": card, "reason": "answered"])
  }

  private func answer(_ id: String, _ card: String, _ body: JSON) throws(RemoteError) {
    guard let thread = threads[id], let ask = thread.cards.first(where: { $0.id.string == card }) else {
      throw Self.refuse("This request is not open any more.", status: 404)
    }
    guard body.never.isNull else { throw Self.refuse() }
    close(id, ask.id)
    switch thread.steps.first {
    case .run(let call): if !permit(id, call, body) { return }
    case .answered(let ifNot):
      let isNo = body.decision.string == "rejected" || body.reply.string == "skip"
      if ask.kind.string == "question" { push(id, "tool", Self.row(ask, body)) }
      if let note = body.feedback.string { push(id, "user", ["text": .string(note), "note": true]) }
      if isNo { threads[id]?.steps = ifNot } else { threads[id]?.steps.removeFirst() }
    default: break
    }
    sendHost()
    if threads[id]?.cards.isEmpty == true { go(id) }
  }

  /// False when the answer ends here.
  private func permit(_ id: String, _ call: DemoCall, _ body: JSON) -> Bool {
    guard body.optionId.string == "reject-once" else {
      if body.optionId.string != "allow-once" { threads[id]?.allowed.insert(call.grant) }
      return true
    }
    let callId = UUID().uuidString
    push(id, "tool", DemoData.tool(callId, call.name, call.input, 0, status: "failed").object ?? [:])
    guard let note = body.note.string else {
      finish(id, "denied")
      return false
    }
    mark(id, ["kind": "denied", "by": "user", "toolCallId": .string(callId)])
    push(id, "user", ["text": .string(note), "note": true])
    threads[id]?.steps = call.ifNot
    return true
  }

  /// The row of questions with the picked labels.
  private static func row(_ card: JSON, _ body: JSON) -> [String: JSON] {
    let answers = card.questions.array.enumerated().map { index, question -> JSON in
      let answer = body.answers[index]
      return [
        "picks": .array(answer.picks.array.compactMap(\.int).map { question.options[$0].label }),
        "other": answer.other,
      ]
    }
    return [
      "id": card.id, "name": "ask_user_question", "title": "Questions", "status": "completed",
      "endTs": DemoData.time(0), "ask": ["questions": card.questions, "result": ["answers": .array(answers)]],
    ]
  }

  private func setMode(_ id: String, _ mode: PermissionMode) {
    guard let thread = threads[id], thread.permission != mode else { return }
    threads[id]?.permission = mode
    mark(
      id,
      [
        "kind": "mode", "mode": .string(mode.rawValue), "from": .string(thread.permission.rawValue), "by": "user",
      ])
    sendConversation(id)
    guard mode == .bypass, case .run = thread.steps.first, !thread.cards.isEmpty else { return }
    for card in thread.cards { close(id, card.id) }
    sendHost()
    go(id)
  }

  // MARK: The queue

  private func changeQueue(_ method: String, _ id: String, _ rest: [String], _ body: JSON) throws(RemoteError) {
    guard let row = rest.first, row != "release" else {
      guard engine != nil || method == "DELETE" else { throw Self.refuse("The engine is off. Start it first.") }
      if method == "DELETE" { threads[id]?.queue = [] }
      threads[id]?.held = nil
      sendQueue(id)
      return sendNext(id)
    }
    guard let index = threads[id]?.queue.firstIndex(where: { $0.id.string == row }),
      var item = threads[id]?.queue[index].object
    else { throw Self.refuse("This message is not in the queue any more.", status: 404) }
    switch method {
    case "PATCH":
      if let text = body.text.string { item["text"] = .string(text) }
      item["editing"] = .bool(body.editing.bool ?? false)
      threads[id]?.queue[index] = .object(item)
    case "DELETE": threads[id]?.queue.remove(at: index)
    default:
      guard threads[id]?.isBusy == true else { throw Self.refuse("The answer ended already.") }
      threads[id]?.queue.remove(at: index)
      interject(id, item["text"] ?? "")
    }
    sendQueue(id)
    sendNext(id)
  }

  /// Sends the first message of the queue when nothing holds it.
  private func sendNext(_ id: String) {
    guard let thread = threads[id], !thread.isBusy, thread.held == nil, engine != nil,
      !thread.queue.contains(where: { $0.editing.bool == true }), var item = thread.queue.first?.object
    else { return }
    threads[id]?.queue.removeFirst()
    sendQueue(id)
    let plan = item["plan"]?.bool == true
    if let files = item.removeValue(forKey: "files"), !files.array.isEmpty { item["attachments"] = files }
    for key in ["id", "queuedAt", "plan", "editing"] { item[key] = nil }
    begin(id, item, plan: plan)
  }

  // MARK: History

  private func files(_ id: String, from entry: Int) -> [String] {
    var paths: [String] = []
    for row in threads[id]?.entries.dropFirst(entry) ?? [] {
      for edit in row.edits.array { if let path = edit.path.string, !paths.contains(path) { paths.append(path) } }
    }
    return paths.map { "\(threads[id]?.folder ?? "")/\($0)" }
  }

  private func rewindPlan(_ id: String, to entry: Int) -> JSON {
    let steps = threads[id]?.prompts.count { $0 >= entry } ?? 0
    let hasFiles = threads[id].map { !$0.entries[min(entry, $0.entries.count)...].allSatisfy(\.attachments.isNull) } ?? false
    return [
      "token": .string(String(entry)), "removes": ["steps": .number(Double(steps))], "background": [:],
      "attachments": .bool(hasFiles), "filesMore": 0,
      "files": .array(files(id, from: entry).map { ["path": .string($0), "state": "clean"] }),
    ]
  }

  private func rewind(_ id: String, _ body: JSON) throws(RemoteError) {
    guard var thread = threads[id], !thread.isBusy, let entry = body.token.string.flatMap(Int.init),
      entry < thread.entries.count
    else { throw Self.refuse("The conversation changed. Open Rewind again.") }
    let restored = body.mode.string == "conversation" ? 0 : files(id, from: entry).count
    if body.mode.string != "files" {
      thread.entries.removeSubrange(entry...)
      thread.ui.apply([.cut(from: entry)])
      thread.lastEnd = nil
    }
    threads[id] = thread
    send(.conversation(id), thread.sync)
    if restored > 0 { mark(id, ["kind": "rewind", "files": .number(Double(restored))]) }
    let number = JSON.number(Double((thread.rewindEnd.n.int ?? 0) + 1))
    let end: JSON = ["outcome": "done", "mode": body.mode, "restored": .number(Double(restored))]
    threads[id]?.rewindEnd = ["n": number, "end": end]
    send(id, ["type": "rewind", "n": number, "end": end])
    sendConversation(id)
  }

  /// A copy of the conversation. With `entry` it ends with the answer to that message.
  private func fork(_ id: String, at entry: Int?) -> JSON {
    guard let thread = threads[id] else { return .null }
    var copy = DemoThread("demo-\(UUID().uuidString.lowercased())", thread.mode, thread.title)
    copy.folder = thread.folder
    copy.model = thread.model
    copy.thinking = thread.thinking
    copy.marks = thread.marks
    let end = entry.flatMap { entry in thread.prompts.first { $0 > entry } } ?? thread.entries.count
    copy.entries = Array(thread.entries[..<end])
    copy.ui = thread.ui
    copy.ui.apply([.cut(from: end)])
    copy.fork = ["id": .string(id), "title": .string(thread.title)]
    threads[copy.id] = copy
    sendLists()
    return ["id": .string(copy.id)]
  }
}
