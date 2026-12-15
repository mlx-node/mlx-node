#if DEBUG
  import PortatoKit
  import UIKit

  /// A host that is not there: it answers the Kit's calls from ``DemoData``.
  actor DemoChannel: HostChannel {
    private let screen: String
    private var readers: [String: AsyncStream<JSON>.Continuation] = [:]
    private var link: AsyncStream<LinkState>.Continuation?
    private var threads: [String: DemoThread] = [:]
    private var isEngineOn: Bool
    private var work: [String: Task<Void, Never>] = [:]

    init(screen: String) {
      self.screen = screen
      isEngineOn = screen != "engine-stopped" && screen != "new-stopped"
    }

    func states() -> AsyncStream<LinkState> {
      let (stream, continuation) = AsyncStream<LinkState>.makeStream()
      link = continuation
      continuation.yield(.connecting)
      continuation.yield(.online(.direct))
      if screen == "offline" {
        Task {
          try? await Task.sleep(for: .milliseconds(400))
          continuation.yield(.offline(.unreachable, retryAt: .now + 25))
        }
      }
      return stream
    }

    func start() {}
    func pause() {}
    func stop() {
      for reader in readers.values { reader.finish() }
      link?.finish()
    }
    func wake() { link?.yield(.online(.direct)) }

    func stream(_ topic: StreamTopic) -> AsyncStream<JSON> {
      let (stream, continuation) = AsyncStream<JSON>.makeStream()
      switch topic {
      case .host:
        readers["host"] = continuation
        continuation.yield(DemoData.host(isEngineOn: isEngineOn, busy: Array(work.keys)))
      case .conversation(let id):
        readers[id] = continuation
        let thread = threads[id] ?? DemoData.thread(id)
        threads[id] = thread
        continuation.yield(thread.sync)
        if id == "chat-stream" { answer(id) }
      case .live:
        let isOn = isEngineOn
        let task = Task {
          for second in 0... {
            if Task.isCancelled { return }
            continuation.yield(DemoData.engine(second: second, isOn: isOn))
            // The first readings come at once, so that the line of the last two minutes is there.
            if second > 100 || !isOn { try? await Task.sleep(for: .seconds(1)) }
          }
        }
        continuation.onTermination = { _ in task.cancel() }
      }
      return stream
    }

    func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
      try? await Task.sleep(for: .milliseconds(250))
      if path.hasPrefix("/api/chat/conversations?") {
        return ["conversations": screen == "empty" ? [] : DemoData.list(work: path.hasSuffix("work"))]
      }
      if path.hasPrefix("/api/remote/fs") { return DemoData.folders(path) }
      if path.contains("/prompt-pictures") { return await DemoData.picture() }
      if path.hasPrefix("/api/engine/") {
        isEngineOn = path.hasSuffix("start")
        readers["live"]?.finish()
        readers["host"]?.yield(DemoData.host(isEngineOn: isEngineOn, busy: []))
        return [:]
      }
      let parts = path.split(separator: "/").map(String.init)
      guard parts.count >= 3 else { throw .refused(message: "No such route.", code: "E_NOT_FOUND", reason: nil, status: 404) }
      if parts.count == 3 {
        let id = "chat-\(Int.random(in: 1_000...9_999))"
        var thread = DemoThread(id: id, isWork: body?.mode.string == "work", title: body?.text.string ?? "")
        thread.mode = body?.shownMode.string ?? "ask"
        thread.entries = [DemoData.entry("user", 0, ["text": body?.text ?? ""])]
        threads[id] = thread
        Task { answer(id) }
        return ["conversation": thread.conversation]
      }
      return try change(method, parts[3], Array(parts.dropFirst(4)), body ?? .null)
    }

    private func change(_ method: String, _ id: String, _ rest: [String], _ body: JSON) throws(RemoteError) -> JSON {
      guard threads[id] != nil else { return [:] }
      switch (method, rest.first) {
      case ("POST", "interactions"):
        if screen == "work-mcp", body.mcp.string == "accept", (body.values[0].string ?? "").count < 4 {
          return ["fields": [["code": "minLength", "n": 4]]]
        }
        threads[id]?.interactions.removeAll { $0.id.string == rest.last }
        send(id, ["type": "interaction-closed", "id": .string(rest.last ?? ""), "reason": "answered"])
        if threads[id]?.interactions.isEmpty == true { answer(id) }
      case ("POST", "permission-mode"):
        threads[id]?.mode = body.mode.string ?? "ask"
        sendConversation(id)
      case ("PATCH", _):
        if let model = body.modelId.string { threads[id]?.model = model }
        if let level = body.thinking.string { threads[id]?.thinking = level }
        if let title = body.title.string { threads[id]?.title = title }
        sendConversation(id)
      case ("POST", "cancel"):
        work[id]?.cancel()
        work[id] = nil
        threads[id]?.isBusy = false
        send(id, ["type": "turn", "turn": nil, "outcome": "cancelled"])
      case ("POST", "prompt"):
        if threads[id]?.isBusy == true {
          let item: JSON = [
            "id": .string(UUID().uuidString), "text": body.text, "files": [], "queuedAt": DemoData.time(0),
          ]
          threads[id]?.queue.append(item)
          sendQueue(id)
        } else {
          push(id, DemoData.entry("user", 0, ["text": body.text]))
          answer(id)
        }
      case ("DELETE", "queue"):
        threads[id]?.queue.removeAll { $0.id.string == rest.last }
        sendQueue(id)
      case ("DELETE", _): threads[id] = nil
      default: break
      }
      return [:]
    }

    // MARK: Events

    private func send(_ id: String, _ event: JSON) {
      guard case .object(var fields) = event, threads[id] != nil else { return }
      threads[id]?.seq += 1
      fields["seq"] = .number(Double(threads[id]?.seq ?? 0))
      readers[id]?.yield(.object(fields))
    }

    private func sendConversation(_ id: String) {
      if let thread = threads[id] { send(id, ["type": "conversation", "conversation": thread.conversation]) }
    }

    private func sendQueue(_ id: String) {
      let queue = threads[id]?.queue ?? []
      send(id, ["type": "queue", "queue": ["items": .array(queue), "count": .number(Double(queue.count))]])
    }

    private func push(_ id: String, _ entry: JSON) {
      threads[id]?.entries.append(entry)
      send(id, ["type": "ops", "ops": [["op": "push", "entry": entry]]])
    }

    /// Thinks for a moment, then writes an answer word by word.
    private func answer(_ id: String) {
      guard work[id] == nil else { return }
      work[id] = Task {
        threads[id]?.isBusy = true
        send(id, ["type": "turn", "turn": ["turnId": "t", "phase": "running", "startedAt": DemoData.time(0)]])
        try? await Task.sleep(for: .seconds(1.2))
        await write(id, "thinking", "The person wants a clear answer. I compare the two ways and give one example.")
        await write(id, "assistant", DemoData.answer)
        guard !Task.isCancelled else { return }
        threads[id]?.isBusy = false
        work[id] = nil
        send(id, ["type": "turn", "turn": nil, "outcome": "completed"])
      }
    }

    private func write(_ id: String, _ kind: String, _ text: String) async {
      let index = threads[id]?.entries.count ?? 0
      push(id, DemoData.entry(kind, 0, ["text": ""]))
      var left = Substring(text)
      while !left.isEmpty, !Task.isCancelled {
        let part = left.prefix(7)
        left = left.dropFirst(7)
        let end: JSON = left.isEmpty ? DemoData.time(0) : nil
        send(
          id,
          [
            "type": "ops",
            "ops": [["op": "text", "index": .number(Double(index)), "append": .string(String(part)), "endTs": end]],
          ])
        try? await Task.sleep(for: .milliseconds(30))
      }
      threads[id]?.entries[index] = DemoData.entry(kind, 0, ["text": .string(text), "endTs": DemoData.time(0)])
    }
  }
#endif
