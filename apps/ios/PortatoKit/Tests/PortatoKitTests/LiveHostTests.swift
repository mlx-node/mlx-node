#if os(macOS)
  import CoreGraphics
  import Foundation
  import ImageIO
  import Synchronization
  import Testing

  @testable import PortatoKit

  /// The development host of `packages/desktop/scripts/dev-remote-host.ts` as a child process.
  private final class DevHost: Sendable {
    private let process = Process()
    private let input = Pipe()
    private let lines = Mutex<[String]>([])

    init(home: URL, _ arguments: String...) throws {
      let output = Pipe()
      let repository =
        ProcessInfo.processInfo.environment["PORTATO_REPO"].map { URL(fileURLWithPath: $0) }
        ?? URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "../../../../..")
      process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      process.currentDirectoryURL = repository.appending(path: "packages/desktop").standardizedFileURL
      process.arguments =
        ["oxnode", "--conditions=@mlx-node/source", "scripts/dev-remote-host.ts", "--home", home.path] + arguments
      process.standardInput = input
      process.standardOutput = output
      process.standardError = output
      let rest = Mutex(Data())
      output.fileHandleForReading.readabilityHandler = { [weak self] handle in
        let data = handle.availableData
        let found = rest.withLock { rest -> [String] in
          rest.append(data)
          var found: [String] = []
          while let end = rest.firstIndex(of: 10) {
            found.append(String(decoding: rest[..<end], as: UTF8.self))
            rest = Data(rest[rest.index(after: end)...])
          }
          return found
        }
        self?.lines.withLock { $0 += found }
        if data.isEmpty { handle.readabilityHandler = nil }
      }
      try process.run()
    }

    deinit { if process.isRunning { process.terminate() } }

    func tell(_ command: String) throws {
      try input.fileHandleForWriting.write(contentsOf: Data((command + "\n").utf8))
    }

    /// The last line that starts with `start`, as soon as there is one.
    func line(_ start: String) async throws -> String {
      try await wait("the host's line \(start)") { self.lines.withLock { $0.last { $0.hasPrefix(start) } } }
    }

    /// The line that answers `command`, not one from an earlier time.
    func answer(_ command: String, _ start: String) async throws -> String {
      lines.withLock { $0.removeAll { $0.hasPrefix(start) } }
      try tell(command)
      return try await line(start)
    }

    func said(_ line: String) -> Bool { lines.withLock { $0.contains(line) } }

    func codes() async throws -> (pin: String, code: String) {
      let words = try await line("PIN ").split(separator: " ").map(String.init)
      try #require(words.count == 4)
      return (words[1], words[3])
    }

    /// Returns when the port is free again.
    func stop() async throws {
      process.terminate()
      process.waitUntilExit()
      try await Task.sleep(for: .seconds(2))
    }
  }

  private func wait<Value: Sendable>(
    _ what: String, seconds: Double = 30, _ location: SourceLocation = #_sourceLocation,
    _ value: @Sendable () async -> Value?
  ) async throws -> Value {
    let end = Date.now.addingTimeInterval(seconds)
    while Date.now < end {
      if let value = await value() { return value }
      try await Task.sleep(for: .milliseconds(20))
    }
    throw Missing(what: what)
  }

  private struct Missing: Error, CustomStringConvertible {
    var what: String
    var description: String { "never: \(what)" }
  }

  private let start = Date.now
  private func say(_ text: String) { print(String(format: "LIVE %6.2fs  ", Date.now.timeIntervalSince(start)) + text) }

  /// Against the real gateway. Run with `PORTATO_LIVE=1 swift test --filter LiveHostTests`.
  @Suite(.serialized, .enabled(if: ProcessInfo.processInfo.environment["PORTATO_LIVE"] == "1"))
  @MainActor struct LiveHostTests {
    private let home = FileManager.default.temporaryDirectory.appending(path: "portato-live-\(UUID().uuidString)")
    private let secrets: MemorySecretStore
    private let vault: HostVault

    init() {
      secrets = MemorySecretStore()
      vault = HostVault(defaults: MemoryDefaults(), secrets: secrets, systemName: "Zoë's iPhone")
    }

    private func flow() -> PairingFlow {
      PairingFlow(vault: vault, deviceKind: "mobile", transport: NetworkPairingTransport())
    }

    private func codesStage(_ flow: PairingFlow) async throws -> PairingProblem? {
      try await wait("the codes stage") {
        await MainActor.run { () -> PairingProblem?? in
          if case .codes(_, _, let problem) = flow.stage { return .some(problem) }
          return nil
        }
      }
    }

    private func paired(_ flow: PairingFlow) async throws -> SavedHost {
      try await wait("the pairing (now \(flow.stage))") {
        await MainActor.run { if case .paired(let host) = flow.stage { host } else { nil } }
      }
    }

    private func pair(_ flow: PairingFlow, with host: DevHost) async throws -> SavedHost {
      _ = try await codesStage(flow)
      let codes = try await host.codes()
      flow.submit(verificationCode: codes.code, pin: codes.pin)
      return try await paired(flow)
    }

    private func open(_ host: SavedHost) async throws -> HostSession {
      let session = HostSession(host: host, channel: try #require(vault.channel(for: host)))
      session.start()
      return session
    }

    private func link(_ session: HostSession, _ what: String, _ test: @escaping @Sendable (LinkState) -> Bool)
      async throws
    {
      do {
        _ = try await wait(what) { await MainActor.run { test(session.link) ? true : nil } }
      } catch {
        Issue.record("\(what): the link is \(session.link)")
        throw error
      }
      say("link: \(session.link)")
    }

    /// Makes a Work conversation whose command needs an answer, allows it, and reads to the end.
    private func work(_ session: HostSession) async throws -> ThreadStore {
      let lists = try await wait("the lists") { await MainActor.run { session.conversations(.work) } }
      say("\(lists.count) Work conversations, \(session.conversations(.chat)?.count ?? 0) chats")
      let conversation = try await session.create(
        NewConversation(place: .noFolder, text: "run the tests", modelId: session.state?.models.first?.id))
      say("created \(conversation.id) in mode \(conversation.mode)")
      let thread = session.thread(conversation.id)
      Task { await thread.follow() }
      let card = try await wait("an approval card") { await MainActor.run { thread.state.interactions.first } }
      guard case .permission(let ask) = card.body else { throw Missing(what: "a permission card") }
      say("card: \(ask.title) | \(ask.command ?? "-") | \(ask.options.map(\.id))")
      let allow = try #require(ask.option(.allowOnce))
      try await thread.answer(card, .option(allow.id))
      _ = try await wait("the end of the turn", seconds: 90) {
        await MainActor.run { thread.state.lastEnd != nil && !thread.state.isBusy ? true : nil }
      }
      #expect(thread.state.interactions.isEmpty)
      let listed = try await wait("the conversation in the list") {
        await MainActor.run { session.conversations(.work)?.first { $0.id == conversation.id } }
      }
      say("listed: \(listed.title) | \(listed.modelId) | \(listed.permissionMode)")
      say("turn end: \(String(describing: thread.state.lastEnd))")
      for entry in thread.state.entries {
        switch entry.body {
        case .user(let message): say("  user: \(message.text)")
        case .assistant(let text): say("  assistant: \(text.prefix(90).replacing("\n", with: " "))")
        case .tool(let call): say("  tool: \(call.name) \(call.title) [\(call.status)]")
        default: break
        }
      }
      #expect(
        thread.state.entries.contains {
          if case .tool(let call) = $0.body { call.status == "completed" } else { false }
        })
      return thread
    }

    /// The host keeps one row for this device: a new pairing replaces it, and Forget removes it.
    @Test(.timeLimit(.minutes(1))) func pairAgainAndForget() async throws {
      let host = try DevHost(home: home, "--port", "18544", "--auto-approve")
      _ = try await host.line("ready")
      let count: @Sendable () async throws -> String = {
        try await host.answer("devices", "paired devices: ")
      }
      var pins: Set<String> = []
      for _ in 1...2 {
        let flow = flow()
        flow.request(address: "127.0.0.1", port: 18544)
        _ = try await codesStage(flow)
        let used = pins
        let codes = try await wait("a new PIN") { () -> (pin: String, code: String)? in
          guard let codes = try? await host.codes(), !used.contains(codes.pin) else { return nil }
          return codes
        }
        pins.insert(codes.pin)
        flow.submit(verificationCode: codes.code, pin: codes.pin)
        _ = try await paired(flow)
        #expect(try await count() == "paired devices: 1")
      }

      let portato = Portato(vault: vault, defaults: MemoryDefaults())
      let session = try #require(portato.session)
      try await link(session, "online with the second pairing") { $0 == .online(.direct) }
      portato.forget(vault.hosts[0])
      #expect(portato.session == nil && vault.hosts.isEmpty)
      _ = try await wait("the host to drop this device") {
        (try? await count()) == "paired devices: 0" ? true : nil
      }
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }

    @Test(.timeLimit(.minutes(3))) func pairAndWorkAndReconnect() async throws {
      var host = try DevHost(home: home, "--port", "18543", "--auto-approve")
      _ = try await host.line("ready")
      let flow = flow()
      flow.request(address: "127.0.0.1", port: 18543)
      _ = try await codesStage(flow)
      let codes = try await host.codes()
      flow.submit(verificationCode: "0000-0000", pin: codes.pin)
      #expect(try await codesStage(flow) == .wrongVerificationCode)
      flow.submit(verificationCode: codes.code, pin: codes.pin == "111111" ? "222222" : "111111")
      #expect(
        try await wait("the wrong PIN") {
          await MainActor.run {
            if case .codes(_, _, .wrongPin?) = flow.stage { true } else { nil }
          }
        })
      flow.submit(verificationCode: codes.code.lowercased(), pin: codes.pin)
      let saved = try await paired(flow)
      say("paired: \(saved.name) \(saved.addresses) \(saved.port) \(saved.deviceKind ?? "-")")
      #expect(!saved.hasRelay)

      let session = try await open(saved)
      try await link(session, "online") { $0 == .online(.direct) }
      let thread = try await work(session)
      let entries = thread.state.entries.count

      say("stop the host")
      try await host.stop()
      try await link(session, "offline") { if case .offline(.unreachable, _?) = $0 { true } else { false } }
      await #expect(throws: RemoteError.disconnected) { try await session.startEngine() }
      host = try DevHost(home: home, "--port", "18543", "--auto-approve")
      try await link(session, "online again") { $0 == .online(.direct) }
      _ = try await wait("the thread after the restart") {
        await MainActor.run { thread.state.entries.count >= entries ? true : nil }
      }
      try await thread.send("run it once more")
      _ = try await wait("a new card") { await MainActor.run { thread.state.interactions.first } }
      say("a new card on the same thread, \(thread.state.entries.count) entries")
      try await thread.stop()

      vault.ownName = "LYN"
      vault.tellName()
      let running = host
      _ = try await wait("the new name on the host") {
        try? running.tell("devices")
        try? await Task.sleep(for: .milliseconds(200))
        return running.said("device LYN: control, mobile") ? true : nil
      }

      // Engine only limits computers, so the phone keeps its link.
      try host.tell("inference")
      _ = try await host.line("shares inference")
      _ = try await wait("the end of the stopped turn") {
        await MainActor.run { thread.state.interactions.isEmpty && !thread.state.isBusy ? true : nil }
      }
      try await thread.send("run it under Engine only")
      _ = try await wait("a card under Engine only") { await MainActor.run { thread.state.interactions.first } }
      try await thread.stop()
      #expect(session.link == .online(.direct))
      try host.tell("off")
      _ = try await host.line("shares off")
      await session.retry()
      try await link(session, "sharing off") { if case .offline(.sharingOff, _?) = $0 { true } else { false } }
      try host.tell("control")
      _ = try await host.line("shares control")
      await session.retry()
      try await link(session, "online") { $0 == .online(.direct) }
      try host.tell("forget")
      try await link(session, "not paired") { $0 == .offline(.notPaired, retryAt: nil) }
      await session.stop()

      try await host.stop()
      for file in ["tls-cert.pem", "tls-key.pem"] {
        try FileManager.default.removeItem(at: home.appending(path: "remote/\(file)"))
      }
      host = try DevHost(home: home, "--port", "18543")
      _ = try await host.line("ready")
      let changed = try await open(saved)
      try await link(changed, "another certificate") { $0 == .offline(.identityChanged, retryAt: nil) }
      await changed.stop()
      try await host.stop()

      let renewed = try DevHost(home: home, "--port", "18543", "--fresh")
      _ = try await renewed.line("ready")
      let again = try await open(saved)
      // A new home is a new identity, so this is another device at the old address.
      try await link(again, "another host") { if case .offline(.unreachable, _?) = $0 { true } else { false } }
      await again.stop()
      try await renewed.stop()
      try FileManager.default.removeItem(at: home)
    }

    @Test(.timeLimit(.minutes(3))) func relayOnly() async throws {
      var host = try DevHost(home: home, "--port", "18553", "--relay-only", "--pin")
      let code = try await host.line("portato-pair-v1:")
      _ = try await host.line("relay: connected")
      let flow = flow()
      flow.pair(code: code)
      let saved = try await paired(flow)
      say("paired over the relay: \(saved.name) \(saved.addresses) relay \(saved.hasRelay)")
      #expect(saved.hasRelay && saved.addresses.isEmpty)
      let session = try await open(saved)
      try await link(session, "online") { $0 == .online(.relay) }
      _ = try await work(session)
      try host.tell("drop")
      try await link(session, "offline") { !$0.isOnline }
      try await link(session, "online again") { $0 == .online(.relay) }
      try await host.stop()
      try await link(session, "offline") { if case .offline = $0 { true } else { false } }
      host = try DevHost(home: home, "--port", "18553", "--relay-only")
      try await link(session, "online after a restart") { $0 == .online(.relay) }
      await session.stop()
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }

    @Test(.timeLimit(.minutes(2))) func nearbyHostAndItsEngine() async throws {
      let name = "Live test host"
      let host = try DevHost(
        home: home, "--port", "18563", "--auto-approve", "--relay", "--name", name)
      _ = try await host.line("ready")
      let browser = NearbyBrowser()
      browser.start()
      let nearby = try await wait("the host on Bonjour") {
        await MainActor.run { browser.hosts.first { $0.name == name } }
      }
      say("nearby: \(nearby)")
      let flow = flow()
      flow.request(nearby)
      let saved = try await pair(flow, with: host)
      browser.stop()
      say("paired: \(saved.addresses) relay \(saved.hasRelay)")
      #expect(saved.hasRelay)
      #expect(saved.addresses.allSatisfy { !$0.contains("%") })
      let session = try await open(saved)
      try await link(session, "online") { $0 == .online(.direct) }

      let client = vault.client(for: saved)
      let route = try #require(secrets.read(saved.id)?.relay)
      let moving = HostSession(
        host: saved,
        channel: ControlChannel(
          source: ControlChannel.Source(
            open: { () async throws(LinkFailure) in
              let headers = await client.credentials?.headers ?? []
              let wire = try await client.dialer.open(
                .relay(route),
                webSocket: WebSocketLink.options(headers: headers, maxMessage: 1 << 20))
              return (WebSocketLink(wire: wire, content: .text), .relay)
            }, openDirect: { await client.openDirect() })))
      moving.start()
      try await link(moving, "online on the relay") { $0 == .online(.relay) }
      try await link(moving, "online on the direct way") { $0 == .online(.direct) }
      _ = try await moving.webProviders()
      say("moved from the relay to the direct way")
      await moving.stop()

      let watching = Task { await session.watchEngine() }
      _ = try await wait("5 readings") { await MainActor.run { session.engineHistory.steps.count >= 4 ? true : nil } }
      say("engine: \(session.engine?.status.rawValue ?? "-"), tok/s \(session.engineHistory.points.map(\.output))")
      #expect(Set(session.engineHistory.points.map(\.output)).count > 1)
      #expect(session.engineHistory.steps.allSatisfy { $0.total >= 0 && $0.total < 64 })
      try await session.stopEngine()
      _ = try await wait("the engine's stop") {
        await MainActor.run { session.engine?.status == .stopped ? true : nil }
      }
      try await session.startEngine()
      _ = try await wait("the engine's start") {
        await MainActor.run { session.engine?.status == .running ? true : nil }
      }
      say("engine stopped and started")
      watching.cancel()
      await session.stop()
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }

    private func until(_ thread: ThreadStore, _ what: String, _ test: @escaping @Sendable (ThreadState) -> Bool)
      async throws
    {
      do {
        _ = try await wait(what, seconds: 60) { await MainActor.run { test(thread.state) ? true : nil } }
        say(what)
      } catch {
        Issue.record("no \(what): \(thread.state.turn == nil ? "idle" : "busy"), \(thread.state.entries.count) entries")
        throw error
      }
    }

    /// A Work conversation whose commands all get a yes.
    private func allowed(_ session: HostSession, _ text: String) async throws -> ThreadStore {
      let conversation = try await session.create(
        NewConversation(place: .noFolder, text: text, modelId: session.state?.models.first?.id))
      let thread = session.thread(conversation.id)
      Task { await thread.follow() }
      Task {
        while thread.state.gone == nil {
          if let card = thread.state.interactions.first, case .permission(let ask) = card.body,
            let allow = ask.option(.allowOnce)
          {
            _ = try? await thread.answer(card, .option(allow.id))
          }
          try? await Task.sleep(for: .milliseconds(100))
        }
      }
      return thread
    }

    /// A file that goes to the host over a link that breaks, a message with it, and a file that nobody sent.
    /// Fails when the phone and the host do not agree on the route, or when the host's file has other bytes.
    @Test(.timeLimit(.minutes(2)), arguments: [LinkPath.direct, .relay])
    func uploadAndSend(over way: LinkPath) async throws {
      let host =
        way == .direct
        ? try DevHost(home: home, "--port", "18593", "--auto-approve")
        : try DevHost(home: home, "--port", "18593", "--relay-only", "--pin")
      let flow = flow()
      let saved: SavedHost
      if way == .direct {
        _ = try await host.line("ready")
        flow.request(address: "127.0.0.1", port: 18593)
        saved = try await pair(flow, with: host)
      } else {
        let code = try await host.line("portato-pair-v1:")
        _ = try await host.line("relay: connected")
        flow.pair(code: code)
        saved = try await paired(flow)
      }
      let session = try await open(saved)
      try await link(session, "online") { $0 == .online(way) }

      var data = Data(count: 12_000_000)
      data.withUnsafeMutableBytes { arc4random_buf($0.baseAddress, $0.count) }
      data[0] = 0
      let file = home.appending(path: "clip.mp4")
      try data.write(to: file)
      func pick() async throws -> (item: PortatoKit.Attachment, upload: Upload) {
        let item = try await PortatoKit.Attachment.read(file, seesImages: false)
        session.uploads.start([item])
        return (item, try #require(item.upload))
      }
      func done(_ upload: Upload) async throws -> String {
        try await wait("the upload (now \(upload.state))", seconds: 60) {
          await MainActor.run { if case .done(let path) = upload.state { path } else { nil } }
        }
      }

      let (item, upload) = try await pick()
      _ = try await wait("the first part") { await MainActor.run { upload.sent > 0 ? true : nil } }
      await session.pause()
      _ = try await wait("an upload that waits") { await MainActor.run { upload.state == .waiting ? true : nil } }
      say("the link broke at \(upload.sent) of \(upload.bytes) bytes")
      #expect(upload.sent < upload.bytes)
      await session.resume()
      let path = try await done(upload)
      say("uploaded \(upload.bytes) bytes to \(path)")
      #expect(try Data(contentsOf: URL(fileURLWithPath: path)) == data && upload.name == "clip.mp4")

      let (_, second) = try await pick()
      let other = try await done(second)
      say("the second one is \(second.name)")
      #expect(second.name == "clip-2.mp4" && other != path)
      session.uploads.remove(second)
      _ = try await wait("the removal") { FileManager.default.fileExists(atPath: other) ? nil : true }

      let conversation = try await session.create(
        NewConversation(
          place: .noFolder, text: "diff", modelId: session.state?.models.first?.id, attachments: [item]))
      let thread = session.thread(conversation.id)
      Task { await thread.follow() }
      try await until(thread, "the message in the transcript") { !$0.entries.isEmpty }
      let shown = thread.state.entries.compactMap { entry in
        if case .user(let message) = entry.body { message.attachments } else { nil }
      }
      say("the transcript shows \(shown)")
      #expect(shown.first == [.file(name: "clip.mp4", bytes: data.count)])
      // The message named it, so the chip of a message that came back can no longer remove it.
      session.uploads.remove(upload)
      try await Task.sleep(for: .seconds(1))
      #expect(FileManager.default.fileExists(atPath: path))
      try await thread.stop()
      await session.stop()
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }

    /// Every action that the phone offers on a conversation, with the host's own answer to it.
    @Test(.timeLimit(.minutes(5))) func everyAction() async throws {
      let host = try DevHost(home: home, "--port", "18583", "--auto-approve")
      _ = try await host.line("ready")
      let flow = flow()
      flow.request(address: "127.0.0.1", port: 18583)
      let session = try await open(try await pair(flow, with: host))
      try await link(session, "online") { $0.isOnline }

      let thread = try await allowed(session, "diff")
      try await until(thread, "the first answer") { $0.lastEnd != nil && !$0.isBusy }
      let use = try await thread.contextUse()
      say("context: \(use.used ?? -1), \(use.parts.count) parts")
      #expect(use.used != nil && !use.parts.isEmpty)
      let fork = try await thread.fork(at: 0)
      #expect(fork != thread.id)
      let copy = session.thread(fork)
      let reading = Task { await copy.follow() }
      try await until(copy, "the copy") { $0.conversation?.forkOf != nil && !$0.entries.isEmpty }
      reading.cancel()
      try await thread.recap()
      try await until(thread, "the recap") { $0.historyEnd?.work == .recap && $0.recapping == nil }
      try await thread.compact()
      try await until(thread, "the compaction") { $0.historyEnd?.work == .compact && !$0.isCompacting }
      say("compacted: \(thread.state.historyEnd?.outcome ?? "-")")

      try await thread.send("slow")
      try await until(thread, "a running answer") { $0.isBusy }
      try await thread.send("first", whenBusy: .queue)
      try await thread.send("second", whenBusy: .queue)
      try await until(thread, "two queued messages") { $0.queue.items.count == 2 }
      let rows = thread.state.queue.items
      try await thread.startEdit(rows[0].id)
      try await thread.setQueued(rows[0].id, text: "first, but better")
      try await until(thread, "the new words") { $0.queue.items.first?.text == "first, but better" }
      try await thread.sendQueuedNow(rows[0].id)
      try await until(thread, "one queued message") { $0.queue.items.map(\.text) == ["second"] }
      try await thread.clearQueue()
      try await until(thread, "an empty queue") { $0.queue.items.isEmpty }
      try await thread.stop()
      try await until(thread, "the stop") { !$0.isBusy }

      let edits = try await allowed(session, "diff")
      try await until(edits, "the edits") { $0.lastEnd != nil && !$0.isBusy }
      let first = try #require(edits.state.entries.firstIndex { if case .user = $0.body { true } else { false } })
      let files = try await edits.planRewind(to: first, ts: edits.state.entries[first].ts)
      say("rewind: \(files.steps) steps, \(files.fileCount) files, \(files.conflicts) changed")
      #expect(files.fileCount > 0 && files.conflicts > 0)
      try await edits.rewind(files, .files)
      try await until(edits, "the files back") { $0.rewindEnd?.mode == .files }
      #expect(edits.state.rewindEnd?.restored == files.fileCount)
      let number = edits.state.rewindEnd?.number
      try await edits.rewind(try await edits.planRewind(to: first, ts: edits.state.entries[first].ts), .conversation)
      try await until(edits, "the conversation back") { $0.rewindEnd?.number != number }
      #expect(edits.state.entries.allSatisfy { if case .user = $0.body { false } else { true } })

      let goal = try await allowed(session, "/goal Fix the flaky cache tests")
      try await until(goal, "a goal") { $0.goal?.actions.contains(.pause) == true }
      // The scripted agent takes a stop only at the end of a round of 8 s, and the host ends an agent that is 5 s late.
      try await Task.sleep(for: .seconds(5))
      try await goal.goal(.pause)
      try await until(goal, "a paused goal") { $0.goal?.state == .paused }
      try await goal.goal(.resume)
      try await until(goal, "a goal that works again") { $0.goal?.isRunning == true }
      try await Task.sleep(for: .seconds(5))
      try await goal.goal(.pause)
      try await until(goal, "a goal to clear") { $0.goal?.actions.contains(.clear) == true && !$0.isBusy }
      try await goal.goal(.clear)
      try await until(goal, "no goal") { $0.goal == nil }

      let background = try await allowed(session, "background")
      try await until(background, "a command, a monitor, an agent and a schedule") { state in
        let tasks = state.running.compactMap { if case .task(let row) = $0, row.canStop { row } else { nil } }
        let agents = state.running.count { if case .agent(let row) = $0 { row.canStop } else { false } }
        return tasks.contains { $0.isMonitor } && tasks.contains { !$0.isMonitor } && agents == 1
          && state.schedules.count == 1 && !state.isBusy
      }
      for case .agent(let row) in background.state.running { try await background.stopAgent(row.id) }
      for case .task(let row) in background.state.running { try await background.stopTask(row.id) }
      let schedule = try #require(background.state.schedules.first)
      try await background.deleteSchedule(schedule.id)
      try await until(background, "no background work") { $0.running.isEmpty && $0.schedules.isEmpty }

      let helper = try await allowed(session, "agentview")
      try await until(helper, "an agent that takes messages") { state in
        state.running.contains { if case .agent(let row) = $0 { row.canMessage } else { false } }
      }
      for case .agent(let row) in helper.state.running {
        let watching = Task { await helper.watch(row.id) }
        _ = try await wait("the agent's own transcript", seconds: 60) {
          await MainActor.run { (helper.feeds[row.id]?.entries.count ?? 0) > 2 ? true : nil }
        }
        #expect(helper.feeds[row.id]?.phase == .live)
        #expect(try await helper.message(row.id, "Look at the cache first") == .sent)
        try await helper.stopAgent(row.id)
        _ = try await wait("the agent's stored transcript", seconds: 60) {
          await MainActor.run { helper.feeds[row.id]?.phase == .ended ? true : nil }
        }
        say("agent: \(helper.feeds[row.id]?.entries.count ?? 0) entries of its own")
        watching.cancel()
      }
      try await until(helper, "the agent stopped") { $0.running.isEmpty }

      let workflow = try await allowed(session, "twoagents")
      try await until(workflow, "a workflow with two agents") { state in
        state.running.contains { if case .run(let row) = $0 { row.agents.count { $0.canStop } == 2 } else { false } }
      }
      for case .run(let row) in workflow.state.running {
        let agent = try #require(row.agents.first)
        try await workflow.stopAgent(agent.id)
        try await until(workflow, "one agent stopped by the person") {
          $0.agent(agent.id)?.wasStoppedByPerson == true
        }
        try await workflow.stopRun(row.id)
      }
      try await until(workflow, "no workflow") { $0.running.isEmpty }

      let picture = try await allowed(session, "picture")
      try await until(picture, "a tool's picture") { state in
        state.entries.contains { if case .tool(let call) = $0.body { !call.pictures.isEmpty } else { false } }
          && !state.isBusy
      }
      for entry in picture.state.entries {
        guard case .tool(let call) = entry.body, let shown = call.pictures.first else { continue }
        let data = try #require(await picture.picture(call: call.id, shown.id))
        say("picture: \(data.count) bytes")
      }

      let asked = try await session.create(NewConversation(place: .noFolder, text: "leftpad"))
      let ruled = session.thread(asked.id)
      Task { await ruled.follow() }
      let card = try await wait("a card") { await MainActor.run { ruled.state.interactions.first } }
      try await ruled.answer(card, .neverAllow(exact: false))
      let rules = try await ruled.neverRules()
      say("rules: \(rules.map(\.words))")
      try await ruled.removeRule(try #require(rules.first).id)
      #expect(try await ruled.neverRules().isEmpty)

      let folder = home.appending(path: "garden")
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      for words in ["init -b main", "commit --allow-empty -m start", "branch watering"] {
        let git = Process()
        git.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        git.arguments =
          ["-C", folder.path, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
          + words.split(separator: " ").map(String.init)
        git.standardOutput = FileHandle.nullDevice
        try git.run()
        git.waitUntilExit()
      }
      guard case .repo(let repo) = try await session.git(in: folder.path) else { throw Missing(what: "a repository") }
      #expect(repo.head == "main" && Set(repo.branches.map(\.name)) == ["main", "watering"])
      let switched = try await session.switchBranch("watering", in: folder.path)
      #expect(switched.refusal == nil)
      guard case .repo(let after) = switched.git else { throw Missing(what: "the repository after the switch") }
      #expect(after.head == "watering")
      guard case .ok(let path, let name) = try await session.checkFolder(folder.path) else {
        throw Missing(what: "a folder to attach")
      }

      let sees = try #require(session.state?.models.first { $0.takesImages })
      let pixels = try #require(
        CGContext(
          data: nil, width: 40, height: 40, bitsPerComponent: 8, bytesPerRow: 0,
          space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage())
      let png = NSMutableData()
      let target = try #require(CGImageDestinationCreateWithData(png, "public.png" as CFString, 1, nil))
      CGImageDestinationAddImage(target, pixels, nil)
      #expect(CGImageDestinationFinalize(target))
      let image = try await PreparedImage.prepare(png as Data)
      let message = try await session.create(
        NewConversation(
          place: .folder(folder.path), text: "hello", modelId: sees.id,
          attachments: [
            Attachment(.image(image)), Attachment(.text(name: "notes.txt", text: "Water the fern.")),
            Attachment(.pdf(name: "plan.pdf", pages: [image.jpeg])), Attachment(.folder(name: name, path: path)),
          ]))
      let carried = session.thread(message.id)
      Task { await carried.follow() }
      try await until(carried, "a message with a picture, a text, a PDF and a folder") { state in
        state.entries.contains { if case .user(let sent) = $0.body { sent.attachments.count == 4 } else { false } }
      }

      let providers = try await session.webProviders()
      say("web: \(providers.picked ?? "off") of \(providers.searches.map(\.id))")
      if let other = providers.searches.first(where: { $0.isConfigured && $0.id != providers.picked }) {
        #expect(try await session.setSearch(other.id).picked == other.id)
        #expect(try await session.setSearch(nil).picked == nil)
      }
      // The key route is open to a phone. The host refuses this form before it asks the provider.
      let keyed = try #require(providers.keyed.first { !$0.isLinked })
      do throws(RemoteError) {
        _ = try await session.saveKey("short", for: keyed)
        Issue.record("the host took a short key")
      } catch {
        #expect(error.message == "That does not look like an API key.")
      }
      #expect(await thread.refreshMail())
      await session.stop()
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }

    /// The Images page over the real gateway, with the dashboard's fake picture engine behind it.
    @Test(.timeLimit(.minutes(2))) func pictures() async throws {
      let host = try DevHost(home: home, "--port", "18563", "--auto-approve")
      _ = try await host.line("ready")
      let flow = flow()
      flow.request(address: "127.0.0.1", port: 18563)
      let session = try await open(try await pair(flow, with: host)), images = session.images
      try await link(session, "online") { $0 == .online(.direct) }
      let watch = Task { await images.watch() }
      let state = try await wait("the gallery") { await MainActor.run { images.state } }
      say("\(state.images.count) pictures, ready: \(state.create.isReady) \(state.edit.isReady), \(state.parts.count) parts")
      #expect(state.isEngineRunning && state.create.isReady && !state.images.isEmpty && !state.parts.isEmpty)
      let small = await images.picture(state.images[0].id), full = await images.picture(state.images[0].id, isFull: true)
      #expect(small != nil && full != nil)

      let light = CGContext(
        data: nil, width: 640, height: 480, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
      let given = try #require(light?.makeImage().flatMap { PreparedImage.encode($0, quality: 0.8) })
      images.draft.pictures = [.given(try await PreparedImage.prepare(given))]
      images.draft.text = "Put a lighthouse on it"
      await images.send()
      let first = try #require(images.openId)
      images.draft.text = "Now at night"
      await images.send()
      #expect(images.held.count == 1 && images.notice == nil)
      _ = try await wait("a step with its picture") { await MainActor.run { images.openJob?.preview } }
      say("drawing: \(images.openJob.map { "\($0.step) of \($0.totalSteps)" } ?? "-")")
      // The run goes on while the app is in the background.
      await session.pause()
      try await Task.sleep(for: .seconds(1))
      await session.resume()
      let second = try await wait("the held change") { await MainActor.run { images.openId == first ? nil : images.openId } }
      _ = try await wait("its picture", seconds: 60) { await MainActor.run { images.openRecord?.id == second ? true : nil } }
      let family = try #require(images.openFamilyId)
      #expect(images.state?.versions(family).map(\.kind) == [.given, .edit, .edit])

      await images.vary(try #require(images.openRecord))
      let job = try await wait("the variation") { await MainActor.run { images.openJob } }
      await images.stop(job)
      _ = try await wait("the stop") { await MainActor.run { images.openId == second ? true : nil } }
      #expect(images.notice == .stopped(step: job.step, hasWords: false) && images.draft.isEmpty)
      try await images.delete(ImageFamily(id: family, versions: images.state?.versions(family) ?? []))
      _ = try await wait("the gallery") { await MainActor.run { images.openId == nil ? true : nil } }
      watch.cancel()
      await session.stop()
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }

    /// Fails when the phone and the host do not agree on the route for a key of another app, when that key can do more
    /// than use the models, or when it outlives the pairing of the phone.
    @Test(.timeLimit(.minutes(1)), arguments: [LinkPath.direct, .relay])
    func aKeyForLegato(over way: LinkPath) async throws {
      let host =
        way == .direct
        ? try DevHost(home: home, "--port", "18563", "--auto-approve")
        : try DevHost(home: home, "--port", "18563", "--relay-only", "--pin")
      let flow = flow()
      let phone: SavedHost
      if way == .direct {
        _ = try await host.line("ready")
        flow.request(address: "127.0.0.1", port: 18563)
        phone = try await pair(flow, with: host)
      } else {
        let code = try await host.line("portato-pair-v1:")
        _ = try await host.line("relay: connected")
        flow.pair(code: code)
        phone = try await paired(flow)
      }

      let (items, legatoSecrets) = (MemoryAppItems(), MemorySecretStore())
      let legato = HostVault(
        defaults: MemoryDefaults(), secrets: legatoSecrets, systemName: "Zoë's iPhone (Legato)")
      let portato = PortatoAccess(vault: legato, defaults: MemoryDefaults(), items: items)
      let access = LegatoAccess(vault: vault, items: items)
      func connect() async throws -> SavedHost {
        #expect(portato.ask())
        access.look(open: phone.id)
        access.allow { true }
        _ = try await wait("the key") {
          await MainActor.run { access.stage == .working ? nil : true }
        }
        #expect(access.stage == nil)
        return try #require(portato.take())
      }

      let first = try await connect()
      #expect(first.id == phone.id && first.name == phone.name && first.hasRelay == (way == .relay))
      #expect(first.addresses == phone.addresses)
      #expect(legatoSecrets.read(first.id)?.token != secrets.read(phone.id)?.token)
      let old = legato.engine(for: first)
      // The dev host shares no engine. A key that it refuses would not get so far.
      #expect(try await old.ping() == .stopped)
      await #expect(throws: HostEngineProblem.engine(.stopped)) { try await old.send("GET", "/v1/models") }
      #expect(try await old.send("GET", "/remote/ping").json.scope.string == "inference")
      await #expect(throws: LinkFailure(problem: .controlOff)) {
        try await legato.client(for: first).openControl()
      }
      let more: JSON = ["app": "legato", "deviceHostId": .string(vault.deviceId)]
      let refused = try await old.send("POST", "/remote/pair/app", more)
      #expect(refused.status == 403 && refused.json.error.type.string == "control_required")
      try host.tell("devices")
      _ = try await wait("the app on the phone") {
        host.said("  app legato on Zoë's iPhone: inference") ? true : nil
      }

      // The next key takes the place of the first one.
      let second = legato.engine(for: try await connect())
      #expect(try await second.ping() == .stopped)
      await #expect(throws: HostEngineProblem.link(.notPaired)) { try await old.ping() }

      // The computer can end the key of Legato alone.
      #expect(try await host.answer("forget apps", "forgot every app") == "forgot every app")
      await #expect(throws: HostEngineProblem.link(.notPaired)) { try await second.ping() }
      #expect(try await vault.engine(for: phone).ping() == .stopped)
      let engine = legato.engine(for: try await connect())
      #expect(try await engine.ping() == .stopped)

      Portato(vault: vault, defaults: MemoryDefaults()).forget(phone)
      _ = try await wait("the end of Legato's key") { () async -> Bool? in
        do {
          _ = try await engine.ping()
          return nil
        } catch {
          return error as? HostEngineProblem == .link(.notPaired) ? true : nil
        }
      }
      #expect(try await host.answer("devices", "paired devices: ") == "paired devices: 0")
      say("the key ended with the phone")
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }

    @Test(.timeLimit(.minutes(1))) func denyAndCancel() async throws {
      let host = try DevHost(home: home, "--port", "18573")
      _ = try await host.line("ready")
      let flow = flow()
      flow.request(address: "127.0.0.1", port: 18573)
      _ = try await host.line("pair request from Zoë's iPhone: pending")
      _ = try await wait("the asking stage") {
        await MainActor.run { if case .asking = flow.stage { true } else { nil } }
      }
      flow.cancel()
      #expect(flow.stage == .idle)
      _ = try await host.line("pair request from Zoë's iPhone: cancelled")
      flow.request(address: "127.0.0.1", port: 18573)
      _ = try await wait("the asking stage") {
        await MainActor.run { if case .asking = flow.stage { true } else { nil } }
      }
      try host.tell("n")
      _ = try await wait("the denial") { await MainActor.run { flow.stage == .failed(.denied) ? true : nil } }
      flow.request(address: "127.0.0.1", port: 18573)
      _ = try await wait("the cool down") { await MainActor.run { flow.stage == .failed(.coolDown) ? true : nil } }
      flow.request(address: "127.0.0.1", port: 18574)
      _ = try await wait("no host") { await MainActor.run { flow.stage == .failed(.unreachable) ? true : nil } }
      say("cancel, deny, cool down and no host")
      try await host.stop()
      try FileManager.default.removeItem(at: home)
    }
  }
#endif
