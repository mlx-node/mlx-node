#if os(macOS)
  import Foundation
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
    private let vault = HostVault(defaults: MemoryDefaults(), secrets: MemorySecretStore())

    private func flow() -> PairingFlow { PairingFlow(vault: vault, deviceName: "Zoë's iPhone") }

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

      try host.tell("inference")
      try await link(session, "control off") { if case .offline(.controlOff, _?) = $0 { true } else { false } }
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
