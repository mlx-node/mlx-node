import Foundation
import Synchronization
import Testing

@testable import LegatoKit
@testable import PortatoKit

/// Portato on this Mac, with a file in a folder of the test. Nothing here reads the real one.
struct LocalPortatoTests {
  private final class Folder {
    let url = FileManager.default.temporaryDirectory.appending(path: "legato-\(UUID().uuidString)")
    var file: URL { url.appending(path: "inference.json") }
    init() throws { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true) }
    deinit { try? FileManager.default.removeItem(at: url) }

    func write(_ change: [String: JSON] = [:], mode: Int = 0o600) throws {
      let whole: [String: JSON] = [
        "version": 1, "pid": .number(Double(getpid())), "url": "http://127.0.0.1:4100", "token": "one", "models": [],
      ]
      try write(raw: JSON.object(whole.merging(change) { $1 }).encodedData(), mode: mode)
    }
    func write(raw: Data, mode: Int = 0o600) throws {
      try raw.write(to: file, options: .atomic)
      try FileManager.default.setAttributes([.posixPermissions: mode], ofItemAtPath: file.path)
    }
    func portato(isOpen: Bool = true) -> LocalPortato { LocalPortato(file: file, isOpen: { isOpen }) }
  }

  // MARK: The file

  @Test func readsWhatPortatoWrote() throws {
    let folder = try Folder()
    #expect(folder.portato().endpoint() == nil)
    try folder.write()
    #expect(folder.portato().endpoint() == LocalPortato.Endpoint(address: "http://127.0.0.1:4100", token: "one"))
    try folder.write(["startModel": "beta-35b", "remote": ["name": "Studio Mac"], "later": [1]])
    let endpoint = try #require(folder.portato().endpoint())
    #expect(endpoint.startModel == "beta-35b" && endpoint.remoteName == "Studio Mac")
    #expect(folder.portato().status == LocalPortato.Status(isReady: true, remoteName: "Studio Mac"))
    // Without its name it is still not the engine of this Mac.
    try folder.write(["remote": ["name": " "]])
    #expect(folder.portato().status.remoteName == "another computer")
    #expect(folder.portato().endpoint()?.appName == "Another computer")
  }

  /// Portato up to 0.0.38 says nothing about the other computer but the paths of its models.
  @Test func aFileWithoutTheOtherComputerStillShowsIt() throws {
    let folder = try Folder()
    try folder.write(["models": [["name": "beta-35b", "path": "/Users/ines/.mlx-node/models/remote/beta-35b"]]])
    #expect(folder.portato().status == LocalPortato.Status(isReady: true))
    try folder.write(["models": [["name": "beta-35b", "path": "/remote/0123abcd/beta-35b"]]])
    #expect(folder.portato().status == LocalPortato.Status(isReady: true, remoteName: "another computer"))
  }

  @Test(arguments: [
    ["version": 2], ["url": "http://127.0.0.1:4100/"], ["url": "http://127.0.0.1"], ["url": "http://127.0.0.1:04100"],
    ["url": "http://127.0.0.1:70000"], ["url": "http://127.0.0.1:0"], ["url": "https://127.0.0.1:4100"],
    ["url": "http://127.0.0.1:4100@example.com:80"], ["url": "http://localhost:4100"], ["url": "http://10.0.0.2:4100"],
    ["token": ""], ["token": "a\nb"], ["token": nil], ["pid": 0], ["pid": -1], ["pid": 99_999_999],
  ] as [[String: JSON]])
  func anOddFileIsNone(_ change: [String: JSON]) throws {
    let folder = try Folder()
    try folder.write(change)
    #expect(folder.portato().endpoint() == nil)
  }

  @Test func onlyAFileOfThisPersonCounts() throws {
    let folder = try Folder()
    for mode in [0o640, 0o604, 0o620] {
      try folder.write(mode: mode)
      #expect(folder.portato().endpoint() == nil)
    }
    try folder.write()
    let link = folder.url.appending(path: "link.json")
    try FileManager.default.createSymbolicLink(at: link, withDestinationURL: folder.file)
    #expect(LocalPortato(file: link, isOpen: { true }).endpoint() == nil)
    // A pipe would make the reader wait for ever.
    let pipe = folder.url.appending(path: "pipe.json")
    #expect(mkfifo(pipe.path, 0o600) == 0)
    #expect(LocalPortato(file: pipe, isOpen: { true }).endpoint() == nil)
    #expect(LocalPortato(file: folder.url, isOpen: { true }).endpoint() == nil)
    try folder.write(raw: Data("{not json".utf8))
    #expect(folder.portato().endpoint() == nil)
  }

  @Test func aProcessThatEndedIsNoEngine() throws {
    let process = Process()
    process.executableURL = URL(filePath: "/usr/bin/true")
    try process.run()
    process.waitUntilExit()
    let folder = try Folder()
    try folder.write(["pid": .number(Double(process.processIdentifier))])
    #expect(folder.portato().endpoint() == nil)
    // Of another person, but alive.
    try folder.write(["pid": 1])
    #expect(folder.portato().endpoint() != nil)
  }

  @Test func theProblemSaysWhatHelps() throws {
    let folder = try Folder()
    let closed = try #require(folder.portato(isOpen: false).problem)
    #expect(closed == .hostAway(name: "Portato") && closed.isPortatoClosed && closed.isOnThisMac)
    let off = try #require(folder.portato().problem)
    #expect(off == .engineOff(name: "this Mac") && !off.isPortatoClosed && off.isOnThisMac)
    #expect(!WritingProblem.hostAway(name: "Studio Mac").isOnThisMac)
    try folder.write()
    #expect(folder.portato(isOpen: false).problem == nil)
  }

  @Test func waitsForTheEngine() async throws {
    let folder = try Folder()
    let portato = folder.portato()
    #expect(await !portato.waitUntilReady(upTo: .milliseconds(20), every: .milliseconds(5)))
    async let ready = portato.waitUntilReady(upTo: .seconds(20), every: .milliseconds(5))
    try folder.write()
    #expect(await ready)
  }

  @Test func tellsEachChange() async throws {
    let folder = try Folder()
    var changes = folder.portato().changes(every: .milliseconds(5)).makeAsyncIterator()
    #expect(await changes.next() == LocalPortato.Status(isReady: false))
    try folder.write()
    #expect(await changes.next() == LocalPortato.Status(isReady: true))
    try folder.write(["remote": ["name": "Studio Mac"]])
    #expect(await changes.next() == LocalPortato.Status(isReady: true, remoteName: "Studio Mac"))
  }

  // MARK: Requests

  /// Engines by their address. Each one takes one token.
  private final class Engines: Sendable {
    struct Engine: Sendable {
      var token: String
      var reply = Recorded(body: "{}")
    }
    let engines: Mutex<[String: Engine]>
    let asked = Mutex<[String]>([])
    /// Runs at the first request, when Portato starts its engine again.
    let first: Mutex<(@Sendable () -> Void)?>
    init(_ engines: [String: Engine], first: (@Sendable () -> Void)? = nil) {
      self.engines = Mutex(engines)
      self.first = Mutex(first)
    }

    struct Way: ModelTransport {
      var address: String
      var all: Engines
      func send(_ request: ModelRequest) async throws -> ModelReply {
        all.asked.withLock { $0.append("\(address) \(request.headers["x-api-key"] ?? "")") }
        let first = all.first.withLock { first in
          defer { first = nil }
          return first
        }
        first?()
        guard let engine = all.engines.withLock({ $0[address] }) else { throw WritingProblem.offline }
        let isKnown = request.headers["x-api-key"] == engine.token
        let refused = Recorded(status: 401, body: #"{"error":{"type":"authentication_error"}}"#)
        return try await FakeTransport([isKnown ? engine.reply : refused]).send(request)
      }
    }
  }
  private let request = ModelRequest(path: "/v1/messages", body: [:], limit: .seconds(5))
  private let old = "http://127.0.0.1:4100"
  private let new = "http://127.0.0.1:4200"

  private func transport(_ folder: Folder, _ engines: Engines, isOpen: Bool = true) -> LocalTransport {
    LocalTransport(portato: folder.portato(isOpen: isOpen), web: { Engines.Way(address: $0, all: engines) })
  }

  /// The old address answers nobody, or another program there knows no token.
  @Test(arguments: [true, false])
  func anEngineThatStartsAgainGetsTheRequestToo(_ isRefused: Bool) async throws {
    let folder = try Folder()
    try folder.write()
    let write: @Sendable () -> Void = { [file = folder.file] in
      let next: JSON = [
        "version": 1, "pid": .number(Double(getpid())), "url": "http://127.0.0.1:4200", "token": "two", "models": [],
      ]
      try? next.encodedData().write(to: file)
      try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }
    var known = [new: Engines.Engine(token: "two", reply: Recorded(body: #"{"ok":true}"#))]
    if !isRefused { known[old] = Engines.Engine(token: "other") }
    let engines = Engines(known, first: write)
    let reply = try await transport(folder, engines).send(request)
    #expect(try await reply.json().ok.bool == true)
    #expect(engines.asked.withLock { $0 } == ["\(old) one", "\(new) two"])
  }

  /// The person saw "this Mac", and Portato changes to the engine of another computer before the text goes out.
  @Test func aTextStaysWithTheComputerOfItsStart() async throws {
    let folder = try Folder()
    try folder.write()
    let engines = Engines([old: Engines.Engine(token: "one")])
    let transport = transport(folder, engines)
    let way = transport.way(to: nil)
    _ = try await way.send(request)
    try folder.write(["remote": ["name": "Studio Mac"]])
    await #expect(throws: WritingProblem.other("Portato changed to another computer. Try again.")) {
      _ = try await way.send(request)
    }
    #expect(engines.asked.withLock { $0.count } == 1)
    _ = try await transport.way(to: "Studio Mac").send(request)
    #expect(engines.asked.withLock { $0.count } == 2)
  }

  @Test func afterASecondFailureItStops() async throws {
    let folder = try Folder()
    try folder.write()
    for (isOpen, wanted) in [(true, WritingProblem.engineOff(name: "this Mac")), (false, .hostAway(name: "Portato"))] {
      let engines = Engines([:])
      await #expect(throws: wanted) { _ = try await transport(folder, engines, isOpen: isOpen).send(request) }
      #expect(engines.asked.withLock { $0.count } == 2)
    }
  }

  @Test(arguments: [
    (502, #"{"error":{"type":"api_error"}}"#, WritingProblem.hostAway(name: "Studio Mac")),
    (503, #"{"error":{"type":"engine_unavailable","engine":"stopped"}}"#, .engineOff(name: "Studio Mac")),
    (503, #"{"error":{"type":"engine_unavailable","engine":"starting"}}"#, .engineStarting(name: "Studio Mac")),
    (403, #"{"error":{"type":"sharing_disabled"}}"#, .sharingOff(name: "Studio Mac")),
    (401, #"{"error":{"type":"unauthorized"}}"#,
      .other("Studio Mac does not know this Mac any more. Pair them again in Portato.")),
  ])
  func theOtherComputerHasItsName(_ status: Int, _ body: String, _ wanted: WritingProblem) async throws {
    let folder = try Folder()
    try folder.write(["remote": ["name": "Studio Mac"]])
    let engines = Engines([old: Engines.Engine(token: "one", reply: Recorded(status: status, body: body))])
    await #expect(throws: wanted) { _ = try await transport(folder, engines).send(request) }
    #expect(engines.asked.withLock { $0.count } == 1)
  }

  @Test func anErrorOfTheEngineIsAnAnswer() async throws {
    let folder = try Folder()
    try folder.write()
    let busy = Recorded(status: 503, body: #"{"error":{"type":"overloaded_error"}}"#)
    let reply = try await transport(folder, Engines([old: Engines.Engine(token: "one", reply: busy)])).send(request)
    #expect(reply.status == 503)
    #expect(try await reply.json().error.type.string == "overloaded_error")
  }

  // MARK: The engine

  private let list = Recorded(
    body: #"{"data":[{"id":"alpha-8b-Q4","base":"Alpha 8B"},{"id":"beta-35b-Q4","base":"Beta 35B"}]}"#)
  private let good = Recorded.events([
    #"{"type":"content_block_delta","delta":{"type":"text_delta","text":"OK"}}"#, #"{"type":"message_stop"}"#,
  ])
  private func health(_ resident: String, last: String) -> Recorded {
    Recorded(body: #"{"status":"ok","models":{"resident":[\#(resident)]},"lastLoad":\#(last)}"#)
  }

  /// There is no history of the loads here, so the file names the model of a new engine.
  @Test(arguments: [("beta-35b-Q4", "beta-35b-Q4"), ("gone", "legato"), (nil, "legato")] as [(String?, String)])
  func aNewEngineStartsWithTheModelOfPortato(_ start: String?, _ wanted: String) async {
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health("", last: "null"), "/v1/messages": good,
    ])
    let model = PortatoModel(
      hostId: LocalPortato.hostId, hostName: "Portato", choice: ModelChoice(), transport: transport,
      engine: PortatoEngine(start: { start }))
    let prompt = Prompt(task: .check, system: "", user: "", outputTokens: 10)
    #expect(await model.answer(prompt).all().values == ["OK"])
    #expect(transport.requests.last?.body?.model.string == wanted)
    #expect(!transport.requests.contains { $0.path.hasPrefix("/remote") })
  }

  @MainActor @Test func theMacRunsWithoutAPairing() async throws {
    let folder = try Folder()
    let settings = SettingsStore(file: nil)
    settings.settings.provider = .portato
    let engine = LiveWritingEngine(
      settings: settings, keys: .memory(), vault: HostVault(defaults: NoDefaults(), secrets: MemorySecretStore()),
      localPortato: folder.portato(isOpen: false), spelling: NoSpelling(), web: { _ in FakeTransport() })
    #expect(engine.problem == .hostAway(name: "Portato"))
    try folder.write()
    #expect(engine.problem == nil)
    #expect(engine.source(of: nil) == AnswerSource(provider: .portato))
    settings.settings.hostId = LocalPortato.hostId
    try folder.write(["remote": ["name": "Studio Mac"]])
    #expect(
      engine.source(of: nil) == AnswerSource(provider: .portato, computer: "Studio Mac", isByWayOfThisMac: true))
    settings.settings.hostId = "0123456789abcdef0123456789abcdef"
    #expect(engine.problem == .notSetUp && engine.source(of: nil) == nil)
  }
}
