import Foundation
import Synchronization
import Testing

@testable import PortatoKit

private let route = RelayRoute(url: "https://portato-relay.example.workers.dev", accessKey: "relay-access-key")
private let otherRoute = RelayRoute(
  url: "https://portato-other.example.workers.dev", accessKey: String(repeating: "k", count: 43))
private let studio = String(repeating: "a1", count: 16), workshop = String(repeating: "b2", count: 16)
/// The device ids of the two apps.
private let legatoId = String(repeating: "c3", count: 16)

private func host(_ id: String, _ name: String = "Studio Mac", relay: Bool = false) -> SavedHost {
  SavedHost(
    id: id, name: name, addresses: ["10.0.0.2"], port: 8443, fingerprint: "AB", identityPublicKeyPem: "pem",
    deviceKind: "mac", hasRelay: relay, pairedAt: .distantPast)
}

/// The Keychain, when it takes no new item.
private final class FullItems: AppItemStore {
  let kept = MemoryAppItems()
  let isFull = Mutex(true)
  var request: AppRequest? { kept.request }
  var grant: AppGrant? { kept.grant }
  func write(_ request: AppRequest) -> Bool { !isFull.withLock { $0 } && kept.write(request) }
  func write(_ grant: AppGrant) -> Bool { !isFull.withLock { $0 } && kept.write(grant) }
  func removeRequest() { kept.removeRequest() }
  func removeGrant() { kept.removeGrant() }
}

private final class FullSecrets: SecretStore {
  let kept = MemorySecretStore()
  let isFull = Mutex(false)
  func read(_ hostId: String) -> HostSecrets? { kept.read(hostId) }
  func write(_ value: HostSecrets, for hostId: String) -> Bool {
    !isFull.withLock { $0 } && kept.write(value, for: hostId)
  }
  func update(_ value: HostSecrets, for hostId: String) -> Bool { kept.update(value, for: hostId) }
  func remove(_ hostId: String) { kept.remove(hostId) }
  func removeAll() { kept.removeAll() }
}

/// Portato's side: the question, the new key, and the grant.
@MainActor @Suite struct LegatoAccessTests {
  /// The computers, and the clock.
  private final class World: Sendable {
    struct Line: Sendable {
      var pipe: FakePipe
      var host: String
    }
    struct State {
      var lines: [Line] = []
      var failure: LinkFailure?
      var now = Date(timeIntervalSince1970: 1_800_000_000)
      var opened = 0
      var canOpen = true
    }
    let state = Mutex(State())
    let clock = ManualClock()
    var lines: [Line] { state.withLock { $0.lines } }
    var now: Date { state.withLock { $0.now } }
    var opened: Int { state.withLock { $0.opened } }

    func engine(_ host: SavedHost, _ key: LegatoAccess.Key?) -> HostEngine {
      HostEngine(
        source: HostEngine.Source(
          open: { () async throws(LinkFailure) in
            let pipe = FakePipe()
            let failure = self.state.withLock { state -> LinkFailure? in
              if state.failure == nil { state.lines.append(Line(pipe: pipe, host: host.id)) }
              return state.failure
            }
            if let failure { throw failure }
            return (pipe, "10.0.0.2:8443")
          },
          headers: {
            [
              ("Authorization", "Bearer \(key?.secrets.token ?? "own-token")"),
              ("x-portato-device-host-id", key?.deviceId ?? "portato"),
            ]
          }), clock: clock)
    }

    func line(_ index: Int, asked text: String, _ location: SourceLocation = #_sourceLocation) async throws -> Line {
      try await eventually("request \(text) on connection \(index)", location) {
        self.lines.count > index && self.lines[index].pipe.sent.contains(text)
      }
      return lines[index]
    }
  }

  private let world = World()
  private let items = MemoryAppItems()
  private let secrets = MemorySecretStore()
  private let vault: HostVault

  init() {
    vault = HostVault(defaults: MemoryDefaults(), secrets: secrets, systemName: "Phone")
    #expect(vault.save(host(studio), secrets: HostSecrets(token: "own-token", relay: route)))
  }

  private func access(_ items: (any AppItemStore)? = nil) -> LegatoAccess {
    let world = world
    return LegatoAccess(vault: vault, items: items ?? self.items, now: { world.now }) { world.engine($0, $1) }
  }

  private func leave(_ id: String = "one", age: TimeInterval = 5, app: String = "legato") {
    _ = items.write(AppRequest(id: id, app: app, deviceId: legatoId, date: world.now.addingTimeInterval(-age)))
  }

  private func reply(_ changes: [String: JSON?] = [:]) -> String {
    var fields: [String: JSON] = [
      "deviceId": "record", "deviceToken": "legato-token", "scope": "inference", "hostId": .string(studio),
      "name": "Studio Mac", "deviceKind": "mac",
    ]
    for (name, value) in changes { fields[name] = value }
    return http(200, .object(fields))
  }

  private func http(_ status: Int, _ body: JSON) -> String {
    let text = String(decoding: body.encodedData(), as: UTF8.self)
    return "HTTP/1.1 \(status) X\r\nContent-Length: \(text.utf8.count)\r\n\r\n\(text)"
  }

  private func refused(_ status: Int, _ type: String) -> String { http(status, ["error": ["type": .string(type)]]) }

  private func allow(_ access: LegatoAccess) {
    let world = world
    access.allow {
      world.state.withLock { state in
        state.opened += 1
        return state.canOpen
      }
    }
  }

  private func reach(
    _ access: LegatoAccess, _ stage: LegatoAccess.Stage?, _ location: SourceLocation = #_sourceLocation
  ) async throws {
    try await eventually("\(String(describing: stage)), not \(String(describing: access.stage))", location) {
      await MainActor.run { access.stage == stage }
    }
  }

  // MARK: The request

  @Test(arguments: [(600, true), (0, true), (-60, true), (601, false), (-61, false)])
  func onlyAFreshRequestIsAQuestion(_ age: TimeInterval, _ isFresh: Bool) {
    leave(age: age)
    let access = access()
    access.look(open: nil)
    #expect(access.stage == (isFresh ? .asking : nil) && (items.request != nil) == isFresh)
  }

  @Test func aRequestOfAnotherAppIsNoQuestion() {
    leave(app: "other")
    let access = access()
    access.look(open: nil)
    #expect(access.stage == nil && items.request == nil)
  }

  @Test func nothingShowsWithoutARequest() {
    let access = access()
    access.look(open: studio)
    allow(access)
    access.decline()
    #expect(access.stage == nil && world.lines.isEmpty)
  }

  @Test func aRequestWaitsForThePairing() {
    vault.forget(studio)
    leave()
    let access = access()
    access.look(open: nil)
    #expect(access.stage == nil && items.request != nil)
    #expect(vault.save(host(workshop), secrets: HostSecrets(token: "t", relay: nil)))
    access.look(open: workshop)
    #expect(access.stage == .asking && access.host?.id == workshop)
  }

  @Test func theOpenComputerIsPickedFirst() {
    #expect(vault.save(host(workshop, "Workshop Spark"), secrets: HostSecrets(token: "t", relay: nil)))
    leave()
    let access = access()
    access.look(open: workshop)
    #expect(access.host?.id == workshop && access.hosts.count == 2)
    access.pick(vault.hosts[0])
    // A second look keeps what the person picked.
    access.look(open: workshop)
    #expect(access.host?.id == studio && access.stage == .asking)
  }

  // MARK: Allow

  @Test func legatoGetsAKeyOfItsOwn() async throws {
    leave()
    let access = access()
    access.look(open: studio)
    allow(access)
    #expect(access.stage == .working)
    let line = try await world.line(0, asked: "\r\n\r\n{")
    #expect(line.host == studio && line.pipe.sent.hasPrefix("POST /remote/pair/app HTTP/1.1\r\n"))
    #expect(line.pipe.sent.contains("Authorization: Bearer own-token\r\n"))
    let body = try JSON(data: Data(line.pipe.sent.components(separatedBy: "\r\n\r\n")[1].utf8))
    #expect(body == ["app": "legato", "deviceHostId": .string(legatoId)])
    line.pipe.say(reply(["name": "Studio", "deviceKind": "rtx-spark"]))
    try await reach(access, nil)
    let grant = try #require(items.grant)
    var expected = host(studio, "Studio", relay: true)
    (expected.deviceKind, expected.pairedAt) = ("rtx-spark", world.now)
    #expect(grant == AppGrant(id: "one", host: expected, secrets: HostSecrets(token: "legato-token", relay: route)))
    #expect(items.request == nil && world.opened == 1)
    // Nothing of Portato changed, and no key was ended.
    #expect(vault.hosts == [host(studio)] && secrets.read(studio)?.token == "own-token" && world.lines.count == 1)
    try await eventually("a closed connection") { line.pipe.isClosed }
  }

  @Test(arguments: [
    (nil, route), (JSON.null, nil),
    (JSON.object(["url": .string(otherRoute.url), "accessKey": .string(otherRoute.accessKey)]), otherRoute),
    (JSON.object(["url": "http://not.a.relay"]), route),
  ] as [(JSON?, RelayRoute?)])
  func theRelayOfTheAnswer(_ field: JSON?, _ expected: RelayRoute?) async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(reply(["relay": field]))
    try await reach(access, nil)
    #expect(items.grant?.secrets.relay == expected && items.grant?.host.hasRelay == (expected != nil))
  }

  @Test func theWayThatWorkedGoesAlong() async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    let line = try await world.line(0, asked: "/remote/pair/app")
    vault.learned(.reached(addresses: ["10.0.0.9", "10.0.0.2"], port: 9443), about: studio, with: "own-token")
    line.pipe.say(reply())
    try await reach(access, nil)
    #expect(items.grant?.host.addresses == ["10.0.0.9", "10.0.0.2"] && items.grant?.host.port == 9443)
  }

  @Test func twoTapsAreOneRequest() async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(reply())
    try await reach(access, nil)
    allow(access)
    #expect(world.lines.count == 1 && world.opened == 1)
  }

  @Test func theLastPageComesWhenLegatoDoesNotOpen() async throws {
    leave()
    world.state.withLock { $0.canOpen = false }
    let access = access()
    access.look(open: nil)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(reply())
    try await reach(access, .given)
    access.look(open: nil)
    allow(access)
    #expect(access.stage == .given && items.grant != nil)
    // Legato asks again, for example for another computer.
    leave("two")
    access.look(open: nil)
    #expect(access.stage == .asking)
    access.decline()
    #expect(access.stage == nil && items.request == nil && items.grant?.id == "one")
  }

  // MARK: Problems

  @Test(arguments: [
    (401, "unauthorized", .notPaired), (403, "sharing_disabled", .sharingOff), (403, "control_required", .refused),
    (403, "mobile_only", .refused), (400, "unknown_app", .outdated), (400, "invalid_request", .refused),
    (404, "not_found", .outdated), (405, "method_not_allowed", .outdated), (413, "payload_too_large", .refused),
    (408, "invalid_request", .refused),
    (500, "internal_error", .refused), (503, "engine_unavailable", .refused),
  ] as [(Int, String, LegatoAccess.Problem)])
  func whatTheHostRefuses(_ status: Int, _ type: String, _ problem: LegatoAccess.Problem) async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(refused(status, type))
    try await reach(access, .failed(problem))
    #expect(items.grant == nil && items.request != nil && world.opened == 0 && world.lines.count == 1)
  }

  @Test(arguments: [
    (.unreachable, .noAnswer), (.hostOffline, .noAnswer), (.identityChanged, .notPaired), (.notPaired, .notPaired),
  ] as [(LinkProblem, LegatoAccess.Problem)])
  func noWayToTheHost(_ link: LinkProblem, _ problem: LegatoAccess.Problem) async throws {
    leave()
    world.state.withLock { $0.failure = LinkFailure(problem: link) }
    let access = access()
    access.look(open: nil)
    allow(access)
    try await reach(access, .failed(problem))
    world.state.withLock { $0.failure = nil }
    // The same button tries again.
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(reply())
    try await reach(access, nil)
    #expect(items.grant?.id == "one")
  }

  @Test func noAnswerInTime() async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    _ = try await world.line(0, asked: "/remote/pair/app")
    try await world.clock.pass(.seconds(30))
    try await reach(access, .failed(.noAnswer))
    allow(access)
    try await world.line(1, asked: "/remote/pair/app").pipe.say(nil)
    try await reach(access, .failed(.noAnswer))
  }

  /// The answer has a key, but not the one that Legato may have. The key ends on the host.
  @Test(arguments: [
    ["hostId": .string(workshop)], ["hostId": nil], ["scope": "control"], ["scope": nil],
  ] as [[String: JSON?]])
  func anAnswerThatIsNotTheRightOne(_ changes: [String: JSON?]) async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(reply(changes))
    try await reach(access, .failed(.refused))
    #expect(items.grant == nil && items.request != nil && world.opened == 0)
    #expect(try await world.line(1, asked: "DELETE").pipe.sent.contains("Bearer legato-token\r\n"))
  }

  @Test(arguments: [nil, "", "two words", 7] as [JSON?])
  func aTokenThatNobodyCanUse(_ token: JSON?) async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(reply(["deviceToken": token]))
    try await reach(access, .failed(.refused))
    #expect(items.grant == nil && world.lines.count == 1)
  }

  @Test func aKeyThatCannotBeStoredEnds() async throws {
    let items = FullItems()
    _ = items.kept.write(AppRequest(id: "one", deviceId: legatoId, date: world.now))
    let access = access(items)
    access.look(open: nil)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(reply())
    try await reach(access, .failed(.notStored))
    let end = try await world.line(1, asked: "\r\n\r\n")
    #expect(end.host == studio && end.pipe.sent.hasPrefix("DELETE /remote/pair HTTP/1.1\r\n"))
    #expect(end.pipe.sent.contains("Bearer legato-token\r\n") && !end.pipe.sent.contains("own-token"))
    #expect(end.pipe.sent.contains("x-portato-device-host-id: \(legatoId)\r\n"))
    #expect(items.grant == nil && items.request != nil && world.opened == 0)

    items.isFull.withLock { $0 = false }
    allow(access)
    try await world.line(2, asked: "/remote/pair/app").pipe.say(reply(["deviceToken": "next-token"]))
    try await reach(access, nil)
    #expect(items.grant?.secrets.token == "next-token" && world.lines.count == 3)
  }

  @Test func aProblemBelongsToOneComputer() async throws {
    #expect(vault.save(host(workshop, "Workshop Spark"), secrets: HostSecrets(token: "t", relay: nil)))
    leave()
    let access = access()
    access.look(open: studio)
    allow(access)
    // The rows are off now.
    access.pick(vault.hosts[1])
    #expect(access.host?.id == studio && access.stage == .working)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(refused(404, "not_found"))
    try await reach(access, .failed(.outdated))
    // The person looks at the computer and comes back.
    access.look(open: studio)
    #expect(access.stage == .failed(.outdated))
    access.pick(vault.hosts[1])
    #expect(access.stage == .asking && access.host?.id == workshop)
    allow(access)
    #expect(try await world.line(1, asked: "/remote/pair/app").host == workshop)
  }

  // MARK: Two looks

  @Test func aSecondLookDuringTheWorkChangesNothing() async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    let line = try await world.line(0, asked: "/remote/pair/app")
    access.look(open: nil)
    #expect(access.stage == .working)
    line.pipe.say(reply())
    try await reach(access, nil)
    #expect(items.grant?.id == "one" && world.lines.count == 1)
  }

  /// Legato takes only the answer to its last request.
  /// The answer can come before the app looks for the newer request.
  @Test(arguments: [true, false]) func aNewerRequestGetsTheKeyThatIsOnItsWay(_ looks: Bool) async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    let line = try await world.line(0, asked: "/remote/pair/app")
    leave("two")
    if looks { access.look(open: nil) }
    #expect(access.stage == .working)
    line.pipe.say(reply())
    try await reach(access, nil)
    #expect(items.grant?.id == "two" && items.request == nil)
  }

  @Test func aNewerRequestTakesThePlaceOfTheOld() async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    try await world.line(0, asked: "/remote/pair/app").pipe.say(refused(403, "sharing_disabled"))
    try await reach(access, .failed(.sharingOff))
    leave("two")
    access.look(open: nil)
    #expect(access.stage == .asking)
    allow(access)
    try await world.line(1, asked: "/remote/pair/app").pipe.say(reply())
    try await reach(access, nil)
    #expect(items.grant?.id == "two")
  }

  @Test func aRequestThatIsGoneClosesTheQuestion() {
    leave()
    let access = access()
    access.look(open: nil)
    items.removeRequest()
    access.look(open: nil)
    #expect(access.stage == nil)
    leave("two")
    access.look(open: nil)
    world.state.withLock { $0.now += 700 }
    access.look(open: nil)
    #expect(access.stage == nil && items.request == nil)
  }

  // MARK: Not now

  @Test func notNowEndsTheRequest() {
    leave()
    let access = access()
    access.look(open: nil)
    access.decline()
    access.look(open: nil)
    #expect(access.stage == nil && items.request == nil && items.grant == nil && world.lines.isEmpty)
  }

  @Test func notNowDuringTheWorkEndsTheKeyThatComes() async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    let first = try await world.line(0, asked: "/remote/pair/app")
    access.decline()
    #expect(access.stage == nil && items.request == nil)
    // The late answer does not touch the next question.
    leave("two")
    access.look(open: nil)
    first.pipe.say(reply())
    #expect(try await world.line(1, asked: "DELETE /remote/pair ").pipe.sent.contains("Bearer legato-token\r\n"))
    #expect(access.stage == .asking && items.request?.id == "two" && items.grant == nil && world.opened == 0)
    allow(access)
    try await world.line(2, asked: "/remote/pair/app").pipe.say(reply(["deviceToken": "next-token"]))
    try await reach(access, nil)
    #expect(items.grant?.id == "two" && items.grant?.secrets.token == "next-token")
  }

  @Test func aRequestTakenBackDuringTheWorkEndsTheKeyThatComes() async throws {
    leave()
    let access = access()
    access.look(open: nil)
    allow(access)
    let line = try await world.line(0, asked: "/remote/pair/app")
    items.removeRequest()
    line.pipe.say(reply())
    #expect(try await world.line(1, asked: "DELETE /remote/pair ").pipe.sent.contains("Bearer legato-token\r\n"))
    try await reach(access, nil)
    #expect(items.grant == nil && world.opened == 0)
  }

  // MARK: A computer that is forgotten meanwhile

  @Test func aForgottenComputerGivesNothing() async throws {
    #expect(vault.save(host(workshop, "Workshop Spark"), secrets: HostSecrets(token: "t", relay: nil)))
    leave()
    let access = access()
    access.look(open: studio)
    allow(access)
    let line = try await world.line(0, asked: "/remote/pair/app")
    vault.forget(studio)
    line.pipe.say(reply())
    try await reach(access, .asking)
    #expect(items.grant == nil && access.host?.id == workshop)
    #expect(try await world.line(1, asked: "DELETE").pipe.sent.contains("Bearer legato-token\r\n"))
  }

  @Test func withoutAComputerTheQuestionWaitsAgain() async throws {
    leave()
    let access = access()
    access.look(open: studio)
    allow(access)
    let line = try await world.line(0, asked: "/remote/pair/app")
    vault.forget(studio)
    line.pipe.say(refused(401, "unauthorized"))
    try await reach(access, nil)
    #expect(items.request != nil && items.grant == nil)
    #expect(vault.save(host(workshop), secrets: HostSecrets(token: "t", relay: nil)))
    access.look(open: workshop)
    #expect(access.stage == .asking)
  }

  @Test func theWayOfTheNewKey() async throws {
    let client = vault.client(
      for: vault.hosts[0], with: HostSecrets(token: "legato-token", relay: otherRoute), deviceId: legatoId)
    let credentials = try #require(client.credentials)
    let headers = await credentials.headers
    #expect(headers.contains { $0 == ("Authorization", "Bearer legato-token") })
    #expect(headers.contains { $0 == ("x-portato-device-host-id", legatoId) })
    let target = await client.dialer.target
    #expect(target.id == studio && target.addresses == ["10.0.0.2"] && target.relay == otherRoute)
    let ping = HostPing(["ok": true, "hostId": .string(studio), "name": "New", "scope": "inference"])
    await client.dialer.learned(try #require(ping))
    #expect(vault.hosts == [host(studio)] && secrets.read(studio)?.token == "own-token")
  }
}

/// Legato's side: the request, and what it takes.
@MainActor @Suite struct PortatoAccessTests {
  private let items = MemoryAppItems()
  private let defaults = MemoryDefaults(), shared = MemoryDefaults()
  private let secrets = FullSecrets()

  private func vault(isReadOnly: Bool = false) -> HostVault {
    HostVault(defaults: shared, secrets: secrets, systemName: "Phone (Legato)", isReadOnly: isReadOnly)
  }
  private func access(_ vault: HostVault, items: (any AppItemStore)? = nil) -> PortatoAccess {
    PortatoAccess(vault: vault, defaults: defaults, items: items ?? self.items)
  }
  private func grant(_ id: String, token: String = "legato-token") -> AppGrant {
    AppGrant(id: id, host: host(studio, relay: true), secrets: HostSecrets(token: token, relay: route))
  }

  @Test func eachRequestIsNew() throws {
    let vault = vault(), access = access(vault)
    #expect(access.ask())
    let first = try #require(items.request)
    #expect(first.app == "legato" && first.deviceId == vault.deviceId && HostProof.isHostId(first.id))
    #expect(first.isFresh(at: .now) && first.id != first.deviceId)
    #expect(access.ask() && items.request?.id != first.id)
    // The answer to the first one comes too late.
    _ = items.write(grant(first.id))
    #expect(access.take() == nil && items.grant == nil && vault.hosts.isEmpty)
  }

  @Test func theGrantGoesIntoTheVaultOnce() throws {
    let before = vault()
    #expect(access(before).ask())
    let answer = grant(try #require(items.request).id)
    #expect(items.write(answer))
    // iOS ended the app meanwhile.
    let vault = vault(), access = access(vault)
    #expect(access.take() == answer.host)
    #expect(vault.hosts == [answer.host] && secrets.read(studio) == answer.secrets && items.grant == nil)
    #expect(access.take() == nil)
    #expect(items.write(grant(answer.id, token: "again")))
    #expect(access.take() == nil && items.grant == nil && secrets.read(studio)?.token == "legato-token")
  }

  @Test func aGrantWithoutARequestIsDeleted() {
    // An earlier install asked, and its defaults went away with it.
    #expect(items.write(grant("old")))
    let vault = vault()
    #expect(access(vault).take() == nil)
    #expect(items.grant == nil && vault.hosts.isEmpty && secrets.read(studio) == nil)
  }

  @Test func aGrantThatTheVaultCannotStoreStays() throws {
    let vault = vault(), access = access(vault)
    #expect(access.ask())
    #expect(items.write(grant(try #require(items.request).id)))
    secrets.isFull.withLock { $0 = true }
    #expect(access.take() == nil && items.grant != nil && vault.hosts.isEmpty)
    secrets.isFull.withLock { $0 = false }
    #expect(access.take()?.id == studio && items.grant == nil)
  }

  @Test func anExtensionAsksAndTakesNothing() throws {
    #expect(access(vault()).ask())
    let asked = try #require(items.request)
    #expect(items.write(grant(asked.id)))
    let reader = vault(isReadOnly: true), access = access(reader)
    #expect(access.take() == nil && !access.ask())
    access.withdraw()
    #expect(items.request == asked && items.grant?.id == asked.id && reader.hosts.isEmpty)
    #expect(self.access(vault()).take()?.id == studio)
    #expect(items.write(grant("another")))
    #expect(access.take() == nil && items.grant?.id == "another")
  }

  @Test func aRequestThatIsNotStoredIsNone() throws {
    let access = access(vault())
    #expect(access.ask())
    let asked = try #require(items.request)
    #expect(!self.access(vault(), items: FullItems()).ask())
    // The older request still counts.
    #expect(items.write(grant(asked.id)))
    #expect(access.take()?.id == studio)
  }

  @Test func aPairingByHandEndsTheRequest() throws {
    let vault = vault(), access = access(vault)
    #expect(access.ask())
    let id = try #require(items.request).id
    #expect(vault.save(host(studio), secrets: HostSecrets(token: "by-hand", relay: nil)))
    access.withdraw()
    #expect(items.request == nil && items.write(grant(id)))
    #expect(access.take() == nil && items.grant == nil && secrets.read(studio)?.token == "by-hand")
  }
}
