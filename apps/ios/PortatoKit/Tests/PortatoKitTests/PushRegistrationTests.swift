import Foundation
import Synchronization
import Testing

@testable import PortatoKit
@testable import PortatoPush

private final class MemoryPushKeys: PushKeyStore {
  private let keys = Mutex<[String: Data]>([:])
  func all() -> [PushKey] { keys.withLock { $0.map { PushKey(host: $0.key, bytes: $0.value) } } }
  func write(_ key: PushKey) -> Bool {
    keys.withLock { $0[key.host] = key.bytes }
    return true
  }
  func remove(host: String) { keys.withLock { $0[host] = nil } }
  subscript(_ host: String) -> Data? { keys.withLock { $0[host] } }
}

private final class FakeService: PushService {
  struct State {
    var isDown = false
    var made: [(address: String, token: String, environment: PushEnvironment)] = []
    var ended: [String] = []
    var asked = 0
  }
  let state = Mutex(State())
  var made: [String] { state.withLock { $0.made.map(\.address) } }
  var ended: [String] { state.withLock { $0.ended } }
  var asked: Int { state.withLock { $0.asked } }
  func set(down: Bool) { state.withLock { $0.isDown = down } }

  func register(token: String, environment: PushEnvironment) async -> String? {
    state.withLock { state in
      state.asked += 1
      guard !state.isDown else { return nil }
      let address = "p1.\(state.made.count + 1)"
      state.made.append((address, token, environment))
      return address
    }
  }
  func end(_ address: String) async -> Bool {
    state.withLock { state in
      if !state.isDown { state.ended.append(address) }
      return !state.isDown
    }
  }
}

@MainActor private final class FakeSystem: PushSystem {
  var now = PushPermission.notAsked
  var answer = PushPermission.allowed
  var token: Data? = Data([0xab, 0x01])
  var asked = 0
  weak var push: PushRegistration?

  func permission() async -> PushPermission { now }
  func ask() async -> PushPermission {
    asked += 1
    if now == .notAsked { now = answer }
    return now
  }
  func requestToken() { if let token { push?.take(token: token) } }
}

/// One paired computer. It answers to a ping as `GET /remote/ping` does.
@MainActor private final class FakeComputer: PushComputer {
  let id: String
  weak var push: PushRegistration?
  var isAway = false
  var isTooOld = false
  var hasNoKeychain = false
  /// Its Portato has Personal.
  var tells = false
  var registration: JSON?
  var puts: [JSON] = []
  var ends = 0

  init(_ id: String) { self.id = id }

  var ping: HostPing {
    var json: [String: JSON] = ["ok": true, "hostId": .string(id), "name": "Mac", "scope": "control"]
    if !isTooOld { json["push"] = .bool(registration != nil) }
    if tells { json["tells"] = true }
    guard let ping = HostPing(.object(json)) else { preconditionFailure("not a ping") }
    return ping
  }
  func refresh() async { if !isAway { push?.heard(ping, from: id) } }
  func setPush(_ new: JSON) async -> PushAnswer {
    guard !isAway else { return .notTaken }
    guard !hasNoKeychain else { return .noKeychain }
    registration = new
    puts.append(new)
    return .taken
  }
  func endPush() async -> Bool {
    guard !isAway else { return false }
    registration = nil
    ends += 1
    return true
  }
}

@MainActor private final class World {
  let defaults = MemoryDefaults()
  var keys = MemoryPushKeys()
  let service = FakeService()
  let system = FakeSystem()
  var hosts: [SavedHost]
  let computers: [String: FakeComputer]
  var now = Date(timeIntervalSince1970: 1_800_000_000)
  private(set) var push: PushRegistration!

  init(_ ids: String...) {
    hosts = ids.map { World.host($0) }
    computers = Dictionary(uniqueKeysWithValues: ids.map { ($0, FakeComputer($0)) })
    restart()
  }

  static func host(_ id: String, pairedAt: Double = 1) -> SavedHost {
    SavedHost(
      id: id, name: "Mac", addresses: [], port: 1, fingerprint: "", identityPublicKeyPem: "", deviceKind: nil,
      hasRelay: false, pairedAt: Date(timeIntervalSince1970: pairedAt))
  }

  subscript(_ id: String) -> FakeComputer { computers[id]! }

  /// A new start of the app.
  func restart() {
    push = PushRegistration(
      defaults: defaults, keys: keys, service: service, system: system, environment: .sandbox,
      hosts: { [unowned self] in hosts }, computer: { [unowned self] in self[$0.id] }, now: { [unowned self] in now })
    system.push = push
    computers.values.forEach { $0.push = push }
  }

  /// Both switches on, and every computer that answers has its registration.
  func turnOn() async {
    await push.begin()
    push.needsPerson = true
    push.finished = true
    await rest()
  }

  func forget(_ id: String) {
    hosts.removeAll { $0.id == id }
    push.forget(id)
  }

  /// Until no task of the fakes has more to do.
  func rest() async { for _ in 0..<300 { await Task.yield() } }
}

@MainActor @Suite struct PushRegistrationTests {
  @Test func nothingHappensUntilThePersonTurnsItOn() async {
    let world = World("a")
    await world.push.begin()
    await world["a"].refresh()
    await world.rest()
    #expect(world.service.asked == 0 && world["a"].puts.isEmpty && world.system.asked == 0)
    #expect(!world.push.needsPerson && !world.push.finished && world.keys.all().isEmpty)
  }

  @Test func eachComputerGetsItsOwnAddressAndKey() async throws {
    let world = World("a", "b")
    await world.push.begin()
    world.push.needsPerson = true
    await world.rest()
    #expect(world.system.asked == 1)
    let a = try #require(world["a"].registration), b = try #require(world["b"].registration)
    #expect(a.object?.keys.sorted() == ["address", "finished", "key", "needsPerson", "v"] && a.v.int == 1)
    #expect(a.needsPerson.bool == true && a.finished.bool == false)
    #expect(Set([a.address.string, b.address.string]) == ["p1.1", "p1.2"] && a.key.string != b.key.string)
    #expect(a.key.string == world.keys["a"]?.base64url && world.keys["a"]?.count == 32)
    #expect(world.service.state.withLock { $0.made.allSatisfy { $0.token == "ab01" && $0.environment == .sandbox } })
    await world["a"].refresh()
    await world.rest()
    #expect(world["a"].puts.count == 1 && world.service.asked == 2)
  }

  /// A computer from before Personal refuses a registration with a field that it does not know.
  @Test func messagesOfPersonalOnlyForAComputerThatHasThem() async {
    let world = World("a", "b")
    world["b"].tells = true
    await world.turnOn()
    #expect(world["a"].registration?.object?.keys.contains("tells") == false && world["b"].registration?.tells == "words")
    #expect(world.push.knowsTells("a") == false && world.push.knowsTells("b") == true && world.push.tells == .words)
    #expect(world["a"].puts.count == 1)
    world.push.tells = .fixed
    await world.rest()
    #expect(world["a"].puts.count == 1 && world["b"].registration?.tells == "fixed")
    world.push.tells = .off
    await world.rest()
    // Without the field the computer would take this app for one from before Personal.
    #expect(world["b"].registration?.tells == "off" && world["a"].puts.count == 1)
    #expect(world["a"].registration?.object?.keys.contains("tells") == false)
    // It was updated: the next ping brings the rest.
    world["a"].tells = true
    await world["a"].refresh()
    await world.rest()
    #expect(world["a"].registration?.tells == "off" && world["a"].puts.count == 2)
    world.push.tells = .words
    await world.rest()
    #expect(world["a"].registration?.tells == "words" && world["a"].puts.count == 3)
    #expect(world.service.made.count == 2)
  }

  @Test func messagesOfPersonalAlone() async {
    let world = World("a", "b")
    world["b"].tells = true
    await world.push.begin()
    for computer in world.computers.values { await computer.refresh() }
    world.push.tells = .words
    await world.rest()
    #expect(world.system.asked == 1 && !world.push.needsPerson && !world.push.finished)
    // The other one has nothing to send, so it gets no address.
    #expect(world["a"].puts.isEmpty && world["b"].registration?.tells == "words")
    #expect(world["b"].registration?.needsPerson.bool == false)
    world.push.tells = .off
    await world.rest()
    #expect(world["b"].registration == nil && world.service.ended.count == 1 && world.keys.all().isEmpty)
  }

  /// The switches that an app from before Personal saved.
  @Test func anUpdateKeepsTheSwitches() async throws {
    let world = World("a")
    await world.turnOn()
    let saved = try JSON(data: #require(world.defaults.data(forKey: "push")))
    var switches = try #require(saved.switches.object)
    #expect(switches.removeValue(forKey: "tellWords") == nil)
    world.restart()
    await world.push.begin()
    await world["a"].refresh()
    await world.rest()
    #expect(world.push.needsPerson && world.push.finished && world.push.tells == .words)
    #expect(world.service.made.count == 1 && world["a"].puts.count == 1)
    world.push.tells = .off
    world.restart()
    #expect(world.push.tells == .off && world.push.needsPerson)
  }

  @Test func aNoOfIOSRegistersNothing() async {
    let world = World("a")
    world.system.answer = .denied
    await world.turnOn()
    #expect(world.push.permission == .denied && world.push.needsPerson)
    #expect(world.service.asked == 0 && world["a"].puts.isEmpty)
    world.system.now = .allowed
    await world.push.begin()
    await world.rest()
    #expect(world["a"].registration != nil)
  }

  @Test func aNewAddressAfterSevenDays() async {
    let world = World("a")
    await world.turnOn()
    let key = world.keys["a"]
    world.now += 7 * 24 * 3600 - 1
    await world["a"].refresh()
    await world.rest()
    #expect(world.service.made == ["p1.1"])
    world.now += 1
    await world["a"].refresh()
    await world.rest()
    #expect(world["a"].registration?.address.string == "p1.2" && world.service.ended == ["p1.1"])
    #expect(world.keys["a"] == key && world["a"].registration?.key.string == key?.base64url)
  }

  @Test func anOldAddressStaysWhileTheServiceIsAway() async {
    let world = World("a")
    await world.turnOn()
    world.now += 8 * 24 * 3600
    world.service.set(down: true)
    await world["a"].refresh()
    await world.rest()
    world.push.finished = false
    await world.rest()
    #expect(world["a"].registration?.address.string == "p1.1" && world["a"].registration?.finished.bool == false)
  }

  @Test func theReplacedAddressEndsWhenTheComputerHasTheNewOne() async {
    let world = World("a")
    await world.turnOn()
    world.now += 8 * 24 * 3600
    let ping = world["a"].ping
    world["a"].isAway = true
    world.push.heard(ping, from: "a")
    await world.rest()
    #expect(world.service.made.count == 2 && world.service.ended.isEmpty)
    world["a"].isAway = false
    await world["a"].refresh()
    await world.rest()
    #expect(world["a"].registration?.address.string == "p1.2" && world.service.ended == ["p1.1"])
    #expect(world.service.made.count == 2)
  }

  @Test func aNewToken() async {
    let world = World("a", "b")
    await world.turnOn()
    world.push.take(token: Data([0xff]))
    await world.rest()
    #expect(Set(world.computers.values.map { $0.registration?.address.string }) == ["p1.3", "p1.4"])
    #expect(Set(world.service.ended) == ["p1.1", "p1.2"])
    #expect(world.service.state.withLock { $0.made.suffix(2).allSatisfy { $0.token == "ff" } })
  }

  @Test func aComputerThatLostItGetsANewAddress() async {
    let world = World("a")
    await world.turnOn()
    world["a"].registration = nil
    await world["a"].refresh()
    await world.rest()
    #expect(world["a"].registration?.address.string == "p1.2" && world.service.ended == ["p1.1"])
  }

  @Test func anOldPingChangesNothing() async {
    let world = World("a")
    await world.push.begin()
    let before = world["a"].ping
    await world.turnOn()
    world.push.heard(before, from: "a")
    await world.rest()
    #expect(world.service.made.count == 1 && world["a"].puts.count == 1)
  }

  @Test func aChangedSwitchGoesToEveryComputer() async {
    let world = World("a", "b")
    await world.turnOn()
    world["b"].isAway = true
    world.push.needsPerson = false
    await world.rest()
    #expect(world["a"].registration?.needsPerson.bool == false && world["a"].registration?.finished.bool == true)
    #expect(world["b"].registration?.needsPerson.bool == true)
    #expect(!world.push.hasOldSwitches("a") && world.push.hasOldSwitches("b"))
    world["b"].isAway = false
    await world["b"].refresh()
    await world.rest()
    #expect(world["b"].registration?.needsPerson.bool == false && world.service.made.count == 2)
    #expect(!world.push.hasOldSwitches("b"))
  }

  @Test func bothSwitchesOffEndIt() async {
    let world = World("a", "b")
    await world.turnOn()
    world["b"].isAway = true
    world.push.needsPerson = false
    world.push.finished = false
    await world.rest()
    #expect(world["a"].registration == nil && world["a"].ends == 1 && world["b"].registration != nil)
    #expect(Set(world.service.ended) == ["p1.1", "p1.2"] && world.keys.all().isEmpty)
    #expect(!world.push.hasOldSwitches("b"))
    world["b"].isAway = false
    await world["b"].refresh()
    await world.rest()
    #expect(world["b"].registration == nil && world.service.made.count == 2)
  }

  @Test func forgettingAComputerThatIsAway() async {
    let world = World("a", "b")
    await world.turnOn()
    let address = world["a"].registration?.address.string
    world["a"].isAway = true
    world.service.set(down: true)
    world.forget("a")
    await world.rest()
    #expect(world.keys["a"] == nil && world.keys["b"] != nil && world.service.ended.isEmpty)
    world.service.set(down: false)
    world.restart()
    await world.push.begin()
    await world.rest()
    #expect(world.service.ended == [address])
    await world.push.begin()
    await world.rest()
    #expect(world.service.ended.count == 1)
  }

  @Test func aNewPairingGetsANewKeyAndAddress() async {
    let world = World("a")
    await world.turnOn()
    let key = world.keys["a"]
    world.hosts = [World.host("a", pairedAt: 2)]
    world["a"].registration = nil
    await world["a"].refresh()
    await world.rest()
    #expect(world.keys["a"] != nil && world.keys["a"] != key)
    #expect(world["a"].registration?.address.string == "p1.2" && world.service.ended == ["p1.1"])
    #expect(world["a"].registration?.key.string == world.keys["a"]?.base64url)
  }

  @Test func aComputerFromBeforePushes() async {
    let world = World("a", "b")
    world["a"].isTooOld = true
    await world.turnOn()
    #expect(world.push.isTooOld("a") && !world.push.isTooOld("b"))
    #expect(world["a"].puts.isEmpty && world.service.made.count == 1)
  }

  @Test func aComputerWithoutItsKeychain() async {
    let world = World("a", "b")
    world["a"].hasNoKeychain = true
    await world.turnOn()
    #expect(world.push.hasNoKeychain("a") && !world.push.hasNoKeychain("b"))
    world["a"].hasNoKeychain = false
    await world["a"].refresh()
    await world.rest()
    #expect(!world.push.hasNoKeychain("a") && world["a"].puts.count == 1)
  }

  @Test func theServiceRestsAfterAFailure() async {
    let world = World("a")
    world.service.set(down: true)
    await world.push.begin()
    world.push.needsPerson = true
    await world.rest()
    #expect(world.push.isServiceDown && world.service.asked == 1)
    await world["a"].refresh()
    await world.rest()
    #expect(world.service.asked == 1)
    world.service.set(down: false)
    world.restart()
    await world.push.begin()
    await world.rest()
    #expect(!world.push.isServiceDown && world["a"].registration != nil)
  }

  @Test func noTokenIsAProblemToo() async {
    let world = World("a")
    world.system.token = nil
    await world.turnOn()
    world.push.missToken()
    #expect(world.push.isServiceDown && world.service.asked == 0)
    world.push.take(token: Data([1]))
    await world.rest()
    #expect(!world.push.isServiceDown && world["a"].registration != nil)
  }

  @Test func aStartForgetsComputersThatAreGone() async {
    let world = World("a", "b")
    await world.turnOn()
    world.hosts.removeAll { $0.id == "a" }
    world.restart()
    await world.push.begin()
    await world.rest()
    #expect(world.keys["a"] == nil && world.keys["b"] != nil && world.service.ended.count == 1)
  }

  @Test func aBackupOnAnotherDeviceStartsWithNothing() async {
    let world = World("a")
    await world.turnOn()
    world.system.now = .notAsked
    world.keys = MemoryPushKeys()
    world.restart()
    await world.push.begin()
    await world.rest()
    #expect(!world.push.needsPerson && !world.push.finished)
    // The other device still uses its address.
    #expect(world.service.ended.isEmpty && world.service.made.count == 1)
  }

  @Test func theOfferAboveTheMessageBox() async {
    let world = World("a", "b")
    world["b"].isTooOld = true
    await world.push.begin()
    for computer in world.computers.values { await computer.refresh() }
    #expect(!world.push.isOffered(by: "a"))
    world.push.sentMessage()
    #expect(world.push.isOffered(by: "a") && !world.push.isOffered(by: "b") && !world.push.isOffered(by: "demo"))
    world.push.answerOffer(false)
    #expect(!world.push.isOffered(by: "a"))
    world.restart()
    await world.push.begin()
    await world["a"].refresh()
    #expect(!world.push.isOffered(by: "a") && world.system.asked == 0)

    let other = World("a")
    await other.push.begin()
    await other["a"].refresh()
    other.push.sentMessage()
    other.push.answerOffer(true)
    await other.rest()
    #expect(other.push.needsPerson && other.push.finished && other["a"].registration != nil)
    #expect(!other.push.isOffered(by: "a"))
  }

  @Test func theEnvironmentOfABuild() throws {
    func profile(_ environment: String) throws -> Data {
      let plist = try PropertyListSerialization.data(
        fromPropertyList: ["Entitlements": ["aps-environment": environment]], format: .xml, options: 0)
      return Data([0x30, 0x82, 0xff, 0x00]) + plist + Data([0x00, 0xa0, 0x82])
    }
    #expect(try PushEnvironment(profile: profile("development")) == .sandbox)
    #expect(try PushEnvironment(profile: profile("production")) == .production)
    #expect(PushEnvironment(profile: nil) == .production && PushEnvironment(profile: Data([1, 2])) == .production)
  }

  @Test func thePingSaysWhetherTheComputerReachesThisPhone() {
    func ping(_ push: JSON?) -> HostPing? {
      var json: [String: JSON] = ["ok": true, "hostId": "h", "name": "Mac", "scope": "control"]
      json["push"] = push
      return HostPing(.object(json))
    }
    #expect(ping(true)?.push == true && ping(false)?.push == false)
    #expect(ping(nil) != nil && ping(nil)?.push == nil)
  }
}
