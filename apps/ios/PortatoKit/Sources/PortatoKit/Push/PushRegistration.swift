import Foundation
import Observation
import PortatoPush

/// What a notification says about a message of Personal.
public enum TellWords: String, Sendable, Codable, CaseIterable {
  case words
  /// "A reminder is due", and nothing of the message.
  case fixed
  case off
}

/// What the person wants to hear about.
public struct PushSwitches: Sendable, Equatable, Codable {
  /// An approval, a question or a plan waits.
  public var needsPerson = false
  /// An answer or a picture is ready.
  public var finished = false
  /// Nil until the person chooses. Optional: the switches of an app from before Personal must still read.
  private var tellWords: TellWords?
  /// Messages of Personal come with the other notifications until the person chooses.
  public var tells: TellWords {
    get { tellWords ?? (needsPerson || finished ? .words : .off) }
    set { tellWords = newValue }
  }
  public var isOn: Bool { needsPerson || finished || tells != .off }

  public init(needsPerson: Bool = false, finished: Bool = false) {
    self.needsPerson = needsPerson
    self.finished = finished
  }

  /// What a computer gets. One from before Personal takes no other field.
  func sent(knowsTells: Bool) -> PushSwitches {
    var sent = self
    sent.tellWords = knowsTells ? tells : nil
    return sent
  }

  /// Nothing that a computer without tells can send.
  var isEmpty: Bool { !needsPerson && !finished && (tellWords ?? .off) == .off }
  /// The field of the registration; nil when the computer does not know it. A computer that knows it reads a missing
  /// field as an app from before Personal, so `off` goes there too.
  var tellField: String? { tellWords?.rawValue }
}

public enum PushPermission: Sendable, Equatable { case unknown, notAsked, allowed, denied }

/// What iOS does for notifications.
@MainActor public protocol PushSystem: AnyObject {
  func permission() async -> PushPermission
  /// Shows the question of iOS the first time, and only reads the answer later.
  func ask() async -> PushPermission
  /// The token comes to ``PushRegistration/take(token:)``.
  func requestToken()
}

/// The two switches of this phone, and an address and a key for each paired computer. A computer without a
/// registration cannot reach this phone.
@MainActor @Observable
public final class PushRegistration {
  public private(set) var permission = PushPermission.unknown
  /// Apple gave no token or the push service gave no address at the last try.
  public private(set) var isServiceDown = false

  /// What this phone gave one computer.
  struct Registration: Codable, Equatable {
    var address: String
    var madeAt: Date
    var token: String
    var environment: PushEnvironment
    /// Names the pairing. A new one with the same computer gets a new address and a new key.
    var pairedAt: Date
    /// The switches that the computer took; nil until it took this address.
    var told: PushSwitches?
    /// The addresses that this one replaces. They end when the computer took the new one.
    var replaced: [String] = []
  }

  private struct Saved: Codable {
    var switches = PushSwitches()
    var registrations: [String: Registration] = [:]
    /// Addresses that the service did not end yet.
    var ending: [String] = []
    /// The person sent a message from this phone.
    var hasSent = false
    /// The line above the message box had its answer.
    var isOffered = false
  }

  /// What a computer said last about its registration of this phone.
  private enum Report {
    /// Its Portato is from before pushes.
    case tooOld
    case missing, registered
  }
  private var reports: [String: Report] = [:]
  /// Whether a computer sends messages of Personal, as its last ping said.
  private var tellers: [String: Bool] = [:]
  /// The computers whose system keychain did not open, so that they keep no registration.
  private var withoutKeychain: Set<String> = []
  /// The computers that did not answer when this phone had something new for them.
  private var away: Set<String> = []
  private var saved: Saved { didSet { store() } }

  static let addressLife = TimeInterval(7 * 24 * 3600)
  private static let maxEnding = 50
  private static let savedKey = "push"

  @ObservationIgnored private let defaults: UserDefaults
  @ObservationIgnored private let keys: any PushKeyStore
  @ObservationIgnored private let service: any PushService
  /// Without one, nothing is ever registered.
  @ObservationIgnored private weak var system: (any PushSystem)?
  @ObservationIgnored private let environment: PushEnvironment
  @ObservationIgnored private let hosts: @MainActor () -> [SavedHost]
  @ObservationIgnored private let computer: @MainActor (SavedHost) -> any PushComputer
  @ObservationIgnored private let now: () -> Date
  @ObservationIgnored private var token: String?
  @ObservationIgnored private var isAsking = false
  /// After a failure the service rests until the next start of the app or the next change of a switch.
  @ObservationIgnored private var isResting = false
  @ObservationIgnored private var isEnding = false
  @ObservationIgnored private var heardAt: [String: ContinuousClock.Instant] = [:]
  /// By host: when the computer last took or dropped a registration. An older ping says nothing about it.
  @ObservationIgnored private var changedAt: [String: ContinuousClock.Instant] = [:]
  @ObservationIgnored private var working: Set<String> = []
  @ObservationIgnored private var again: Set<String> = []

  init(
    defaults: UserDefaults, keys: any PushKeyStore, service: any PushService, system: (any PushSystem)?,
    environment: PushEnvironment, hosts: @escaping @MainActor () -> [SavedHost],
    computer: @escaping @MainActor (SavedHost) -> any PushComputer, now: @escaping () -> Date = { .now }
  ) {
    self.defaults = defaults
    self.keys = keys
    self.service = service
    self.system = system
    self.environment = environment
    self.hosts = hosts
    self.computer = computer
    self.now = now
    saved = defaults.data(forKey: Self.savedKey).flatMap { try? JSONDecoder().decode(Saved.self, from: $0) } ?? Saved()
  }

  private func store() {
    if let data = try? JSONEncoder().encode(saved) { defaults.set(data, forKey: Self.savedKey) }
  }

  // MARK: The person

  public var needsPerson: Bool {
    get { saved.switches.needsPerson }
    set { change { $0.needsPerson = newValue } }
  }
  public var finished: Bool {
    get { saved.switches.finished }
    set { change { $0.finished = newValue } }
  }

  /// What a notification says about a message of Personal.
  public var tells: TellWords {
    get { saved.switches.tells }
    set { change { $0.tells = newValue } }
  }

  /// False for a computer whose Portato has no Personal; nil before its first answer.
  public func knowsTells(_ host: String) -> Bool? { tellers[host] }

  /// The switches as this computer gets them.
  private func switches(for id: String) -> PushSwitches {
    let knew = saved.registrations[id]?.told.map { $0 == $0.sent(knowsTells: true) } ?? false
    return saved.switches.sent(knowsTells: tellers[id] ?? knew)
  }

  private func change(_ edit: (inout PushSwitches) -> Void) {
    var next = saved.switches
    edit(&next)
    guard next != saved.switches else { return }
    saved.switches = next
    isResting = false
    guard next.isOn, permission != .allowed, !isAsking else { return apply() }
    isAsking = true
    Task {
      permission = await system?.ask() ?? .unknown
      isAsking = false
      apply()
    }
  }

  /// Whether the line above the message box offers notifications now.
  public func isOffered(by host: String) -> Bool {
    guard let report = reports[host], report != .tooOld else { return false }
    return saved.hasSent && !saved.isOffered && !saved.switches.isOn && permission == .notAsked
  }

  public func sentMessage() { if !saved.hasSent { saved.hasSent = true } }

  public func answerOffer(_ turnsOn: Bool) {
    saved.isOffered = true
    if turnsOn { change { $0 = PushSwitches(needsPerson: true, finished: true) } }
  }

  public func isTooOld(_ host: String) -> Bool { reports[host] == .tooOld }
  public func hasNoKeychain(_ host: String) -> Bool { withoutKeychain.contains(host) }
  /// A computer that is away keeps the switches that it took last, and still reaches this phone.
  public func hasOldSwitches(_ host: String) -> Bool {
    guard away.contains(host), let told = saved.registrations[host]?.told else { return false }
    return told != switches(for: host)
  }

  // MARK: Life

  /// At each start of the app, and when it comes back to the screen.
  public func begin() async {
    guard !isAsking, let permission = await system?.permission(), !isAsking else { return }
    self.permission = permission
    if permission == .notAsked {
      // From the backup of another device, which still uses these addresses.
      (saved.switches, saved.registrations, saved.ending) = (PushSwitches(), [:], [])
    }
    isResting = false
    let paired = Set(hosts().map(\.id))
    for key in keys.all() where !paired.contains(key.host) { keys.remove(host: key.host) }
    for id in saved.registrations.keys where !paired.contains(id) { drop(id) }
    endAddresses()
    apply()
  }

  private var isOn: Bool { saved.switches.isOn && permission == .allowed }

  private func apply() {
    guard permission != .unknown, !isAsking else { return }
    if isOn {
      // iOS can give another token at any start.
      system?.requestToken()
      if token != nil { askComputers() }
    } else {
      let known = Set(saved.registrations.keys)
      for id in known { drop(id) }
      // A computer that is away keeps the address, but the service took its end. It hears the rest at the next ping.
      for host in hosts() where known.contains(host.id) { ask(host) }
    }
  }

  public func take(token: Data) {
    let token = token.map { String(format: "%02x", $0) }.joined()
    guard token != self.token else { return }
    self.token = token
    if isOn { askComputers() }
  }

  /// iOS has no token now, for example without Internet.
  public func missToken() { if token == nil { isServiceDown = true } }

  /// Every computer that does not have what it should have.
  private func askComputers() {
    for host in hosts() where !isCurrent(saved.registrations[host.id], of: host) { ask(host) }
  }

  private func ask(_ host: SavedHost) {
    let (id, computer, asked) = (host.id, computer(host), ContinuousClock.now)
    Task {
      await computer.refresh()
      if heardAt[id].map({ $0 < asked }) ?? true { away.insert(id) }
    }
  }

  private func isCurrent(_ registration: Registration?, of host: SavedHost) -> Bool {
    guard let registration else { return false }
    return isGood(registration, of: host) && !isOld(registration) && registration.told == switches(for: host.id)
  }

  private func isGood(_ registration: Registration, of host: SavedHost) -> Bool {
    registration.token == token && registration.environment == environment && registration.pairedAt == host.pairedAt
  }

  private func isOld(_ registration: Registration) -> Bool {
    now().timeIntervalSince(registration.madeAt) >= Self.addressLife
  }

  // MARK: The computers

  /// The answer of a computer to a ping.
  func heard(_ ping: HostPing, from id: String) {
    heardAt[id] = .now
    if away.contains(id) { away.remove(id) }
    if let last = changedAt[id], ping.askedAt < last { return }
    tellers[id] = ping.tells
    let report = ping.push.map { $0 ? Report.registered : .missing } ?? .tooOld
    if reports[id] != report { reports[id] = report }
    if report != .tooOld { sync(id) }
  }

  /// Ends what `id` can do, also when it is away.
  func forget(_ id: String) {
    drop(id)
    reports[id] = nil
    tellers[id] = nil
    changedAt[id] = nil
    heardAt[id] = nil
    withoutKeychain.remove(id)
    away.remove(id)
  }

  private func drop(_ id: String) {
    keys.remove(host: id)
    guard let registration = saved.registrations.removeValue(forKey: id) else { return }
    end(registration.replaced + [registration.address])
  }

  private func sync(_ id: String) {
    guard working.insert(id).inserted else {
      again.insert(id)
      return
    }
    Task {
      repeat {
        again.remove(id)
        await step(id)
      } while again.contains(id)
      working.remove(id)
    }
  }

  /// One look at one computer: it gets a new address or other switches, or it loses a registration.
  private func step(_ id: String) async {
    guard permission != .unknown, let report = reports[id], let host = hosts().first(where: { $0.id == id }) else {
      return
    }
    guard isOn, !switches(for: id).isEmpty else {
      if saved.registrations[id] != nil { drop(id) }
      if report == .registered, await computer(host).endPush() { took(id, .missing) }
      return
    }
    guard let token else { return }
    if let old = saved.registrations[id], old.pairedAt != host.pairedAt { drop(id) }
    let old = saved.registrations[id]
    let key = key(of: id) ?? PushKey(host: id, bytes: Self.newKey())
    // A computer drops an address that it took only when the service or Apple said that it is gone.
    let isLost = report == .missing && old?.told != nil
    let needsAddress = old.map { !isGood($0, of: host) } ?? true || isLost || self.key(of: id) == nil
    if needsAddress || old.map(isOld) == true {
      if let address = await newAddress(for: token) {
        guard isOn, isPaired(host), self.key(of: id) == key || keys.write(key) else { return end([address]) }
        saved.registrations[id] = Registration(
          address: address, madeAt: now(), token: token, environment: environment, pairedAt: host.pairedAt,
          replaced: old.map { $0.replaced + [$0.address] } ?? [])
      } else if needsAddress {
        return
      }
    }
    let switches = switches(for: id)
    guard let registration = saved.registrations[id], registration.told != switches || report == .missing else {
      return
    }
    var fields: [String: JSON] = [
      "v": 1, "address": .string(registration.address), "key": .string(key.bytes.base64url),
      "needsPerson": .bool(switches.needsPerson), "finished": .bool(switches.finished),
    ]
    if let tells = switches.tellField { fields["tells"] = .string(tells) }
    let answer = await computer(host).setPush(.object(fields))
    guard isPaired(host) else { return }
    if answer == .noKeychain { withoutKeychain.insert(id) }
    guard answer == .taken else { return }
    withoutKeychain.remove(id)
    took(id, .registered)
    if saved.registrations[id]?.address == registration.address {
      saved.registrations[id]?.told = switches
      saved.registrations[id]?.replaced = []
      end(registration.replaced)
    }
    if !isOn || self.switches(for: id) != switches { again.insert(id) }
  }

  private func took(_ id: String, _ report: Report) {
    reports[id] = report
    changedAt[id] = .now
  }

  private func newAddress(for token: String) async -> String? {
    guard !isResting else { return nil }
    let address = await service.register(token: token, environment: environment)
    (isServiceDown, isResting) = (address == nil, address == nil)
    return address
  }

  private func key(of id: String) -> PushKey? { keys.all().first { $0.host == id } }

  /// Still the same pairing: the person can forget a computer while it answers.
  private func isPaired(_ host: SavedHost) -> Bool {
    hosts().contains { $0.id == host.id && $0.pairedAt == host.pairedAt }
  }

  private static func newKey() -> Data {
    var generator = SystemRandomNumberGenerator()
    return Data((0..<32).map { _ in UInt8.random(in: .min ... .max, using: &generator) })
  }

  // MARK: Old addresses

  private func end(_ addresses: [String]) {
    guard !addresses.isEmpty else { return }
    saved.ending = Array((saved.ending + addresses).suffix(Self.maxEnding))
    endAddresses()
  }

  /// Ends the addresses one after the other. Those that the service did not answer wait for the next start.
  private func endAddresses() {
    guard !isEnding, !saved.ending.isEmpty else { return }
    isEnding = true
    Task {
      while let address = saved.ending.first, await service.end(address) { saved.ending.removeAll { $0 == address } }
      isEnding = false
    }
  }
}
