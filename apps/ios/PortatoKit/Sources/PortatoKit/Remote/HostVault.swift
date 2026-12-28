import Foundation
import Observation

#if canImport(UIKit)
  import UIKit
#elseif os(macOS)
  import SystemConfiguration
#endif

/// The paired hosts. Tokens and relay keys are in the Keychain; the rest is in the defaults.
@MainActor @Observable
public final class HostVault {
  public private(set) var hosts: [SavedHost] = []
  /// The name that the person gave this device; empty when there is none.
  public var ownName: String { didSet { if !isReadOnly { defaults.set(ownName, forKey: Self.deviceNameKey) } } }
  /// What the system says. On iOS, without an entitlement from Apple, that is only the model, such as "iPhone". On a Mac
  /// it is the name of the computer.
  public let systemName: String
  /// The name that the computers show.
  public var deviceName: String {
    DeviceLabel.clean(DeviceLabel.isEmpty(ownName) ? systemName : ownName)
  }

  /// The app was not on this device, or was deleted meanwhile. The Keychain can still have what an earlier install put
  /// there, so the vault clears it then. Never true for a read-only vault, which can tell nothing from an app group
  /// that it may not read.
  let isNewInstall: Bool

  @ObservationIgnored private let defaults: UserDefaults
  @ObservationIgnored private let secrets: any SecretStore
  /// Nothing goes to the defaults, and what a host teaches lives as long as this object. Only its relay goes to the
  /// Keychain, into the item that is there: a keyboard is a short process, and the next one needs the relay away from
  /// home.
  @ObservationIgnored let isReadOnly: Bool
  /// A random label of this device in the place of a desktop's host id. It proves nothing.
  @ObservationIgnored let deviceId: String
  /// Gets each ping of a paired host.
  @ObservationIgnored var heard: ((_ ping: HostPing, _ id: String) -> Void)?
  @ObservationIgnored private var toldName: String?
  @ObservationIgnored private var telling: Task<Void, Never>?
  private static let hostsKey = "pairedHosts"
  private static let deviceIdKey = "deviceId"
  private static let deviceNameKey = "deviceName"

  public convenience init() { self.init(defaults: .standard) }

  /// The hosts that an app shares with its extensions: `defaults` is the suite of their app group. The tokens go to the
  /// first group of `keychain-access-groups`, so that one must be the same in the app and in each extension.
  ///
  /// An extension must be `isReadOnly`. A keyboard without Full Access reads an empty app group, and that looks like a
  /// new install, which clears the Keychain.
  ///
  /// `deviceNameSuffix` tells this app from another one on the same device, because iOS says only "iPhone".
  ///
  /// `keychainService` is the name of the items in the Keychain. Each app on a Mac needs one of its own, because the
  /// login keychain is the same for all of them.
  public convenience init(
    defaults: UserDefaults, deviceNameSuffix: String = "", keychainService: String? = nil, isReadOnly: Bool = false
  ) {
    self.init(
      defaults: defaults, secrets: KeychainStore(service: keychainService ?? KeychainStore.standardService),
      systemName: Self.nameOfThisDevice + deviceNameSuffix, isReadOnly: isReadOnly)
  }

  private static var nameOfThisDevice: String {
    #if canImport(UIKit)
      UIDevice.current.name
    #elseif os(macOS)
      SCDynamicStoreCopyComputerName(nil, nil) as String? ?? "Mac"
    #else
      "iPhone"
    #endif
  }

  init(
    defaults: UserDefaults, secrets: any SecretStore, systemName: String = "iPhone", isReadOnly: Bool = false
  ) {
    self.defaults = defaults
    self.secrets = secrets
    self.systemName = systemName
    self.isReadOnly = isReadOnly
    ownName = defaults.string(forKey: Self.deviceNameKey) ?? ""
    let saved = Self.saved(defaults)
    let known = defaults.string(forKey: Self.deviceIdKey).flatMap { HostProof.isHostId($0) ? $0 : nil }
    // iOS can start an app before the first unlock after a restart. The defaults read as empty then, too.
    let isLocked = secrets.isLocked
    isNewInstall = known == nil && !isReadOnly && !isLocked
    if isReadOnly {
      deviceId = secrets.deviceId ?? known ?? HostProof.randomHex(bytes: 16)
      hosts = saved ?? []
      return
    }
    // The Keychain outlives an app that was deleted, and the defaults do not.
    if isNewInstall { secrets.removeAll() }
    if let own = secrets.deviceId {
      deviceId = own
    } else if let known, saved?.contains(where: { secrets.read($0.id) != nil }) == true {
      // An app from before the id was in the Keychain.
      deviceId = known
    } else {
      // Also for defaults that a backup brought from another device: a host keeps one pairing for each id, so a shared
      // id would end the pairing of that device.
      deviceId = HostProof.randomHex(bytes: 16)
    }
    if !isLocked {
      secrets.write(deviceId: deviceId)
      defaults.set(deviceId, forKey: Self.deviceIdKey)
    }
    hosts = saved ?? []
    toldName = deviceName
  }

  private static func saved(_ defaults: UserDefaults) -> [SavedHost]? {
    defaults.data(forKey: hostsKey).flatMap { try? JSONDecoder().decode([SavedHost].self, from: $0) }
  }

  /// Reads the hosts and the name that another process saved.
  public func reload() {
    let saved = Self.saved(defaults) ?? []
    if saved != hosts { hosts = saved }
    let name = defaults.string(forKey: Self.deviceNameKey) ?? ""
    if name != ownName { ownName = name }
  }

  /// Whether the Keychain has the token of this host. Without it only a new pairing helps.
  public func hasToken(for id: String) -> Bool { secrets.read(id) != nil }

  /// Sends a changed ``deviceName`` to every paired host that answers. Another one gets it with the next connection.
  public func tellName() {
    guard toldName != deviceName else { return }
    toldName = deviceName
    let before = telling
    telling = Task { [weak self] in
      await before?.value
      await withTaskGroup { group in
        for host in self?.hosts ?? [] {
          guard let client = self?.client(for: host) else { continue }
          group.addTask { await client.refresh() }
        }
      }
    }
  }

  public func forget(_ id: String) {
    if isReadOnly { return }
    secrets.remove(id)
    hosts.removeAll { $0.id == id }
    store()
  }

  /// A host that this device paired with. It takes the place of an older pairing with the same host.
  func save(_ host: SavedHost, secrets new: HostSecrets) -> Bool {
    guard !isReadOnly, secrets.write(new, for: host.id) else { return false }
    if let index = hosts.firstIndex(where: { $0.id == host.id }) { hosts[index] = host } else { hosts.append(host) }
    store()
    return true
  }

  public func channel(for host: SavedHost) -> (any HostChannel)? {
    let client = client(for: host)
    return ControlChannel(
      source: ControlChannel.Source(
        open: { () async throws(LinkFailure) in try await client.openControl() },
        openDirect: { await client.openDirect() }, refresh: { await client.refresh() },
        networkChanged: { await client.dialer.forgetPath() }, drawsUi: { await client.dialer.drawsUi }))
  }

  /// Requests to the models of `host`, for a device of either scope.
  public func engine(for host: SavedHost) -> HostEngine { HostEngine(client: client(for: host)) }

  /// The way to `host` with the key of another app of this device. What it learns there is not for this vault.
  func client(for host: SavedHost, with key: HostSecrets, deviceId: String) -> HostClient {
    let name = deviceName
    return HostClient(
      dialer: HostDialer(
        target: HostDialer.Target(
          id: host.id, addresses: host.addresses, port: host.port, fingerprint: host.fingerprint, relay: key.relay)),
      credentials: DeviceCredentials(token: key.token, deviceName: { name }, deviceId: deviceId))
  }

  func relay(of id: String) -> RelayRoute? { secrets.read(id)?.relay }

  func client(for host: SavedHost) -> HostClient {
    let known = secrets.read(host.id)
    let dialer = HostDialer(
      target: HostDialer.Target(
        id: host.id, addresses: host.addresses, port: host.port, fingerprint: host.fingerprint, relay: known?.relay),
      tell: { [weak self] news in await self?.learned(news, about: host.id, with: known?.token) })
    return HostClient(
      dialer: dialer,
      credentials: known.map {
        DeviceCredentials(
          token: $0.token, deviceName: { [weak self] in self?.deviceName ?? DeviceLabel.clean("") }, deviceId: deviceId)
      })
  }

  /// `token`: the one of the connection that brought the news.
  func learned(_ news: HostNews, about id: String, with token: String?) {
    guard let index = hosts.firstIndex(where: { $0.id == id }) else { return }
    var host = hosts[index]
    switch news {
    case .reached(let addresses, let port):
      host.addresses = addresses
      host.port = port
    case .ping(let ping):
      heard?(ping, id)
      host.name = ping.name
      if let kind = ping.deviceKind { host.deviceKind = kind }
      if ping.relay != .keep, let known = secrets.read(id) {
        var new = known
        if case .route(let route) = ping.relay { new.relay = route } else { new.relay = nil }
        if new != known, !keep(new, for: id, with: token) { break }
        host.hasRelay = new.relay != nil
      }
    }
    guard host != hosts[index] else { return }
    hosts[index] = host
    store()
  }

  /// The app can forget a host or pair with it again while an extension still talks to it. So a read-only vault makes
  /// no item, and leaves the one of a newer pairing alone.
  private func keep(_ new: HostSecrets, for id: String, with token: String?) -> Bool {
    if !isReadOnly { return secrets.write(new, for: id) }
    return new.token == token && secrets.update(new, for: id)
  }

  private func store() {
    if !isReadOnly, let data = try? JSONEncoder().encode(hosts) { defaults.set(data, forKey: Self.hostsKey) }
  }
}
