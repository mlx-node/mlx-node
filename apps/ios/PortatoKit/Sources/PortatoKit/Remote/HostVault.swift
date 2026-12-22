import Foundation
import Observation

#if canImport(UIKit)
  import UIKit
#endif

/// The paired hosts. Tokens and relay keys are in the Keychain; the rest is in the defaults.
@MainActor @Observable
public final class HostVault {
  public private(set) var hosts: [SavedHost] = []
  /// The name that the person gave this device; empty when there is none.
  public var ownName: String { didSet { defaults.set(ownName, forKey: Self.deviceNameKey) } }
  /// What iOS says. Without an entitlement from Apple that is only the model, such as "iPhone".
  public let systemName: String
  /// The name that the computers show.
  public var deviceName: String {
    DeviceLabel.clean(DeviceLabel.isEmpty(ownName) ? systemName : ownName)
  }

  @ObservationIgnored private let defaults: UserDefaults
  @ObservationIgnored private let secrets: any SecretStore
  /// A random label of this device in the place of a desktop's host id. It proves nothing.
  @ObservationIgnored let deviceId: String
  /// Gets each ping of a paired host.
  @ObservationIgnored var heard: ((_ ping: HostPing, _ id: String) -> Void)?
  @ObservationIgnored private var toldName: String?
  @ObservationIgnored private var telling: Task<Void, Never>?
  private static let hostsKey = "pairedHosts"
  private static let deviceIdKey = "deviceId"
  private static let deviceNameKey = "deviceName"

  public convenience init() {
    #if canImport(UIKit)
      let name = UIDevice.current.name
    #else
      let name = "iPhone"
    #endif
    self.init(defaults: .standard, secrets: KeychainStore(), systemName: name)
  }

  init(defaults: UserDefaults, secrets: any SecretStore, systemName: String = "iPhone") {
    self.defaults = defaults
    self.secrets = secrets
    self.systemName = systemName
    ownName = defaults.string(forKey: Self.deviceNameKey) ?? ""
    let saved = defaults.data(forKey: Self.hostsKey).flatMap { try? JSONDecoder().decode([SavedHost].self, from: $0) }
    let known = defaults.string(forKey: Self.deviceIdKey).flatMap { HostProof.isHostId($0) ? $0 : nil }
    // The Keychain outlives an app that was deleted, and the defaults do not.
    if known == nil { secrets.removeAll() }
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
    secrets.write(deviceId: deviceId)
    defaults.set(deviceId, forKey: Self.deviceIdKey)
    hosts = saved ?? []
    toldName = deviceName
  }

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
    secrets.remove(id)
    hosts.removeAll { $0.id == id }
    store()
  }

  /// A host that this device paired with. It takes the place of an older pairing with the same host.
  func save(_ host: SavedHost, secrets new: HostSecrets) -> Bool {
    guard secrets.write(new, for: host.id) else { return false }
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

  func client(for host: SavedHost) -> HostClient {
    let known = secrets.read(host.id)
    let dialer = HostDialer(
      target: HostDialer.Target(
        id: host.id, addresses: host.addresses, port: host.port, fingerprint: host.fingerprint, relay: known?.relay),
      tell: { [weak self] news in await self?.learned(news, about: host.id) })
    return HostClient(
      dialer: dialer,
      credentials: known.map {
        DeviceCredentials(
          token: $0.token, deviceName: { [weak self] in self?.deviceName ?? DeviceLabel.clean("") }, deviceId: deviceId)
      })
  }

  func learned(_ news: HostNews, about id: String) {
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
      if ping.relay != .keep, var known = secrets.read(id) {
        if case .route(let route) = ping.relay { known.relay = route } else { known.relay = nil }
        if known != secrets.read(id), !secrets.write(known, for: id) { break }
        host.hasRelay = known.relay != nil
      }
    }
    guard host != hosts[index] else { return }
    hosts[index] = host
    store()
  }

  private func store() {
    if let data = try? JSONEncoder().encode(hosts) { defaults.set(data, forKey: Self.hostsKey) }
  }
}
