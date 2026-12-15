import Foundation
import Observation

/// The paired hosts. Tokens and relay keys are in the Keychain; the rest is in the defaults.
@MainActor @Observable
public final class HostVault {
  public private(set) var hosts: [SavedHost] = []

  @ObservationIgnored private let defaults: UserDefaults
  @ObservationIgnored private let secrets: any SecretStore
  /// A random label of this device in the place of a desktop's host id. It proves nothing.
  @ObservationIgnored let deviceId: String
  private static let hostsKey = "pairedHosts"
  private static let deviceIdKey = "deviceId"
  private static let deviceNameKey = "deviceName"

  public convenience init() { self.init(defaults: .standard, secrets: KeychainStore()) }

  init(defaults: UserDefaults, secrets: any SecretStore) {
    self.defaults = defaults
    self.secrets = secrets
    if let id = defaults.string(forKey: Self.deviceIdKey), HostProof.isHostId(id) {
      deviceId = id
    } else {
      // The Keychain outlives an app that was deleted, and the defaults do not.
      secrets.removeAll()
      deviceId = HostProof.randomHex(bytes: 16)
      defaults.set(deviceId, forKey: Self.deviceIdKey)
    }
    if let data = defaults.data(forKey: Self.hostsKey) {
      hosts = (try? JSONDecoder().decode([SavedHost].self, from: data)) ?? []
    }
  }

  var deviceName: String {
    get { DeviceLabel.clean(defaults.string(forKey: Self.deviceNameKey) ?? "") }
    set { defaults.set(DeviceLabel.clean(newValue), forKey: Self.deviceNameKey) }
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
    let known = secrets.read(host.id)
    let dialer = HostDialer(
      target: HostDialer.Target(
        id: host.id, addresses: host.addresses, port: host.port, fingerprint: host.fingerprint, relay: known?.relay),
      tell: { [weak self] news in await self?.learned(news, about: host.id) })
    let client = HostClient(
      dialer: dialer,
      credentials: known.map { DeviceCredentials(token: $0.token, deviceName: deviceName, deviceId: deviceId) })
    return ControlChannel(
      source: ControlChannel.Source(
        open: { () async throws(LinkFailure) in try await client.openControl() }, refresh: { await client.refresh() },
        networkChanged: { await dialer.forgetPath() }))
  }

  func learned(_ news: HostNews, about id: String) {
    guard let index = hosts.firstIndex(where: { $0.id == id }) else { return }
    var host = hosts[index]
    switch news {
    case .reached(let addresses, let port):
      host.addresses = addresses
      host.port = port
    case .ping(let ping):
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
