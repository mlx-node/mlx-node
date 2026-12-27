import Foundation
import Synchronization
import Testing

@testable import PortatoKit

@MainActor @Suite struct HostVaultTests {
  private let defaults = MemoryDefaults()
  private let secrets = MemorySecretStore()
  private let route = RelayRoute(url: "https://portato-relay.example.workers.dev", accessKey: "relay-access-key")

  private func vault() -> HostVault { HostVault(defaults: defaults, secrets: secrets) }
  private func host(_ id: String = "h1") -> SavedHost {
    SavedHost(
      id: id, name: "Mac", addresses: ["10.0.0.2"], port: 8443, fingerprint: "AB",
      identityPublicKeyPem: "pem", deviceKind: nil, hasRelay: false, pairedAt: .distantPast)
  }
  private func ping(_ relay: HostPing.Relay, name: String = "Mac") -> HostPing {
    var json: JSON = ["ok": true, "hostId": "h1", "name": .string(name), "scope": "control", "deviceKind": "mac"]
    if relay == .none { json = .object((json.object ?? [:]).merging(["relay": nil]) { $1 }) }
    guard var ping = HostPing(json) else { preconditionFailure("not a ping") }
    ping.relay = relay
    return ping
  }

  @Test func keepsHostsAndForgetsSecrets() {
    let first = vault()
    #expect(first.save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    #expect(first.save(host("h2"), secrets: HostSecrets(token: "t2", relay: nil)))
    var again = host()
    again.name = "Mac 2"
    #expect(first.save(again, secrets: HostSecrets(token: "t3", relay: nil)))
    let second = vault()
    #expect(second.hosts.map(\.name) == ["Mac 2", "Mac"])
    #expect(second.deviceId == first.deviceId && HostProof.isHostId(second.deviceId))
    #expect(secrets.read("h1")?.token == "t3")
    second.forget("h1")
    #expect(second.hosts.map(\.id) == ["h2"] && secrets.read("h1") == nil && vault().hosts.count == 1)
  }

  @Test func tokensAreNotInTheDefaults() {
    #expect(vault().save(host(), secrets: HostSecrets(token: "secret-token", relay: route)))
    let text = defaults.all.values.map { value in
      (value as? String) ?? (value as? Data).map { String(decoding: $0, as: UTF8.self) } ?? ""
    }.joined()
    #expect(text.contains("10.0.0.2") && !text.contains("secret-token") && !text.contains(route.accessKey))
  }

  @Test func newInstallDropsOldSecrets() {
    _ = secrets.write(HostSecrets(token: "old", relay: nil), for: "h9")
    _ = vault()
    #expect(secrets.read("h9") == nil)
  }

  @Test func aBackupOnAnotherDeviceGetsItsOwnId() {
    let first = vault()
    #expect(first.save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    let otherSecrets = MemorySecretStore()
    let other = { HostVault(defaults: self.defaults, secrets: otherSecrets) }
    let restored = other()
    #expect(restored.hosts.map(\.id) == ["h1"])
    #expect(HostProof.isHostId(restored.deviceId) && restored.deviceId != first.deviceId)
    #expect(other().deviceId == restored.deviceId && vault().deviceId == first.deviceId)
  }

  @Test func anUpdateKeepsTheIdOfAPairedDevice() {
    let before = vault()
    #expect(before.save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    let older = MemorySecretStore()
    #expect(older.write(HostSecrets(token: "t", relay: nil), for: "h1"))
    let updated = HostVault(defaults: defaults, secrets: older)
    #expect(updated.deviceId == before.deviceId && older.deviceId == before.deviceId)
  }

  @Test func aReadOnlyVaultWritesNothingButARelay() {
    let app = vault()
    #expect(app.save(host(), secrets: HostSecrets(token: "t", relay: route)))
    let before = defaults.all.keys.sorted()
    let reader = HostVault(defaults: defaults, secrets: secrets, systemName: "iPhone (App)", isReadOnly: true)
    #expect(reader.hosts.map(\.id) == ["h1"] && reader.deviceId == app.deviceId && reader.hasToken(for: "h1"))
    #expect(!reader.save(host("h2"), secrets: HostSecrets(token: "t2", relay: nil)))
    reader.learned(.reached(addresses: ["10.0.0.9"], port: 9443), about: "h1", with: "t")
    reader.learned(.ping(ping(.keep, name: "Desk")), about: "h1", with: "t")
    #expect(reader.hosts[0].addresses == ["10.0.0.9"] && reader.hosts[0].name == "Desk")
    reader.ownName = "Other"
    reader.forget("h1")
    #expect(secrets.read("h1") == HostSecrets(token: "t", relay: route) && !reader.hasToken(for: "h2"))
    #expect(vault().hosts == [host()] && vault().ownName.isEmpty && defaults.all.keys.sorted() == before)
  }

  // MARK: What an extension learns about the relay

  private func reader() -> HostVault { HostVault(defaults: defaults, secrets: secrets, isReadOnly: true) }

  /// The person turned the relay on after the pairing, and only types with the keyboard at home.
  @Test func theNextVaultHasTheRelayThatAnExtensionLearned() async {
    #expect(vault().save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    let before = defaults.data(forKey: "pairedHosts")
    let first = reader()
    await first.client(for: host()).dialer.learned(ping(.route(route)))
    #expect(first.hosts[0].hasRelay && secrets.read("h1") == HostSecrets(token: "t", relay: route))
    #expect(await reader().client(for: host()).dialer.target.relay == route)
    #expect(await vault().client(for: host()).dialer.target.relay == route)
    let next = reader()
    await next.client(for: host()).dialer.learned(ping(.none))
    #expect(secrets.read("h1") == HostSecrets(token: "t", relay: nil))
    #expect(defaults.data(forKey: "pairedHosts") == before)
  }

  /// The app and the extension are two processes, and an extension makes no item.
  @Test func aHostThatIsForgottenMeanwhileStaysForgotten() async {
    #expect(vault().save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    let store = ForgettingStore(secrets: secrets)
    let late = HostVault(defaults: defaults, secrets: store, isReadOnly: true)
    let client = late.client(for: host())
    store.forgets.withLock { $0 = true }
    await client.dialer.learned(ping(.route(route)))
    #expect(secrets.read("h1") == nil && !late.hosts[0].hasRelay)
  }

  @Test func anExtensionLeavesANewerPairingAlone() async {
    let app = vault()
    #expect(app.save(host(), secrets: HostSecrets(token: "old", relay: route)))
    let late = reader()
    let client = late.client(for: host())
    #expect(app.save(host(), secrets: HostSecrets(token: "new", relay: nil)))
    await client.dialer.learned(ping(.route(route)))
    #expect(secrets.read("h1") == HostSecrets(token: "new", relay: nil))
  }

  @Test func aKeyboardWithoutAccessClearsNoSecret() {
    let app = vault()
    #expect(app.save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    let blocked = MemoryDefaults()
    let keyboard = HostVault(defaults: blocked, secrets: secrets, isReadOnly: true)
    #expect(keyboard.hosts.isEmpty && blocked.all.isEmpty)
    #expect(secrets.read("h1")?.token == "t" && secrets.deviceId == app.deviceId)
  }

  /// iOS starts an app before the first unlock after a restart, and the defaults read as empty.
  @Test func aLockedDeviceIsNoNewInstall() {
    let app = vault()
    #expect(app.save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    let unread = MemoryDefaults()
    let early = HostVault(defaults: unread, secrets: LockedStore(secrets: secrets))
    #expect(!early.isNewInstall && early.hosts.isEmpty && unread.all.isEmpty)
    #expect(secrets.read("h1")?.token == "t" && vault().deviceId == app.deviceId)
  }

  @Test func onlyTheAppKnowsANewInstall() {
    #expect(!HostVault(defaults: MemoryDefaults(), secrets: secrets, isReadOnly: true).isNewInstall)
    #expect(vault().isNewInstall)
    #expect(!vault().isNewInstall)
  }

  @Test func anExtensionReadsWhatTheAppChanged() {
    let app = vault()
    let reader = HostVault(defaults: defaults, secrets: secrets, isReadOnly: true)
    #expect(app.save(host(), secrets: HostSecrets(token: "t", relay: nil)))
    app.ownName = "Zoë's iPhone"
    #expect(reader.hosts.isEmpty)
    reader.reload()
    #expect(reader.hosts == app.hosts && reader.deviceName == "Zoë's iPhone")
  }

  @Test func theNameOfThisDevice() async {
    let vault = HostVault(defaults: defaults, secrets: secrets, systemName: "iPhone")
    #expect(vault.deviceName == "iPhone")
    let credentials = DeviceCredentials(token: "t", deviceName: { vault.deviceName }, deviceId: "d")
    vault.ownName = " Zoë's iPhone "
    #expect(vault.deviceName == "Zoë's iPhone" && self.vault().deviceName == "Zoë's iPhone")
    #expect(
      await credentials.headers.contains { $0 == ("x-portato-device-name", "Zo%C3%AB's%20iPhone") })
    vault.ownName = "  "
    #expect(vault.deviceName == "iPhone")
  }

  @Test func newsFromTheHost() {
    let vault = vault()
    _ = vault.save(host(), secrets: HostSecrets(token: "t", relay: nil))
    vault.learned(.reached(addresses: ["10.0.0.9", "10.0.0.2"], port: 9443), about: "h1", with: "t")
    vault.learned(.ping(ping(.route(route), name: "Desk")), about: "h1", with: "t")
    #expect(vault.hosts[0].addresses == ["10.0.0.9", "10.0.0.2"] && vault.hosts[0].port == 9443)
    #expect(vault.hosts[0].name == "Desk" && vault.hosts[0].deviceKind == "mac" && vault.hosts[0].hasRelay)
    #expect(secrets.read("h1") == HostSecrets(token: "t", relay: route))
    vault.learned(.ping(ping(.keep)), about: "h1", with: "t")
    #expect(secrets.read("h1")?.relay == route)
    vault.learned(.ping(ping(.none)), about: "h1", with: "t")
    #expect(secrets.read("h1") == HostSecrets(token: "t", relay: nil) && !vault.hosts[0].hasRelay)
    vault.learned(.ping(ping(.route(route))), about: "gone", with: "t")
    #expect(vault.hosts.count == 1 && secrets.read("gone") == nil)
  }

  /// The login keychain of a Mac, with a name that nothing else has. It can ask the person for a password, so it runs
  /// only on demand: `PORTATO_KEYCHAIN_TEST=1 swift test --filter theKeychainKeepsSecrets`.
  @Test(.enabled(if: ProcessInfo.processInfo.environment["PORTATO_KEYCHAIN_TEST"] != nil))
  func theKeychainKeepsSecrets() {
    let store = KeychainStore(service: "ai.mlxnode.test.\(UUID().uuidString)")
    let other = KeychainStore(service: "ai.mlxnode.test.\(UUID().uuidString)")
    defer {
      store.removeAll()
      other.removeAll()
    }
    #expect(store.read("h1") == nil)
    #expect(store.write(HostSecrets(token: "one", relay: nil), for: "h1"))
    #expect(store.write(HostSecrets(token: "two", relay: route), for: "h1"))
    #expect(store.write(HostSecrets(token: "three", relay: nil), for: "h2"))
    #expect(other.write(HostSecrets(token: "four", relay: nil), for: "h1"))
    #expect(store.read("h1") == HostSecrets(token: "two", relay: route) && store.read("h2")?.token == "three")
    #expect(store.update(HostSecrets(token: "two", relay: nil), for: "h1") && store.read("h1")?.relay == nil)
    #expect(!store.update(HostSecrets(token: "none", relay: nil), for: "h3") && store.read("h3") == nil)
    store.removeAll()
    #expect(store.read("h1") == nil && store.read("h2") == nil && other.read("h1")?.token == "four")
    other.remove("h1")
    #expect(other.read("h1") == nil)
  }
}

/// The app forgets a host right after an extension read its item.
private final class ForgettingStore: SecretStore {
  let forgets = Mutex(false)
  private let secrets: MemorySecretStore
  init(secrets: MemorySecretStore) { self.secrets = secrets }
  func read(_ hostId: String) -> HostSecrets? {
    defer { if forgets.withLock({ $0 }) { secrets.remove(hostId) } }
    return secrets.read(hostId)
  }
  func write(_ value: HostSecrets, for hostId: String) -> Bool { secrets.write(value, for: hostId) }
  func update(_ value: HostSecrets, for hostId: String) -> Bool { secrets.update(value, for: hostId) }
  func remove(_ hostId: String) { secrets.remove(hostId) }
  func removeAll() { secrets.removeAll() }
}

/// The Keychain before the first unlock: nothing can be read or changed, and items can still be removed.
private struct LockedStore: SecretStore {
  var secrets: MemorySecretStore
  var isLocked: Bool { true }
  func read(_ hostId: String) -> HostSecrets? { nil }
  func write(_ value: HostSecrets, for hostId: String) -> Bool { false }
  func update(_ value: HostSecrets, for hostId: String) -> Bool { false }
  func remove(_ hostId: String) { secrets.remove(hostId) }
  func removeAll() { secrets.removeAll() }
}
