import Foundation
import Security
import Synchronization

/// What the Keychain holds for one host.
struct HostSecrets: Sendable, Codable, Equatable {
  var token: String
  var relay: RelayRoute?
}

protocol SecretStore: Sendable {
  func read(_ hostId: String) -> HostSecrets?
  /// False when the secrets are not stored.
  func write(_ secrets: HostSecrets, for hostId: String) -> Bool
  func remove(_ hostId: String)
  func removeAll()
}

extension SecretStore {
  /// No host has this id: a host id is 32 hex digits.
  private var ownId: String { "device-id" }

  /// The id of this device, kept here because a backup never brings these items to another device.
  var deviceId: String? { read(ownId)?.token }
  func write(deviceId: String) { _ = write(HostSecrets(token: deviceId, relay: nil), for: ownId) }
}

/// Generic passwords that stay on this device.
struct KeychainStore: SecretStore {
  private static let service = "si.portato.paired-host"

  private func query(_ hostId: String? = nil) -> [CFString: Any] {
    var query: [CFString: Any] = [
      kSecClass: kSecClassGenericPassword, kSecAttrService: Self.service, kSecUseDataProtectionKeychain: true,
    ]
    if let hostId { query[kSecAttrAccount] = hostId }
    return query
  }

  func read(_ hostId: String) -> HostSecrets? {
    var query = query(hostId)
    query[kSecReturnData] = true
    var item: CFTypeRef?
    guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess, let data = item as? Data else {
      return nil
    }
    return try? JSONDecoder().decode(HostSecrets.self, from: data)
  }

  func write(_ secrets: HostSecrets, for hostId: String) -> Bool {
    guard let data = try? JSONEncoder().encode(secrets) else { return false }
    let values: [CFString: Any] = [
      kSecValueData: data, kSecAttrAccessible: kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly,
    ]
    let status = SecItemUpdate(query(hostId) as CFDictionary, values as CFDictionary)
    guard status == errSecItemNotFound else { return status == errSecSuccess }
    var item = query(hostId).merging(values) { $1 }
    item[kSecAttrSynchronizable] = false
    return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
  }

  func remove(_ hostId: String) { SecItemDelete(query(hostId) as CFDictionary) }
  func removeAll() { SecItemDelete(query() as CFDictionary) }
}

final class MemorySecretStore: SecretStore {
  private let secrets = Mutex<[String: HostSecrets]>([:])

  func read(_ hostId: String) -> HostSecrets? { secrets.withLock { $0[hostId] } }
  func write(_ value: HostSecrets, for hostId: String) -> Bool {
    secrets.withLock { $0[hostId] = value }
    return true
  }
  func remove(_ hostId: String) { secrets.withLock { $0[hostId] = nil } }
  func removeAll() { secrets.withLock { $0 = [:] } }
}
