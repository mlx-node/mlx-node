import Foundation
import Security
import Synchronization

/// What the Keychain holds for one host.
struct HostSecrets: Sendable, Codable, Equatable {
  var token: String
  var relay: RelayRoute?

  /// The new token in the answer to a pairing. Nil when it cannot stand in a header.
  static func token(in answer: JSON) -> String? {
    answer.deviceToken.string.flatMap { $0.isEmpty || $0.contains(where: \.isWhitespace) ? nil : $0 }
  }
}

protocol SecretStore: Sendable {
  func read(_ hostId: String) -> HostSecrets?
  /// False when the secrets are not stored.
  func write(_ secrets: HostSecrets, for hostId: String) -> Bool
  /// Changes the secrets of a host that has some, and never makes an item. False when nothing changed.
  func update(_ secrets: HostSecrets, for hostId: String) -> Bool
  func remove(_ hostId: String)
  func removeAll()
  /// The device was not unlocked since its restart. It has items that nobody can read yet.
  var isLocked: Bool { get }
}

extension SecretStore {
  var isLocked: Bool { false }

  /// No host has this id: a host id is 32 hex digits.
  private var ownId: String { "device-id" }

  /// The id of this device, kept here because a backup never brings these items to another device.
  var deviceId: String? { read(ownId)?.token }
  func write(deviceId: String) { _ = write(HostSecrets(token: deviceId, relay: nil), for: ownId) }
}

/// Generic passwords that stay on this device.
///
/// On a Mac they are in the login keychain. The other one takes items only from an app with a provisioning profile, and
/// without one it refuses each write.
struct KeychainStore: SecretStore {
  static let standardService = "si.portato.paired-host"
  /// All apps of a Mac share the login keychain, so there each app needs a name of its own: ``removeAll()`` removes
  /// everything with this name.
  var service = Self.standardService

  private func query(_ hostId: String? = nil) -> [CFString: Any] {
    var query: [CFString: Any] = [kSecClass: kSecClassGenericPassword, kSecAttrService: service]
    #if !os(macOS)
      query[kSecUseDataProtectionKeychain] = true
    #endif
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

  #if !os(macOS)
    var isLocked: Bool {
      var query = query()
      query[kSecReturnData] = true
      return SecItemCopyMatching(query as CFDictionary, nil) == errSecInteractionNotAllowed
    }
  #endif

  private func values(_ secrets: HostSecrets) -> [CFString: Any]? {
    guard let data = try? JSONEncoder().encode(secrets) else { return nil }
    var values: [CFString: Any] = [kSecValueData: data]
    #if !os(macOS)
      values[kSecAttrAccessible] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
    #endif
    return values
  }

  func update(_ secrets: HostSecrets, for hostId: String) -> Bool {
    guard let values = values(secrets) else { return false }
    return SecItemUpdate(query(hostId) as CFDictionary, values as CFDictionary) == errSecSuccess
  }

  func write(_ secrets: HostSecrets, for hostId: String) -> Bool {
    guard let values = values(secrets) else { return false }
    let status = SecItemUpdate(query(hostId) as CFDictionary, values as CFDictionary)
    guard status == errSecItemNotFound else { return status == errSecSuccess }
    var item = query(hostId).merging(values) { $1 }
    item[kSecAttrSynchronizable] = false
    return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
  }

  func remove(_ hostId: String) { SecItemDelete(query(hostId) as CFDictionary) }

  func removeAll() {
    var query = query()
    #if os(macOS)
      // Without it, the login keychain removes only the first one. iOS refuses the field.
      query[kSecMatchLimit] = kSecMatchLimitAll
    #endif
    SecItemDelete(query as CFDictionary)
  }
}

final class MemorySecretStore: SecretStore {
  private let secrets = Mutex<[String: HostSecrets]>([:])

  func read(_ hostId: String) -> HostSecrets? { secrets.withLock { $0[hostId] } }
  func write(_ value: HostSecrets, for hostId: String) -> Bool {
    secrets.withLock { $0[hostId] = value }
    return true
  }
  func update(_ value: HostSecrets, for hostId: String) -> Bool {
    secrets.withLock { secrets in
      guard secrets[hostId] != nil else { return false }
      secrets[hostId] = value
      return true
    }
  }
  func remove(_ hostId: String) { secrets.withLock { $0[hostId] = nil } }
  func removeAll() { secrets.withLock { $0 = [:] } }
}
