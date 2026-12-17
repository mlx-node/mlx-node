import Foundation
import Security

/// The key of one paired computer. Only this device and that computer have it.
public struct PushKey: Sendable, Equatable {
  public var host: String
  /// 32 random bytes.
  public var bytes: Data

  public init(host: String, bytes: Data) {
    self.host = host
    self.bytes = bytes
  }
}

public protocol PushKeyStore: Sendable {
  func all() -> [PushKey]
  /// False when the key is not stored.
  func write(_ key: PushKey) -> Bool
  func remove(host: String)
}

/// The keys in the Keychain group that the app shares with the notification service extension.
public struct PushKeychain: PushKeyStore {
  private static let service = "si.portato.push-key"

  public init() {}

  private static func query(_ host: String? = nil, service: String = service) -> [CFString: Any] {
    var query: [CFString: Any] = [
      kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecUseDataProtectionKeychain: true,
    ]
    if let host { query[kSecAttrAccount] = host }
    return query
  }

  public func all() -> [PushKey] {
    var query = Self.query()
    query[kSecMatchLimit] = kSecMatchLimitAll
    query[kSecReturnAttributes] = true
    query[kSecReturnData] = true
    var items: CFTypeRef?
    guard SecItemCopyMatching(query as CFDictionary, &items) == errSecSuccess, let items = items as? [[CFString: Any]]
    else { return [] }
    return items.compactMap { item in
      guard let host = item[kSecAttrAccount] as? String, let bytes = item[kSecValueData] as? Data else { return nil }
      return PushKey(host: host, bytes: bytes)
    }
  }

  /// For the app only: the extension does not have the group that ``sharedGroup()`` starts from.
  public func write(_ key: PushKey) -> Bool {
    guard let group = Self.sharedGroup() else { return false }
    remove(host: key.host)
    var item = Self.query(key.host)
    item[kSecAttrAccessGroup] = group
    item[kSecValueData] = key.bytes
    item[kSecAttrAccessible] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
    item[kSecAttrSynchronizable] = false
    return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
  }

  public func remove(host: String) { SecItemDelete(Self.query(host) as CFDictionary) }

  /// `<team>.ai.mlxnode.ios.push`. The app's own group is the first in its entitlements, so iOS puts an item without a
  /// group there, and the item tells the team.
  private static func sharedGroup() -> String? {
    var probe = query("own", service: "si.portato.keychain-group")
    probe[kSecReturnAttributes] = true
    var item: CFTypeRef?
    var status = SecItemCopyMatching(probe as CFDictionary, &item)
    if status == errSecItemNotFound {
      probe[kSecValueData] = Data()
      probe[kSecAttrAccessible] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
      status = SecItemAdd(probe as CFDictionary, &item)
    }
    guard status == errSecSuccess, let own = (item as? [CFString: Any])?[kSecAttrAccessGroup] as? String else {
      return nil
    }
    return own + ".push"
  }
}
