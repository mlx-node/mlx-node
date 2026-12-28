import Foundation
import Observation
import Security

/// The API keys, for this device only. On the iPhone, the app and its extensions share them through the first group of
/// `keychain-access-groups`. On a Mac they are in the login keychain. A key is never in the settings, in a log or in
/// iCloud.
@MainActor @Observable
public final class KeyVault {
  private var known: Set<Provider> = []
  @ObservationIgnored private let store: any KeyStore

  public convenience init() { self.init(store: KeychainKeys()) }

  init(store: any KeyStore) {
    self.store = store
    reload()
  }

  /// Keeps the keys in memory, for a test or a preview.
  public static func memory(_ keys: [Provider: String] = [:]) -> KeyVault { KeyVault(store: MemoryKeys(keys)) }

  public func has(_ provider: Provider) -> Bool { known.contains(provider) }

  public func read(_ provider: Provider) -> String? { store.read(provider.rawValue) }

  /// False when the key is not stored.
  @discardableResult
  public func write(_ key: String, for provider: Provider) -> Bool {
    guard !key.isEmpty, store.write(key, for: provider.rawValue) else { return false }
    known.insert(provider)
    return true
  }

  public func remove(_ provider: Provider) {
    store.remove(provider.rawValue)
    known.remove(provider)
  }

  /// Looks again for keys that another process wrote or removed.
  public func reload() {
    let now = Set(Provider.allCases.filter { $0.needsKey && store.has($0.rawValue) })
    if now != known { known = now }
  }
}

@MainActor
protocol KeyStore: AnyObject {
  func has(_ name: String) -> Bool
  func read(_ name: String) -> String?
  func write(_ key: String, for name: String) -> Bool
  func remove(_ name: String)
}

extension KeyStore {
  func has(_ name: String) -> Bool { read(name) != nil }
}

private final class MemoryKeys: KeyStore {
  private var keys: [String: String]
  init(_ keys: [Provider: String]) {
    self.keys = Dictionary(uniqueKeysWithValues: keys.map { ($0.key.rawValue, $0.value) })
  }
  func read(_ name: String) -> String? { keys[name] }
  func write(_ key: String, for name: String) -> Bool {
    keys[name] = key
    return true
  }
  func remove(_ name: String) { keys[name] = nil }
}

/// Generic passwords. The data protection keychain takes items only from an app with a provisioning profile, and the
/// Mac app has none, so there they are in the login keychain.
final class KeychainKeys: KeyStore {
  private let service: String
  init(service: String = "ai.mlxnode.legato.api-key") { self.service = service }

  private func query(_ name: String) -> [CFString: Any] {
    var query: [CFString: Any] = [
      kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: name,
      kSecAttrSynchronizable: false,
    ]
    #if !os(macOS)
      query[kSecUseDataProtectionKeychain] = true
    #endif
    return query
  }

  #if os(macOS)
    /// Without the key itself: to read it, macOS can ask the person for the password of the keychain.
    func has(_ name: String) -> Bool { SecItemCopyMatching(query(name) as CFDictionary, nil) == errSecSuccess }
  #endif

  func read(_ name: String) -> String? {
    var query = query(name)
    query[kSecReturnData] = true
    var item: CFTypeRef?
    guard SecItemCopyMatching(query as CFDictionary, &item) == errSecSuccess, let data = item as? Data else {
      return nil
    }
    return String(data: data, encoding: .utf8)
  }

  func write(_ key: String, for name: String) -> Bool {
    var values: [CFString: Any] = [kSecValueData: Data(key.utf8)]
    #if !os(macOS)
      values[kSecAttrAccessible] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
    #endif
    let status = SecItemUpdate(query(name) as CFDictionary, values as CFDictionary)
    guard status == errSecItemNotFound else { return status == errSecSuccess }
    #if os(macOS)
      // The name in Keychain Access, and in the question of the system.
      values[kSecAttrLabel] = "Legato"
    #endif
    return SecItemAdd(query(name).merging(values) { $1 } as CFDictionary, nil) == errSecSuccess
  }

  func remove(_ name: String) { SecItemDelete(query(name) as CFDictionary) }
}
