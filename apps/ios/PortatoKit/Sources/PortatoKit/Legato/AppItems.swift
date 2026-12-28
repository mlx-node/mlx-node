import Foundation
import PortatoPush
import Security
import Synchronization

/// Opens the other app. A link has no data: each app looks into the Keychain when it comes to the front.
public enum AppLink {
  public static let portato = URL(string: "ai.mlxnode.ios://")
  public static let legato = URL(string: "ai.mlxnode.legato://")
}

/// Legato asks Portato on the same device for a computer.
struct AppRequest: Sendable, Codable, Equatable {
  static let legato = "legato"

  var id: String
  var app = Self.legato
  /// The id that the host gets from Legato. Portato has another one.
  var deviceId: String
  var date: Date

  /// The person tapped in Legato a moment ago. A clock that was set back leaves a date in the future.
  func isFresh(at now: Date) -> Bool { (-60...600).contains(now.timeIntervalSince(date)) }
}

/// What Portato leaves for the request with the same id.
struct AppGrant: Sendable, Codable, Equatable {
  var id: String
  var host: SavedHost
  var secrets: HostSecrets
}

/// Where Portato and Legato leave their items for each other: one request and one grant at most.
protocol AppItemStore: Sendable {
  var request: AppRequest? { get }
  var grant: AppGrant? { get }
  /// False when the item is not stored.
  func write(_ request: AppRequest) -> Bool
  func write(_ grant: AppGrant) -> Bool
  func removeRequest()
  func removeGrant()
}

enum AppItems {
  /// The two apps meet only on an iPhone or an iPad.
  static var ofThisDevice: any AppItemStore {
    #if os(iOS)
      AppKeychain()
    #else
      MemoryAppItems()
    #endif
  }
}

#if os(iOS)
  /// The Keychain group that only the two apps have. None of their extensions can read it.
  struct AppKeychain: AppItemStore {
    /// Not the service of ``KeychainStore``: a new install of an app clears that one in all groups of the app.
    private static let request = "si.portato.app-request", grant = "si.portato.app-grant"

    var request: AppRequest? { read(Self.request) }
    var grant: AppGrant? { read(Self.grant) }
    func write(_ request: AppRequest) -> Bool { write(request, as: Self.request) }
    func write(_ grant: AppGrant) -> Bool { write(grant, as: Self.grant) }
    func removeRequest() { remove(Self.request) }
    func removeGrant() { remove(Self.grant) }

    /// With the group: without it, iOS also looks into the ones that an extension can write to.
    private func query(_ service: String) -> [CFString: Any]? {
      guard let group = KeychainGroup.ofOurApps else { return nil }
      return [
        kSecClass: kSecClassGenericPassword, kSecAttrService: service, kSecAttrAccount: AppRequest.legato,
        kSecAttrAccessGroup: group, kSecUseDataProtectionKeychain: true,
      ]
    }

    private func read<Item: Decodable>(_ service: String) -> Item? {
      guard var query = query(service) else { return nil }
      query[kSecReturnData] = true
      var found: CFTypeRef?
      guard SecItemCopyMatching(query as CFDictionary, &found) == errSecSuccess, let data = found as? Data else {
        return nil
      }
      if let item = try? JSONDecoder().decode(Item.self, from: data) { return item }
      // Another version of the other app wrote it. Nobody else removes it.
      remove(service)
      return nil
    }

    private func write(_ item: some Encodable, as service: String) -> Bool {
      guard var new = query(service), let data = try? JSONEncoder().encode(item) else { return false }
      remove(service)
      new[kSecValueData] = data
      new[kSecAttrAccessible] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
      new[kSecAttrSynchronizable] = false
      return SecItemAdd(new as CFDictionary, nil) == errSecSuccess
    }

    private func remove(_ service: String) { if let query = query(service) { SecItemDelete(query as CFDictionary) } }
  }
#endif

final class MemoryAppItems: AppItemStore {
  private let items = Mutex<(request: AppRequest?, grant: AppGrant?)>((nil, nil))

  var request: AppRequest? { items.withLock { $0.request } }
  var grant: AppGrant? { items.withLock { $0.grant } }
  func write(_ request: AppRequest) -> Bool {
    items.withLock { $0.request = request }
    return true
  }
  func write(_ grant: AppGrant) -> Bool {
    items.withLock { $0.grant = grant }
    return true
  }
  func removeRequest() { items.withLock { $0.request = nil } }
  func removeGrant() { items.withLock { $0.grant = nil } }
}
