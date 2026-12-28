import Foundation
import Security

/// The Keychain groups of the running app. Their names start with the team, which is known only at run time.
package enum KeychainGroup {
  /// The first group in the entitlements of the app: iOS puts an item without a group there, and the item tells the
  /// name.
  package static var own: String? {
    var probe: [CFString: Any] = [
      kSecClass: kSecClassGenericPassword, kSecAttrService: "si.portato.keychain-group", kSecAttrAccount: "own",
      kSecUseDataProtectionKeychain: true, kSecReturnAttributes: true,
    ]
    var item: CFTypeRef?
    var status = SecItemCopyMatching(probe as CFDictionary, &item)
    if status == errSecItemNotFound {
      probe[kSecValueData] = Data()
      probe[kSecAttrAccessible] = kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly
      status = SecItemAdd(probe as CFDictionary, &item)
    }
    guard status == errSecSuccess else { return nil }
    return (item as? [CFString: Any])?[kSecAttrAccessGroup] as? String
  }

  /// The group that Portato and Legato both have, and none of their extensions.
  package static var ofOurApps: String? {
    guard let own, let name = own.range(of: "ai.mlxnode.") else { return nil }
    return own[..<name.lowerBound] + "ai.mlxnode.apps"
  }
}
