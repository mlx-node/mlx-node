import Foundation

/// How Legato gets the models of a computer that Portato on this device is paired with: it leaves a request, opens
/// Portato, and later takes what Portato left.
@MainActor
public final class PortatoAccess {
  private let vault: HostVault
  private let defaults: UserDefaults
  private let items: any AppItemStore
  private static let requestKey = "portatoRequest"

  /// `defaults` are those of the app alone. They go away with the app, and the Keychain does not: a grant for an
  /// earlier install then has no request.
  public convenience init(vault: HostVault, defaults: UserDefaults = .standard) {
    self.init(vault: vault, defaults: defaults, items: AppItems.ofThisDevice)
  }

  init(vault: HostVault, defaults: UserDefaults, items: any AppItemStore) {
    self.vault = vault
    self.defaults = defaults
    self.items = items
  }

  /// Leaves a request in the place of an older one. False when the Keychain does not take it.
  public func ask() -> Bool {
    guard !vault.isReadOnly else { return false }
    let request = AppRequest(id: HostProof.randomHex(bytes: 16), deviceId: vault.deviceId, date: .now)
    guard items.write(request) else { return false }
    defaults.set(request.id, forKey: Self.requestKey)
    return true
  }

  /// Takes the answer to the last request into the vault. Nil when there is none.
  public func take() -> SavedHost? {
    guard !vault.isReadOnly, let grant = items.grant else { return nil }
    guard grant.id == defaults.string(forKey: Self.requestKey) else {
      items.removeGrant()
      return nil
    }
    // A grant that the vault could not store stays for the next look.
    guard vault.save(grant.host, secrets: grant.secrets) else { return nil }
    items.removeGrant()
    defaults.set(nil, forKey: Self.requestKey)
    return grant.host
  }

  /// The person paired in another way. A key that Portato gets after that would end this pairing on the computer.
  public func withdraw() {
    guard !vault.isReadOnly, defaults.string(forKey: Self.requestKey) != nil else { return }
    items.removeRequest()
    defaults.set(nil, forKey: Self.requestKey)
  }
}
