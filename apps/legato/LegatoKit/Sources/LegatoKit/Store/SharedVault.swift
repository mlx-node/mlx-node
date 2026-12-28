import Foundation
import PortatoKit

extension HostVault {
  /// The paired computers of Legato. The app reads and writes them. An extension must pass `isReadOnly: true`: a
  /// keyboard without Full Access finds an empty app group, and to the app's own vault that is a new install.
  public static func legato(isReadOnly: Bool = false) -> HostVault {
    #if os(macOS)
      HostVault(
        defaults: .standard, deviceNameSuffix: " (Legato)", keychainService: "ai.mlxnode.legato.paired-host",
        isReadOnly: isReadOnly)
    #else
      HostVault(
        defaults: UserDefaults(suiteName: LegatoGroup.id) ?? .standard, deviceNameSuffix: " (Legato)",
        isReadOnly: isReadOnly)
    #endif
  }
}
