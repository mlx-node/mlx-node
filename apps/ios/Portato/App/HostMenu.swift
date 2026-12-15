import PortatoKit
import SwiftUI

extension LinkState {
  var word: String {
    switch self {
    case .online: "Connected"
    case .connecting: "Connecting"
    case .offline: "Not connected"
    }
  }
  var color: Color {
    switch self {
    case .online: Theme.success
    case .connecting: Theme.warning
    case .offline: Theme.tertiary
    }
  }
}

/// The open host's name in the toolbar, with the other hosts, pairing and the settings.
struct HostMenu: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @Environment(Navigator.self) private var navigator

  private var hosts: [SavedHost] {
    portato.vault.hosts.contains { $0.id == session.host.id } ? portato.vault.hosts : [session.host]
  }

  var body: some View {
    Menu {
      Picker("Computer", selection: Binding(get: { session.host.id }, set: open)) {
        ForEach(hosts) { Text($0.name).tag($0.id) }
      }
      Section {
        Button("Pair another computer", systemImage: "plus") { navigator.isPairing = true }
        Button("Settings", systemImage: "gearshape") { navigator.isSettingsOpen = true }
      }
    } label: {
      HStack(alignment: .firstTextBaseline, spacing: 7) {
        StatusDot(color: session.link.color, isPulsing: session.link == .connecting)
        Text(session.host.name).font(.subheadline.weight(.medium)).lineLimit(1).frame(maxWidth: 170)
          .fixedSize()
        Image(systemName: "chevron.down").font(.caption2.weight(.semibold)).foregroundStyle(Theme.tertiary)
      }
      .foregroundStyle(Theme.foreground)
      .padding(.horizontal, 6)
    }
    .accessibilityLabel("\(session.host.name), \(session.link.word)")
    .accessibilityHint("Opens the list of computers")
  }

  private func open(_ id: String) {
    if let host = hosts.first(where: { $0.id == id }) { portato.open(host) }
  }
}
