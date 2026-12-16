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

/// The open host in the toolbar, with the other hosts and the way to pair one more.
struct HostMenu: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @Environment(Navigator.self) private var navigator

  private var hosts: [SavedHost] {
    portato.vault.hosts.contains { $0.id == session.host.id } ? portato.vault.hosts : [session.host]
  }

  var body: some View {
    Menu {
      if session.isDemo {
        Section(session.host.name) {
          Button("Leave the demo", systemImage: "rectangle.portrait.and.arrow.right") { portato.leaveDemo() }
        }
      } else {
        Picker(session.link.word, selection: Binding(get: { session.host.id }, set: open)) {
          ForEach(hosts) { Label($0.name, systemImage: DeviceKind.icon($0.deviceKind)).tag($0.id) }
        }
        .pickerStyle(.inline)
        Button("Pair another computer", systemImage: "plus") { navigator.isPairing = true }
      }
    } label: {
      Image(systemName: DeviceKind.icon(session.host.deviceKind)).symbolRenderingMode(.monochrome)
        .overlay(alignment: .topTrailing) {
          Circle().fill(session.link.color).frame(width: 8, height: 8)
            .pulse(session.link == .connecting).offset(x: 5, y: -3)
        }
    }
    .accessibilityLabel("\(session.host.name), \(session.link.word)")
    .accessibilityHint(session.isDemo ? "Opens the way out of the demo" : "Opens the list of computers")
  }

  private func open(_ id: String) {
    if let host = hosts.first(where: { $0.id == id }) { portato.open(host) }
  }
}
