import PortatoKit
import SwiftUI

/// The web search and Gmail rows of the "+" menu. They are settings of the host, for all conversations.
struct HostToolsMenu: View {
  let session: HostSession
  let mode: ChatMode
  let openWeb: () -> Void
  let failed: (String) -> Void

  var body: some View {
    Button(action: openWeb) {
      Label("Web search", systemImage: "globe")
      Text(session.state?.web?.picked.map(WebWords.name) ?? "Off")
    }
    if mode != .personal { gmail }
  }

  private func act(_ action: @escaping () async throws(RemoteError) -> Void) {
    Task {
      do throws(RemoteError) { try await action() } catch { failed(error.message) }
    }
  }

  @ViewBuilder private var gmail: some View {
    let accounts = session.state?.gmail?.accounts ?? []
    let able = accounts.filter { $0.isConnected && $0.canRead }
    Toggle(
      isOn: Binding(get: { able.contains { $0.isOn(mode) } }) { isOn in
        act { () throws(RemoteError) in try await session.setGmail(isOn, in: mode) }
      }
    ) {
      Label("Gmail", systemImage: "envelope")
      if accounts.isEmpty {
        Text("Not connected. Connect it on the computer.")
      } else if !accounts.contains(where: \.isConnected) {
        Text("Access ended. Connect again on the computer.")
      } else if able.isEmpty {
        Text("No read access")
      } else {
        Text(able.count == 1 ? able[0].email : "\(able.count) accounts")
      }
    }
    .disabled(able.isEmpty)
  }
}

extension FolderCheck {
  /// Why the host does not take the folder.
  static func sentence(_ problem: String, _ name: String) -> String {
    switch problem {
    case "missing": "\(name) does not exist any more."
    case "not-directory": "\(name) is not a folder."
    case "unreadable": "\(name) cannot be read."
    case "root": "The top of the disk cannot be attached. Choose a folder inside it."
    case "home": "Your home folder cannot be attached. Choose a folder inside it."
    case "app-data": "\(name) holds app or agent data."
    default: "\(name) cannot be attached."
    }
  }
}
