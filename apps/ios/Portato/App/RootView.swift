import PortatoKit
import SwiftUI

/// The pairing screen without a host, else the open host.
struct RootView: View {
  @Environment(Portato.self) private var portato
  @Environment(\.scenePhase) private var phase
  @State private var wasInBackground = false

  var body: some View {
    ZStack {
      Theme.background.ignoresSafeArea()
      content
    }
    .font(.ui(.body))
    .foregroundStyle(Theme.foreground)
    .tint(Theme.foreground)
    .motion(Motion.smooth, value: portato.session?.id)
    .onChange(of: phase) { _, phase in
      switch phase {
      case .background:
        wasInBackground = true
        Task { await portato.enterBackground() }
      case .active where wasInBackground:
        wasInBackground = false
        Task { await portato.enterForeground() }
      default: break
      }
    }
  }

  @ViewBuilder private var content: some View {
    #if DEBUG
      if let stage = Demo.pairing {
        DemoPairView(stage: stage)
      } else {
        host
      }
    #else
      host
    #endif
  }

  @ViewBuilder private var host: some View {
    if let session = portato.session {
      MainView(session: session).id(session.id).transition(.opacity)
    } else {
      PairView(vault: portato.vault, isFirstRun: true) { portato.open($0) }.transition(.opacity)
    }
  }
}
