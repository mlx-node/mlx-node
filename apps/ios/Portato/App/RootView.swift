import PortatoKit
import SwiftUI

/// The pairing screen without a host, else the open host.
struct RootView: View {
  @Environment(Portato.self) private var portato
  @Environment(\.scenePhase) private var phase
  @State private var wasInBackground = false
  @State private var navigators = Navigators()

  var body: some View {
    ZStack {
      Theme.background.ignoresSafeArea()
      content
    }
    .font(.ui(.body))
    .foregroundStyle(Theme.foreground)
    .tint(Theme.foreground)
    .motion(Motion.smooth, value: portato.session.map(ObjectIdentifier.init))
    .onChange(of: portato.vault.hosts.map(\.id)) { _, hosts in navigators.keep(hosts) }
    .onChange(of: portato.session?.isDemo == true) { _, isDemo in
      if !isDemo { navigators.keep(portato.vault.hosts.map(\.id)) }
    }
    .onChange(of: phase) { _, phase in
      switch phase {
      case .background:
        wasInBackground = true
        let time = BackgroundTime()
        Task {
          await portato.enterBackground()
          time.end()
        }
      case .active where wasInBackground:
        wasInBackground = false
        Task { await portato.enterForeground() }
      default: break
      }
    }
    .modifier(NotificationCare(portato: portato, navigators: navigators))
    .modifier(LegatoCare(portato: portato, navigators: navigators))
    .modifier(KeepAwake(session: portato.session))
    .foldsKeyboard()
  }

  @ViewBuilder private var content: some View {
    #if DEBUG
      if let stage = Demo.pairing {
        DemoPairView(stage: stage)
      } else if Demo.isLegato {
        DemoLegatoView()
      } else {
        host
      }
    #else
      host
    #endif
  }

  @ViewBuilder private var host: some View {
    if let session = portato.session {
      // A new pairing with the same computer is a new session with the same id.
      MainView(session: session, navigator: navigators.of(session)).id(ObjectIdentifier(session)).transition(.opacity)
        .environment(\.isDemo, session.isDemo)
    } else {
      PairView(vault: portato.vault, isFirstRun: true, tryDemo: openDemo) { portato.open($0) }.transition(.opacity)
    }
  }

  private func openDemo() {
    portato.openDemo(picture: UIImage(named: "Mascot")?.jpegData(compressionQuality: 0.8) ?? Data())
  }
}

/// Keeps the app running after it left the screen, until ``end()`` or until iOS takes the time back: a message that was
/// just sent waits for its answer.
private final class BackgroundTime {
  private var id = UIBackgroundTaskIdentifier.invalid

  init() { id = UIApplication.shared.beginBackgroundTask { [weak self] in self?.end() } }

  func end() {
    guard id != .invalid else { return }
    UIApplication.shared.endBackgroundTask(id)
    id = .invalid
  }
}
