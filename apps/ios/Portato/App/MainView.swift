import PortatoKit
import SwiftUI

/// The open host: Chat, Work and Engine.
struct MainView: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @State private var navigator = Navigator()

  var body: some View {
    tabs
      .environment(navigator)
      .sheet(isPresented: $navigator.isPairing) {
        PairView(vault: portato.vault, isFirstRun: false) { host in
          navigator.isPairing = false
          portato.open(host)
        }
      }
      .sheet(isPresented: $navigator.isSettingsOpen) { SettingsView(session: session) }
      #if DEBUG
        .onAppear { Demo.route(navigator) }
      #endif
  }

  private var tabs: some View {
    TabView(selection: $navigator.tab) {
      Tab("Chat", systemImage: "bubble.left.and.bubble.right", value: Navigator.Tab.chat) {
        ConversationList(session: session, mode: .chat)
      }
      .badge(session.waitingCount(.chat))
      Tab("Work", systemImage: "hammer", value: Navigator.Tab.work) {
        ConversationList(session: session, mode: .work)
      }
      .badge(session.waitingCount(.work))
      Tab("Engine", systemImage: "cpu", value: Navigator.Tab.engine) {
        EngineView(session: session)
      }
    }
    .tabBarMinimizeBehavior(.onScrollDown)
  }
}
