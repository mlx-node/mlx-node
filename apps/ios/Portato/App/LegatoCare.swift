import PortatoKit
import SwiftUI

/// Looks for the question of Legato when the app comes to the front, and shows it above everything else.
struct LegatoCare: ViewModifier {
  let portato: Portato
  @Environment(\.scenePhase) private var phase

  func body(content: Content) -> some View {
    let access = portato.legato
    content
      .onOpenURL { _ in look() }
      .onChange(of: phase, initial: true) {
        guard phase == .active else { return }
        look()
        // An iPad can show another window of this app than the one with the question.
        if access.stage != nil { LegatoWindow.show(access) }
      }
      // The end of the first pairing, too.
      .onChange(of: portato.session?.id) { look() }
      .onChange(of: access.stage != nil) { _, asks in if asks { LegatoWindow.show(access) } }
  }

  private func look() {
    // The pairing page, or the demo. Its last step opens a session.
    guard let session = portato.session, !session.isDemo else { return }
    portato.legato.look(open: session.id)
  }
}

/// SwiftUI shows no second sheet over an open one. In a window of its own, the question closes nothing: a sheet below it
/// can have a text that is not saved.
@MainActor private enum LegatoWindow {
  private static var window: UIWindow?

  static func show(_ access: LegatoAccess) {
    let scenes = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }
    guard window?.windowScene?.activationState != .foregroundActive,
      let scene = scenes.first(where: { $0.activationState == .foregroundActive }) ?? scenes.first,
      window?.windowScene !== scene
    else { return }
    end()
    let page = UIHostingController(rootView: LegatoQuestion(access: access, end: end))
    page.view.backgroundColor = .clear
    let new = UIWindow(windowScene: scene)
    new.windowLevel = .alert
    new.rootViewController = page
    new.makeKeyAndVisible()
    window = new
  }

  private static func end() {
    window?.isHidden = true
    window = nil
  }
}

private struct LegatoQuestion: View {
  let access: LegatoAccess
  let end: () -> Void
  @State private var isReady = false

  var body: some View {
    // A drag down sets it, and ends the question before `onDismiss`: a window that stays takes each touch of the app.
    let isOpen = Binding(get: { isReady && access.stage != nil }, set: { if !$0 { access.decline() } })
    Color.clear
      .onAppear { if access.stage == nil { end() } else { isReady = true } }
      .sheet(isPresented: isOpen, onDismiss: { if access.stage == nil { end() } }) {
        LegatoSheet(
          stage: access.stage, hosts: access.hosts, host: access.host, pick: access.pick,
          allow: { access.allow(openLegato: openLegato) }, close: access.decline)
      }
  }

  private func openLegato() async -> Bool {
    guard let url = AppLink.legato else { return false }
    return await UIApplication.shared.open(url)
  }
}
