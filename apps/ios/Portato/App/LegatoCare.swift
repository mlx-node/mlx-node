import PortatoKit
import SwiftUI

/// Looks for the question of Legato when the app comes to the front, and shows it above everything else.
struct LegatoCare: ViewModifier {
  let portato: Portato
  let navigators: Navigators
  @State private var isOpen = false
  @Environment(\.scenePhase) private var phase

  func body(content: Content) -> some View {
    let access = portato.legato
    content
      .onOpenURL { _ in look() }
      .onChange(of: phase, initial: true) { if phase == .active { look() } }
      // The end of the first pairing, too.
      .onChange(of: portato.session?.id) { look() }
      .onChange(of: access.stage != nil) { _, asks in if asks { show() } else { isOpen = false } }
      // Also for a drag down.
      .onChange(of: isOpen) { if !isOpen { access.decline() } }
      .sheet(isPresented: $isOpen) {
        LegatoSheet(
          stage: access.stage, hosts: access.hosts, host: access.host, pick: access.pick,
          allow: { access.allow(openLegato: openLegato) }, close: access.decline)
      }
  }

  private func look() {
    // The pairing page, or the demo. Its last step opens a session.
    guard let session = portato.session, !session.isDemo else { return }
    portato.legato.look(open: session.id)
  }

  private func show() {
    if let session = portato.session { navigators.of(session).uncover() }
    // The sheets, alerts and pickers of the pages stay. SwiftUI shows no second sheet over one of them.
    let windows = UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.keyWindow }
    let covered = windows.compactMap(\.rootViewController).first { $0.presentedViewController != nil }
    guard let covered else { return isOpen = true }
    covered.dismiss(animated: true) { isOpen = portato.legato.stage != nil }
  }

  private func openLegato() async -> Bool {
    guard let url = AppLink.legato else { return false }
    return await UIApplication.shared.open(url)
  }
}
