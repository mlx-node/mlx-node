import AppIntents
import SwiftUI

struct RootView: View {
  @Environment(AppModel.self) private var app
  @Environment(\.scenePhase) private var phase
  private static let unlock = UIApplication.protectedDataDidBecomeAvailableNotification

  var body: some View {
    @Bindable var app = app
    TabView(selection: $app.tab) {
      Tab("Write", systemImage: "pencil.line", value: .write) { WritePage() }
      Tab("Actions", systemImage: "wand.and.stars", value: .actions) { ActionsPage() }
      Tab("Words", systemImage: "character.book.closed", value: .words) { WordsPage() }
      Tab("Settings", systemImage: "gearshape", value: .settings) { SettingsPage() }
    }
    .tabViewStyle(.sidebarAdaptable)
    .tint(Theme.foreground)
    .foregroundStyle(Theme.foreground)
    .foldsKeyboard()
    .fullScreenCover(item: $app.setupStep) { step in
      SetupView(start: step, isFirstRun: !app.setup.isFirstRunOver) {
        app.setup.endFirstRun()
        app.setupStep = nil
      }
    }
    .onAppear(perform: begin)
    .onOpenURL { _ in app.lookAtPortato() }
    .onReceive(NotificationCenter.default.publisher(for: Self.unlock)) { _ in begin() }
    .onChange(of: phase) { _, phase in
      switch phase {
      case .active:
        begin()
        app.refresh()
        app.lookAtPortato()
        // A paired computer names its relay in the answer, for the next time away from home.
        app.engine.warmUp()
        // The files are closed while the device is locked.
        app.drafts.reload()
      case .background: LegatoShortcuts.updateAppShortcutParameters()
      default: break
      }
    }
  }

  private func begin() { app.begin(isUnlocked: UIApplication.shared.isProtectedDataAvailable) }
}
