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
    .onReceive(NotificationCenter.default.publisher(for: Self.unlock)) { _ in begin() }
    .onOpenURL { app.open($0) }
    .onChange(of: phase) { _, phase in
      switch phase {
      case .active:
        begin()
        app.refresh()
        // The app alone may store the relay that a computer names in its answer: the extensions only read.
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
