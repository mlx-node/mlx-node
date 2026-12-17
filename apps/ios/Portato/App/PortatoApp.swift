import PortatoKit
import SwiftUI

@main
struct PortatoApp: App {
  @UIApplicationDelegateAdaptor private var delegate: AppDelegate

  init() { BarFonts.set() }

  var body: some Scene {
    WindowGroup {
      RootView().environment(delegate.portato).environment(delegate.notifications)
    }
  }
}
