import PortatoKit
import SwiftUI

@main
struct PortatoApp: App {
  #if DEBUG
    @State private var portato = Demo.isOn ? Demo.portato() : Portato()
  #else
    @State private var portato = Portato()
  #endif

  init() { BarFonts.set() }

  var body: some Scene {
    WindowGroup {
      RootView().environment(portato)
    }
  }
}
