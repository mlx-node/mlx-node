import AppIntents
import LegatoKit
import SwiftUI

@main
struct LegatoApp: App {
  @State private var app: AppModel

  init() {
    BarFonts.set()
    Keyboard.returnMakesNewLine()
    #if DEBUG
      DebugEngine.set()
      let model = Demo.app() ?? .live()
    #else
      let model = AppModel.live()
    #endif
    _app = State(initialValue: model)
    // Siri and Shortcuts can start the app without a window, so the intents get their engine here.
    AppDependencyManager.shared.add(dependency: model)
  }

  var body: some Scene {
    WindowGroup {
      Group {
        #if DEBUG
          if Demo.isPairing { DemoPairView() } else if Demo.isSheet { DemoTextSheet() } else { RootView() }
        #else
          RootView()
        #endif
      }
      .environment(app)
    }
  }
}
