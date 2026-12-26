import AppKit

/// AppKit starts the app, and not a SwiftUI scene: a scene opens a window at launch, and nobody can open the settings
/// of a menu bar app through it from code.
@main
enum LegatoMacApp {
  static func main() {
    let delegate = AppDelegate()
    NSApplication.shared.delegate = delegate
    withExtendedLifetime(delegate) { NSApplication.shared.run() }
  }
}
