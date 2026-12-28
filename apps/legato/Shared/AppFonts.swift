import CoreText
import Foundation

/// The font files are in the app only. An extension lies in a folder of the app, so it reads them from there.
nonisolated enum AppFonts {
  /// Call it before the first view of an extension.
  static func register() {
    let app = Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent()
    let files = try? FileManager.default.contentsOfDirectory(at: app, includingPropertiesForKeys: nil)
    let fonts = (files ?? []).filter { $0.pathExtension == "ttf" }
    CTFontManagerRegisterFontURLs(fonts as CFArray, .process, true, nil)
  }
}
