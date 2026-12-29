import Foundation

/// The license of something that others made. Its file comes with the app.
enum LicenseText {
  static func read(_ file: String) -> String {
    Bundle.main.url(forResource: file, withExtension: "txt").flatMap { try? String(contentsOf: $0, encoding: .utf8) }
      ?? "This text is missing. You find it with the source of Legato."
  }
}
