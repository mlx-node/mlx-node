import SwiftUI

/// The license of the icons that others drew.
struct LicensePage: View {
  /// The file has short lines, and a phone would break each of them once more.
  private let text = LicenseText.read("Lucide-ISC").components(separatedBy: "\n\n")
    .map { $0.split(separator: "\n").joined(separator: " ") }.joined(separator: "\n\n")

  var body: some View {
    GroupPage(title: "Licenses") {
      Text("Legato uses icons of Lucide.").foregroundStyle(Theme.secondary)
      Text(text)
        .font(.ui(.footnote)).lineSpacing(3).textSelection(.enabled)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(16)
        .card()
    }
  }
}
