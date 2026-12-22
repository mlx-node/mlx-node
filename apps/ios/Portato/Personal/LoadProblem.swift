import SwiftUI

/// A list or a page that did not come, with the reason.
struct LoadProblem: View {
  /// `Today did not load`
  let title: String
  let text: String
  let again: () -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      ProblemLine(text: "\(title). \(text)")
      Button(action: again) {
        Text("Try again").font(.ui(.footnote, .medium)).frame(minWidth: 44, minHeight: 44).contentShape(.rect)
      }
      .buttonStyle(.row)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}
