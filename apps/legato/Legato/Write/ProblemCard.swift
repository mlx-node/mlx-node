import LegatoKit
import SwiftUI

/// Why the model gave no answer, and the way to the page that fixes it.
struct ProblemCard: View {
  let problem: WritingProblem
  /// See ``problemPages(_:again:)``.
  @Binding var page: ProblemPage?
  let again: () -> Void
  var close: (() -> Void)?

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Text(problem.title).font(.ui(.body, .medium)).frame(maxWidth: .infinity, alignment: .leading)
        if let close {
          Button(action: close) {
            LegatoIcon("xmark", size: 16).frame(width: 32, height: 32).contentShape(.rect)
          }
          .buttonStyle(.row)
          .accessibilityLabel("Close")
          .foregroundStyle(Theme.tertiary)
          .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 5 }
        }
      }
      Text(problem.adviceHere).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        .fixedSize(horizontal: false, vertical: true)
      Button(label, action: act)
        .buttonStyle(.portato(.primary, wide: false, scales: true))
        .padding(.top, 8)
    }
    .foregroundStyle(Theme.foreground)
  }

  private var label: String {
    switch problem {
    case .notSetUp: "Pick a model"
    case .needsConsent: "Read and allow"
    case .wrongKey: "Change the key"
    case .noCredit, .modelNotFound, .regionNotSupported: "Open the model page"
    case .notPaired: "Connect again"
    default: "Try again"
    }
  }

  private func act() {
    if let fix = problem.page { page = fix } else { again() }
  }
}

extension WritingProblem {
  /// ``advice`` for a page of the app: the words of the extensions send the person to the app, and here they are in it.
  var adviceHere: String {
    switch self {
    case .notSetUp: "Connect your computer or add an API key. Spelling and your own words work without it."
    case .needsConsent(let provider): "Read what \(provider.company) gets, and allow it."
    case .wrongKey: "Enter the key again."
    case .noCredit(let provider): "Add credit to your \(provider.company) account, or pick another model."
    case .modelNotFound, .regionNotSupported: "Pick another model."
    case .notPaired: "Connect the computer again."
    default: advice
    }
  }

  /// The page where the person can fix it. The list of the sources shows a key that the company refused as ready: its own
  /// page has the button that helps.
  fileprivate var page: ProblemPage? {
    switch self {
    case .needsConsent(let provider): .consent(provider)
    case .notPaired: .connect
    case .wrongKey(let provider), .modelNotFound(let provider, _): .model(provider)
    default: isFixedInApp ? .model(nil) : nil
    }
  }
}

/// What fixes the problem of a ``ProblemCard``.
enum ProblemPage: Hashable, Identifiable {
  /// The page of one source, or the list of all.
  case model(Provider?)
  case consent(Provider)
  /// A computer forgot this device.
  case connect
  var id: Self { self }
}

extension View {
  /// The pages of a ``ProblemCard``. They stand on a view that stays: the card goes as soon as the problem is over,
  /// and would take a page with it that the person still reads.
  func problemPages(_ page: Binding<ProblemPage?>, again: @escaping () -> Void) -> some View {
    sheet(item: page, onDismiss: again) { page in
      switch page {
      case .model(let provider): ModelSheet(provider: provider)
      case .consent(let provider): ConsentPage(provider: provider)
      case .connect: PairSheet()
      }
    }
  }
}
