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
          IconButton("Close", icon: "xmark", area: CGSize(width: 32, height: 32), action: close)
            .font(.ui(.footnote, .medium)).foregroundStyle(Theme.tertiary)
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
    case .notPaired: "Pair again"
    default: "Try again"
    }
  }

  private func act() {
    if case .needsConsent(let provider) = problem { page = .consent(provider) } else if problem.isFixedInApp {
      page = .model
    } else {
      again()
    }
  }
}

extension WritingProblem {
  /// ``advice`` for a page of the app: the words of the extensions send the person to the app, and here they are in it.
  var adviceHere: String {
    switch self {
    case .notSetUp: "Connect your computer or add an API key. Spelling and your own words work without it."
    case .needsConsent(let provider): "\(provider.name) gets the text that you check or rewrite, and nothing else."
    case .wrongKey: "Enter the key again."
    case .noCredit(let provider): "Add credit to your \(provider.company) account, or pick another model."
    case .modelNotFound, .regionNotSupported: "Pick another model."
    case .notPaired: "Pair the computer again."
    default: advice
    }
  }
}

/// What fixes the problem of a ``ProblemCard``.
enum ProblemPage: Hashable, Identifiable {
  case model, consent(Provider)
  var id: Self { self }
}

extension View {
  /// The pages of a ``ProblemCard``. They stand on a view that stays: the card goes as soon as the problem is over,
  /// and would take a page with it that the person still reads.
  func problemPages(_ page: Binding<ProblemPage?>, again: @escaping () -> Void) -> some View {
    sheet(item: page, onDismiss: again) { page in
      switch page {
      case .model: ModelSheet()
      case .consent(let provider): ConsentPage(provider: provider)
      }
    }
  }
}
