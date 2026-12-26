import SwiftUI

/// What is still missing, on the Write page until all of it is done.
struct SetupCard: View {
  let step: SetupStep
  @Environment(AppModel.self) private var app

  private var done: Int { SetupStep.allCases.filter { app.setup.isDone($0, app) }.count }

  var body: some View {
    Button { app.setupStep = step } label: {
      HStack(spacing: 14) {
        SetupRing(done: done, all: SetupStep.allCases.count)
        VStack(alignment: .leading, spacing: 2) {
          Text("Finish setup").font(.ui(.body, .medium)).foregroundStyle(Theme.foreground)
          Text("Next: \(step.title.lowercasedFirst)").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        .multilineTextAlignment(.leading)
        .fixedSize(horizontal: false, vertical: true)
        Spacer(minLength: 0)
        Image(systemName: "chevron.right").font(.ui(.footnote, .medium)).foregroundStyle(Theme.tertiary)
          .accessibilityHidden(true)
      }
      .padding(16)
      .card()
      .contentShape(.rect(cornerRadius: Theme.cardRadius))
    }
    .buttonStyle(.press)
  }
}

private struct SetupRing: View {
  let done: Int
  let all: Int
  @ScaledMetric(relativeTo: .body) private var side: CGFloat = 32

  var body: some View {
    ZStack {
      Circle().stroke(Theme.border, lineWidth: 3)
      Circle().trim(from: 0, to: CGFloat(done) / CGFloat(all))
        .stroke(Theme.foreground, style: StrokeStyle(lineWidth: 3, lineCap: .round))
        .rotationEffect(.degrees(-90))
        .motion(Motion.sweep, value: done)
      Text("\(done)").font(.ui(.footnote, .medium)).monospacedDigit().foregroundStyle(Theme.foreground)
    }
    .frame(width: side, height: side)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("\(done) of \(all) done")
  }
}

nonisolated extension String {
  /// For a title in the middle of a sentence.
  var lowercasedFirst: String { prefix(1).lowercased() + dropFirst() }
}
