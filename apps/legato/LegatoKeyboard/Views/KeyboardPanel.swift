import LegatoKit
import SwiftUI

/// What stands in the place of the keys.
struct KeyboardPanel: View {
  let model: KeyboardModel

  var body: some View {
    ZStack {
      switch model.panel {
      case .review: ReviewPanel(model: model).transition(.swap)
      case .actions: ActionsPanel(model: model).transition(.swap)
      case .answer: AnswerPanel(model: model).transition(.swap)
      case .access: AccessPanel().transition(.swap)
      case .keys: Color.clear
      }
    }
    .frame(maxWidth: Theme.readableWidth, maxHeight: .infinity)
    .frame(maxWidth: .infinity)
    .motion(Motion.standard, value: model.panel)
    .scrollEdgeEffectHidden()
    .foregroundStyle(Theme.foreground)
    // The panel has the height of the keys, and its text scrolls.
    .dynamicTypeSize(...DynamicTypeSize.accessibility2)
  }
}

/// A short text in the middle of a panel.
struct PanelNote<Action: View>: View {
  let title: String
  var text: String?
  var isRight = false
  @ViewBuilder var action: Action

  var body: some View {
    ScrollView {
      VStack(spacing: 6) {
        if isRight { DrawnCheck(size: 44).padding(.bottom, 4) }
        Text(title).font(.ui(.body, .medium)).accessibilityAddTraits(.isHeader)
        if let text { Text(text).font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
        action.padding(.top, 8)
      }
      .multilineTextAlignment(.center)
      .padding(.horizontal, 24)
      .padding(.vertical, 12)
      .frame(maxWidth: .infinity)
      .containerRelativeFrame(.vertical, alignment: .center) { length, _ in length }
    }
    .scrollBounceBehavior(.basedOnSize)
  }
}

extension PanelNote where Action == EmptyView {
  init(title: String, text: String? = nil, isRight: Bool = false) {
    self.init(title: title, text: text, isRight: isRight) { EmptyView() }
  }
}

/// Why the model gave no answer, and what helps.
struct ProblemNote: View {
  let problem: WritingProblem
  let again: () -> Void

  var body: some View {
    PanelNote(title: problem.title, text: problem.advice) {
      Button("Try again", action: again).buttonStyle(.portato(.secondary, wide: false, scales: true))
    }
  }
}

/// What works without Full Access, what it adds, and where it is.
struct AccessPanel: View {
  private static let steps = ["Settings", "Apps", "Legato", "Keyboards", "Allow Full Access"]

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 12) {
        part("Works now", "The keys, autocorrect, spelling and your own words.")
        part(
          "With Full Access",
          "Your model finds grammar mistakes and rewrites your text. The text goes only to the model that you picked.")
        VStack(alignment: .leading, spacing: 4) {
          Text("To turn it on, open").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          Text(Self.steps.joined(separator: " › ")).font(.ui(.footnote, .medium))
        }
        .accessibilityElement(children: .combine)
      }
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(16)
      .card(radius: Theme.panelRadius)
      .padding(.horizontal, 8)
      .padding(.vertical, 4)
    }
    .scrollBounceBehavior(.basedOnSize)
  }

  private func part(_ title: String, _ text: String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(title).font(.ui(.subheadline, .medium))
      Text(text).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
    .accessibilityElement(children: .combine)
  }
}
