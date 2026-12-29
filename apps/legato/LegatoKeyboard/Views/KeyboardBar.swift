import LegatoKeys
import LegatoKit
import SwiftUI

/// The line above the keys: the mark, one thing to tap, and the actions. With a panel open it is the title of it.
struct KeyboardBar: View {
  let model: KeyboardModel

  var body: some View {
    HStack(spacing: 0) {
      Button { model.tapMark() } label: {
        AssistantMark(phase: model.phase, side: 22).frame(width: 48).frame(maxHeight: .infinity).contentShape(.rect)
      }
      .buttonStyle(.row)
      Group {
        if model.panel != .keys, model.notice != nil {
          NoticeLine(model: model).frame(maxWidth: .infinity, alignment: .leading)
        } else {
          switch model.panel {
          case .keys: BarMiddle(model: model)
          case .review: ReviewTitle(model: model)
          case .actions: BarTitle(title: model.scope)
          case .answer: AnswerTitle(model: model)
          case .access: BarTitle(title: "Full Access is off")
          }
        }
      }
      .frame(maxWidth: .infinity, maxHeight: .infinity)
      .transition(.opacity)
      if model.panel == .keys {
        if model.prompt == nil {
          BarIcon("Actions", icon: "sparkles") { model.openActions() }
        } else {
          BarIcon("Cancel", icon: "xmark") { model.cancelPrompt() }
        }
      } else {
        BarIcon("Show the keys", icon: "keyboard") { model.close() }
      }
    }
    .foregroundStyle(Theme.foreground)
    .motion(Motion.snappy, value: model.panel)
    .motion(Motion.snappy, value: model.prompt == nil)
    .motion(Motion.snappy, value: model.notice)
    // The bar has one height.
    .dynamicTypeSize(...DynamicTypeSize.xLarge)
  }
}

/// A symbol of the bar with a touch area of its height.
struct BarIcon: View {
  let name: String
  let icon: String
  let action: () -> Void

  init(_ name: String, icon: String, action: @escaping () -> Void) {
    (self.name, self.icon, self.action) = (name, icon, action)
  }

  var body: some View {
    Button(action: action) {
      Image(systemName: icon).font(.system(size: 18, weight: .regular))
        .contentTransition(.symbolEffect(.replace))
        .frame(width: 48).frame(maxHeight: .infinity).contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel(name)
  }
}

struct BarTitle: View {
  let title: String

  var body: some View {
    Text(title).font(.system(size: 15, weight: .medium)).monospacedDigit().lineLimit(1).minimumScaleFactor(0.8)
      .contentTransition(.numericText())
      .frame(maxWidth: .infinity, alignment: .leading)
      .motion(Motion.snappy, value: title)
      .accessibilityAddTraits(.isHeader)
  }
}

/// What just went wrong, and the old text when the field has not all of it.
struct NoticeLine: View {
  let model: KeyboardModel

  var body: some View {
    let hasCopy = model.oldText != nil
    HStack(spacing: 8) {
      Text(model.notice ?? "").font(.system(size: hasCopy ? 13 : 15)).foregroundStyle(Theme.secondary)
        .lineLimit(hasCopy ? 2 : 1).minimumScaleFactor(0.8)
      if hasCopy { CopyOldButton(model: model).fixedSize() }
    }
  }
}

struct CopyOldButton: View {
  let model: KeyboardModel
  var body: some View { BarButton(title: "Copy the old text", icon: "doc.on.doc") { model.copyOldText() } }
}

/// A small button with words in the bar.
struct BarButton: View {
  let title: String
  var icon: String?
  var isMain = false
  let action: () -> Void

  var body: some View {
    Button(action: action) {
      HStack(spacing: 6) {
        // The words of the bar have one size, and so has the icon.
        if let icon { LegatoIcon(icon, size: 16).dynamicTypeSize(.large) }
        Text(title).lineLimit(1)
      }
      .font(.system(size: 15, weight: .medium))
      .foregroundStyle(isMain ? Theme.background : Theme.foreground)
      .padding(.horizontal, 12)
      .frame(height: 32)
      .background(isMain ? Theme.foreground : Theme.picked, in: .capsule)
      .frame(maxHeight: .infinity)
      .contentShape(.rect)
    }
    .buttonStyle(.press)
  }
}

private struct ReviewTitle: View {
  let model: KeyboardModel

  var body: some View {
    let count = model.corrections.count
    HStack(spacing: 8) {
      BarTitle(title: title(count))
      if model.canUndo {
        BarButton(title: "Undo", icon: "arrow.uturn.backward") { model.undo() }.transition(.opacity)
      }
      if count > 1 {
        BarButton(title: "Fix all", isMain: true) { model.fixAll() }.disabled(model.fixing != nil).transition(.opacity)
      }
    }
    .motion(Motion.snappy, value: count)
    .motion(Motion.snappy, value: model.canUndo)
  }

  private func title(_ count: Int) -> String {
    if count > 0 { return "\(count) \(count == 1 ? "suggestion" : "suggestions")" }
    return model.phase == .working ? "Checking" : "Check"
  }
}

private struct AnswerTitle: View {
  let model: KeyboardModel

  var body: some View {
    HStack(spacing: 4) {
      Button { model.backToActions() } label: {
        Image(systemName: "chevron.left").font(.system(size: 15, weight: .medium))
          .frame(width: 28).frame(maxHeight: .infinity).contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityLabel("Back to the actions")
      VStack(alignment: .leading, spacing: 0) {
        BarTitle(title: model.run.action?.shownName ?? "")
        Text(model.scope).font(.system(size: 12)).foregroundStyle(Theme.secondary).lineLimit(1)
          .minimumScaleFactor(0.8)
      }
    }
  }
}
