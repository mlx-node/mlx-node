import LegatoKeys
import LegatoKit
import SwiftUI

/// The one thing between the mark and the actions while a person types.
struct BarMiddle: View {
  let model: KeyboardModel

  private enum Kind: Hashable { case prompt, notice, offer(String), words, copyOld, undo, fix(String), empty }

  var body: some View {
    let kind = kind
    ZStack {
      switch kind {
      case .prompt: if let line = model.prompt { PromptLine(line: line) }
      case .notice: NoticeLine(model: model)
      case .offer:
        if let action = model.offer {
          BarButton(title: action.shownName, icon: action.symbol, isMain: true) { model.startOffer() }
        }
      case .words: WordRow(words: model.words) { model.pick($0) }
      case .copyOld: CopyOldButton(model: model)
      case .undo: BarButton(title: "Undo", icon: "arrow.uturn.backward") { model.undo() }
      case .fix: if let first = model.corrections.first { FixChip(correction: first, model: model) }
      case .empty: Color.clear.accessibilityHidden(true)
      }
    }
    .id(kind)
    .transition(AnyTransition(Travel(enter: CGSize(width: 0, height: 10), leave: CGSize(width: 0, height: -10))))
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .clipped()
    .motion(Motion.snappy, value: kind)
  }

  private var kind: Kind {
    if model.prompt != nil { return .prompt }
    if model.notice != nil { return .notice }
    if let offer = model.offer { return .offer(offer.id) }
    if model.words.candidates.count > 1 { return .words }
    if model.oldText != nil { return .copyOld }
    if model.canUndo { return .undo }
    if let first = model.corrections.first { return .fix(first.place) }
    return .empty
  }
}

/// The word that a person types and two others, as on the system keyboard.
private struct WordRow: View {
  let words: WordSuggestions
  let pick: (WordSuggestions.Candidate) -> Void

  var body: some View {
    HStack(spacing: 0) {
      // Always three places, so that the middle one stays under the thumb.
      ForEach(0..<3, id: \.self) { place in
        if place > 0 { Rectangle().fill(Theme.foreground.opacity(0.14)).frame(width: 1, height: 22) }
        if words.candidates.indices.contains(place) { cell(words.candidates[place]) } else {
          Color.clear.accessibilityHidden(true)
        }
      }
    }
    // The words change with each letter, so they do not move.
    .transaction { $0.animation = nil }
  }

  private func cell(_ candidate: WordSuggestions.Candidate) -> some View {
    let isSure = candidate.kind != .typed && candidate.text == words.replacement
    return Button { pick(candidate) } label: {
      Text(candidate.kind == .typed ? "“\(candidate.text)”" : candidate.text)
        .font(.system(size: 17)).lineLimit(1).minimumScaleFactor(0.7)
        .padding(.horizontal, 6)
        .frame(maxWidth: .infinity, minHeight: 34)
        .background(isSure ? Theme.picked : .clear, in: .rect(cornerRadius: 9, style: .continuous))
        .padding(.horizontal, 3)
        .frame(maxHeight: .infinity)
        .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityLabel(candidate.text)
    .accessibilityHint(isSure ? "The space bar takes it" : "")
  }
}

/// The first correction. A tap fixes it, and a swipe to the left skips it.
private struct FixChip: View {
  let correction: Correction
  let model: KeyboardModel
  @State private var offset: CGFloat = 0
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let summary = Self.summary(correction)
    let more = correction.edits.count - 1
    HStack(spacing: 7) {
      if !summary.old.isEmpty {
        Text(summary.old).strikethrough(color: Theme.danger.opacity(0.7)).foregroundStyle(Theme.danger)
          .truncationMode(.head)
      }
      if !summary.old.isEmpty, !summary.new.isEmpty {
        Image(systemName: "arrow.right").font(.system(size: 11, weight: .semibold)).foregroundStyle(Theme.tertiary)
      }
      if !summary.new.isEmpty { Text(summary.new).foregroundStyle(Theme.success).layoutPriority(1) }
      if more > 0 { Text("+\(more)").font(.system(size: 13, weight: .medium)).foregroundStyle(Theme.secondary) }
    }
    .font(.system(size: 16, weight: .medium))
    .lineLimit(1)
    .padding(.horizontal, 14)
    .frame(height: 34)
    .background(Theme.surface, in: .capsule)
    .padding(.horizontal, 4)
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .contentShape(.rect)
    .offset(x: offset)
    .opacity(1 + Double(offset) / 160)
    .onTapGesture { model.fix(correction) }
    .gesture(
      DragGesture(minimumDistance: 12)
        .onChanged { offset = min(0, $0.translation.width) }
        .onEnded { drag in
          let isAway = drag.predictedEndTranslation.width < -90
          withAnimation(Motion.pick(Motion.snappy, reduce: reduce)) {
            if isAway { model.skip(correction) } else { offset = 0 }
          }
        }
    )
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(label(summary) + (more > 0 ? ", and \(more) more \(more == 1 ? "change" : "changes")" : ""))
    .accessibilityHint("Fixes it")
    .accessibilityAddTraits(.isButton)
    .accessibilityAction { model.fix(correction) }
    .accessibilityAction(named: "Skip") { model.skip(correction) }
  }

  private func label(_ summary: EditSummary) -> String {
    if summary.new.isEmpty { return "Remove \(summary.old)" }
    return summary.old.isEmpty ? "Write \(summary.new)" : "Change \(summary.old) to \(summary.new)"
  }

  private static func summary(_ correction: Correction) -> EditSummary {
    guard let first = correction.ownEdits.first else { return EditSummary(old: "", new: "") }
    return .of(first, in: correction.original)
  }
}

/// What the person tells the model, typed with the same keys.
private struct PromptLine: View {
  let line: PromptDocument

  var body: some View {
    HStack(spacing: 0) {
      if line.text.isEmpty {
        Caret()
        Text("Tell it what to do").foregroundStyle(Theme.tertiary)
      } else {
        // The end stays visible while a person types.
        Text(line.head).lineLimit(1).truncationMode(.head)
        Caret()
        Text(line.tail).lineLimit(1)
      }
      Spacer(minLength: 0)
    }
    .font(.system(size: 16))
    .padding(.horizontal, 12)
    .frame(height: 34)
    .background(Theme.surface, in: .rect(cornerRadius: 10, style: .continuous))
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Tell it what to do")
    .accessibilityValue(line.text)
  }
}

private struct Caret: View {
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    Rectangle().fill(Theme.foreground).frame(width: 2, height: 20)
      .phaseAnimator(reduce ? [1.0] : [1.0, 0.0]) { view, opacity in view.opacity(opacity) } animation: { opacity in
        .easeInOut(duration: 0.12).delay(0.5)
      }
  }
}
