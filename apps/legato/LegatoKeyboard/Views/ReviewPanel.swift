import LegatoKit
import SwiftUI

/// The corrections, one card for each sentence.
struct ReviewPanel: View {
  let model: KeyboardModel

  var body: some View {
    ZStack {
      if !model.corrections.isEmpty {
        list.transition(.swap)
      } else if let problem = model.problem {
        ProblemNote(problem: problem) { model.askForCheck() }.transition(.swap)
      } else if model.phase == .working {
        AnswerWait("Checking").padding(16).card(radius: Theme.panelRadius).padding(8)
          .frame(maxHeight: .infinity, alignment: .top).transition(.swap)
      } else if !model.field.isWriting {
        PanelNote(title: "This field is not checked", text: "Names, addresses, codes and searches stay private.")
          .transition(.swap)
      } else if model.isSelectionCut {
        PanelNote(
          title: "This selection is too long",
          text: "iOS shows only its first and last sentence. Select less, or tap in the text."
        ).transition(.swap)
      } else if model.review != nil, !model.hasFullAccess {
        // Only the spelling was checked.
        AccessPanel().transition(.swap)
      } else if model.review != nil {
        // iOS shows a keyboard only the sentence at the cursor, so nobody checked the others now.
        PanelNote(
          title: "No mistakes in this sentence", text: "Tap in another sentence to check it too.", isRight: true
        )
        .transition(.swap)
      } else {
        PanelNote(title: "Nothing to check yet", text: "Write three words or more.").transition(.swap)
      }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .motion(Motion.standard, value: model.corrections.isEmpty)
    .motion(Motion.standard, value: model.phase)
  }

  private var list: some View {
    ScrollView {
      LazyVStack(spacing: 0) {
        ForEach(model.corrections, id: \.place) { correction in
          ReviewCard(correction: correction, isFixed: model.fixing == "all" || model.fixing == correction.place) {
            model.fix(correction)
          } skip: {
            model.skip(correction)
          }
          .padding(.horizontal, 8)
          .padding(.bottom, 8)
          .transition(
            .asymmetric(
              insertion: .opacity, removal: .opacity.combined(with: .scale(scale: 0.98, anchor: .top))))
        }
        if let problem = model.problem {
          VStack(alignment: .leading, spacing: 2) {
            Text(problem.title).font(.ui(.footnote, .medium))
            Text(problem.advice).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(.horizontal, 20)
          .padding(.vertical, 6)
        }
      }
      .padding(.top, 2)
    }
    .motion(Motion.smooth, value: model.corrections.map(\.place))
  }
}

private struct ReviewCard: View {
  let correction: Correction
  let isFixed: Bool
  let fix: () -> Void
  let skip: () -> Void
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let shape = RoundedRectangle(cornerRadius: Theme.panelRadius, style: .continuous)
    VStack(alignment: .leading, spacing: 8) {
      DiffText(pieces: correction.pieces.around(48)).font(.ui(.body)).lineSpacing(3)
        .fixedSize(horizontal: false, vertical: true)
        .frame(maxWidth: .infinity, alignment: .leading)
      SideBySide(spacing: 8) {
        SuggestionReason(kind: correction.kind, reason: correction.reason)
          .frame(maxWidth: .infinity, alignment: .leading)
        HStack(spacing: 8) {
          Button("Skip", action: skip).buttonStyle(.portato(.secondary, wide: false, scales: true))
          Button("Fix", action: fix).buttonStyle(.portato(.primary, wide: false, scales: true))
        }
        .fixedSize()
      }
    }
    .padding(.horizontal, 14)
    .padding(.vertical, 12)
    .background { sweep }
    .card(radius: Theme.panelRadius)
    .clipShape(shape)
    .allowsHitTesting(!isFixed)
  }

  /// The green goes over the card once, from the first word to the last.
  private var sweep: some View {
    GeometryReader { proxy in
      Tone.success.fill
        .frame(width: reduce || isFixed ? proxy.size.width : 0)
        .opacity(isFixed ? 1 : 0)
        .motion(Motion.sweep, value: isFixed)
    }
    .accessibilityHidden(true)
  }
}
