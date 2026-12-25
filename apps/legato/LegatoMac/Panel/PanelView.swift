import LegatoDesk
import LegatoKit
import SwiftUI

/// The panel for every way in.
struct PanelView: View {
  static let radius: CGFloat = 16
  static let width: CGFloat = 440

  let model: PanelModel
  let bounds: PanelBounds
  let close: () -> Void
  @State private var heights = Heights()
  @State private var shown: CGFloat?
  @State private var isOverHead = false
  @State private var isOverFoot = false
  @State private var isTarget = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  private struct Heights: Equatable {
    var head: CGFloat = 0
    var middle: CGFloat = 0
    var foot: CGFloat = 0
    var all: CGFloat { head + middle + foot }
  }

  var body: some View {
    VStack(spacing: 0) {
      VStack(spacing: 6) {
        PanelHeader(model: model, close: close).onHover { isOverHead = $0 }
        if model.page == .work, hasText { SourceBox(model: model) }
      }
      .padding(.horizontal, 12)
      .padding(.top, 10)
      .padding(.bottom, 10)
      .fixedSize(horizontal: false, vertical: true)
      .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { heights.head = $0 }
      ScrollView {
        PanelContent(model: model)
          .frame(maxWidth: .infinity, alignment: .leading)
          .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { heights.middle = $0 }
      }
      .scrollBounceBehavior(.basedOnSize)
      .clipShape(.rect(cornerRadius: Theme.cardRadius, style: .continuous))
      .padding(.horizontal, 12)
      Group {
        if model.page == .work, model.work != nil, !model.isReading {
          PanelFooter(model: model, isOver: $isOverFoot).padding(.horizontal, 12).padding(.vertical, 10)
        } else {
          Color.clear.frame(height: 10)
        }
      }
      .fixedSize(horizontal: false, vertical: true)
      .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { heights.foot = $0 }
    }
    .frame(width: Self.width, height: shown)
    .environment(\.panelHasKeys, bounds.hasKeys)
    .overlay { if isTarget { DropMark() } }
    .motion(Motion.fast, value: isTarget)
    .onChange(of: wanted) { grow() }
    .onChange(of: isHeld) { grow() }
    .onChange(of: bounds.isTarget) { isTarget = bounds.isTarget }
  }

  private var hasText: Bool { model.isTextOpen && !model.isReading && !isAboutAnotherApp || !model.isBlank }
  /// The text of another app did not come, so there is nothing to change.
  private var isAboutAnotherApp: Bool { model.notice != nil && model.notice != .selection(.nothingSelected) }

  private var wanted: CGFloat { min(heights.all, bounds.most) }

  /// The pointer is on buttons that would move away from under it. The panel gets its new height when it leaves.
  private var isHeld: Bool { bounds.edge == .top ? isOverFoot : isOverHead }

  private func grow() {
    guard heights.middle > 0 || model.work == nil, !isHeld || shown == nil, shown != wanted else { return }
    // The first height is the one that the window opens with.
    guard shown != nil else { return shown = wanted }
    withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { shown = wanted }
  }
}

/// What the panel must know of its window: how far it can grow, to which side, and who has the keys.
@Observable
final class PanelBounds {
  var edge = VerticalEdge.top
  var most: CGFloat = 640
  var hasKeys = false
  /// Something that Legato can read is dragged over the panel.
  var isTarget = false
}

/// What stands between the text and the buttons.
private struct PanelContent: View {
  let model: PanelModel

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      if model.page == .recent {
        RecentList(model: model)
      } else if model.isReading {
        ReadsPicture()
      } else {
        // Not in the head with the text: only this part scrolls, and the question about a company is long.
        if model.problem(ofVoice: PanelModel.sourceId) != nil {
          VoiceHint(model: model, id: PanelModel.sourceId).padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .card()
        }
        if model.notice == .selection(.nothingSelected) {
          HintLine(text: "No text is selected. You can type or paste one here.").padding(.horizontal, 8)
        } else if let notice = model.notice {
          NoticeCard(model: model, notice: notice)
        }
        if model.choice?.takesLanguage == true, model.notice == nil || model.notice == .selection(.nothingSelected) {
          LanguageBar(model: model).padding(.vertical, -4)
        }
        if let answers = model.work?.answers {
          if let check = answers.check {
            CheckBox(model: model, check: check, answer: answers.main)
          } else {
            AnswerBox(model: model, answer: answers.main).id(ObjectIdentifier(answers.main))
          }
          ComparedAnswers(model: model)
        } else if model.notice == nil {
          FirstProblem(model: model)
        }
      }
    }
  }
}

/// What will keep the model from an answer, before the person writes a text for it.
private struct FirstProblem: View {
  let model: PanelModel
  /// The engine is not observed: Portato opens and closes outside of Legato.
  @State private var looks = 0

  var body: some View {
    if let problem = model.engine.problem {
      ProblemBox(problem: problem, isMain: true, ready: { looks += 1 }) {
        looks += 1
        model.start()
      }
      .id(looks)
      .padding(12)
      .frame(maxWidth: .infinity, alignment: .leading)
      .card()
    }
  }
}

private struct ReadsPicture: View {
  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      Text("Reading the text on this Mac").font(.ui(.callout)).foregroundStyle(Theme.secondary)
      AnswerWait().padding(.trailing, 24)
    }
    .padding(12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .card()
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Reading the text")
  }
}

private struct DropMark: View {
  var body: some View {
    ZStack {
      RoundedRectangle(cornerRadius: PanelView.radius, style: .continuous).fill(Theme.background.opacity(0.92))
      RoundedRectangle(cornerRadius: PanelView.radius - 5, style: .continuous)
        .strokeBorder(Theme.borderStrong, style: StrokeStyle(lineWidth: 1, dash: [5, 4])).padding(5)
      HStack(spacing: 8) {
        Image(systemName: "text.viewfinder").foregroundStyle(Theme.secondary)
        Text("Drop it to read its text").font(.ui(.callout, .medium))
      }
    }
    .transition(.opacity)
    .allowsHitTesting(false)
  }
}
