import LegatoDesk
import LegatoKit
import SwiftUI

/// The panel for every way in.
struct PanelView: View {
  static let radius = Theme.cardRadius
  static let width: CGFloat = 440

  let model: PanelModel
  let bounds: PanelBounds
  var entrance = PanelEntrance()
  let close: () -> Void
  @State private var head: CGFloat?
  @State private var work = PageHeights()
  @State private var recent = PageHeights()
  @State private var shown: CGFloat?
  @State private var isOverHead = false
  @State private var isOverFoot = false
  @State private var isTarget = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    VStack(spacing: 0) {
      PanelHeader(model: model, entrance: entrance, close: close)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { head = $0 }
        .onHover { isOverHead = $0 }
        .zIndex(1)
      ZStack(alignment: .top) {
        if model.page == .work {
          WorkPage(model: model, heights: $work, isOverFoot: $isOverFoot).transition(.slide(-24))
        } else {
          RecentPage(model: model, heights: $recent).transition(.slide(24))
        }
      }
      .opacity(entrance.shown)
    }
    .motion(Motion.smooth, value: model.page)
    .frame(width: Self.width, height: shown, alignment: .top)
    .overlay { PillRest(entrance: entrance) }
    .environment(\.panelHasKeys, bounds.hasKeys)
    .environment(\.controlRadius, 12)
    .overlay { if isTarget { DropMark() } }
    .motion(Motion.fast, value: isTarget)
    .onChange(of: wanted) { grow() }
    .onChange(of: isHeld) { grow() }
    .onChange(of: bounds.isTarget) { isTarget = bounds.isTarget }
  }

  /// Nil: a part of the page was not measured yet.
  private var wanted: CGFloat? {
    guard let head, let page = (model.page == .work ? work : recent).all else { return nil }
    return min(head + page, bounds.most)
  }

  /// The pointer is on buttons that would move away from under it. The panel gets its new height when it leaves.
  private var isHeld: Bool { bounds.edge == .top ? isOverFoot : isOverHead }

  private func grow() {
    guard let wanted, !isHeld || shown == nil, shown != wanted else { return }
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

/// The heights of the parts of a page, as they want to be. Nil: not measured yet.
private struct PageHeights: Equatable {
  var top: CGFloat?
  var middle: CGFloat?
  var foot: CGFloat?

  var all: CGFloat? {
    guard let top, let middle, let foot else { return nil }
    return top + middle + foot
  }
}

extension AnyTransition {
  /// Comes from this side, and goes back there. The old one is pale before the new one comes: two texts over
  /// each other are hard to look at.
  static func slide(_ side: CGFloat) -> AnyTransition {
    let side = CGSize(width: side, height: 0)
    return .asymmetric(
      insertion: AnyTransition(Travel(enter: side, leave: .zero)).animation(Motion.smooth.delay(0.05)),
      removal: AnyTransition(Travel(enter: .zero, leave: side)).animation(Motion.instant))
  }
}

/// Parts under each other on the ground of the panel. The one in the middle scrolls when the panel cannot be higher.
private struct PanelPage<Top: View, Middle: View, Foot: View>: View {
  @Binding var heights: PageHeights
  @ViewBuilder let top: Top
  @ViewBuilder let middle: Middle
  @ViewBuilder let foot: Foot
  /// It follows the height of the top with the panel. A scroll view under something that grows would jump.
  @State private var topShown: CGFloat?
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    VStack(spacing: 0) {
      top.fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { heights.top = $0 }
        .frame(height: topShown, alignment: .top)
        // With room for the ring around a control.
        .mask { Rectangle().padding(-4) }
        .onChange(of: heights.top) {
          withAnimation(topShown == nil ? nil : Motion.pick(Motion.smooth, reduce: reduce)) { topShown = heights.top }
        }
      ScrollView {
        middle
          .frame(maxWidth: .infinity, alignment: .leading)
          .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { heights.middle = $0 }
      }
      .scrollBounceBehavior(.basedOnSize)
      .overlay(alignment: .top) { if heights.middle ?? 0 > 0 { Hairline() } }
      foot.fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { heights.foot = $0 }
    }
  }
}

private struct WorkPage: View {
  let model: PanelModel
  @Binding var heights: PageHeights
  @Binding var isOverFoot: Bool

  var body: some View {
    PanelPage(heights: $heights) {
      VStack(spacing: 0) {
        if hasText { SourceBox(model: model) }
        if hasLanguages { LanguageBar(model: model) }
      }
    } middle: {
      PanelContent(model: model)
    } foot: {
      VStack(spacing: 0) {
        if model.work != nil, !model.isReading { PanelFooter(model: model, isOver: $isOverFoot) }
      }
    }
    .motion(Motion.smooth, value: model.isTextOpen)
  }

  private var hasText: Bool { model.isTextOpen && !model.isReading && !isAboutAnotherApp || !model.isBlank }
  private var hasLanguages: Bool {
    model.choice?.takesLanguage == true && !model.isReading && !isAboutAnotherApp
  }
  /// The text of another app did not come, so there is nothing to change.
  private var isAboutAnotherApp: Bool { model.notice != nil && model.notice != .selection(.nothingSelected) }
}

private struct RecentPage: View {
  let model: PanelModel
  @Binding var heights: PageHeights

  var body: some View {
    PanelPage(heights: $heights) {
      Color.clear.frame(height: 6)
    } middle: {
      RecentList(model: model)
    } foot: {
      RecentFoot(model: model)
    }
  }
}

/// What stands between the text and the buttons. A line parts one thing from the next.
private struct PanelContent: View {
  let model: PanelModel

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      if model.isReading {
        ReadsPicture()
      } else {
        // Not in the head with the text: only this part scrolls, and the question about a company is long.
        if model.problem(ofVoice: PanelModel.sourceId) != nil {
          PanelPart { VoiceHint(model: model, id: PanelModel.sourceId) }
          if model.work?.answers != nil || model.notice != nil { Hairline() }
        }
        if model.notice == .selection(.nothingSelected) {
          PanelPart { HintLine(text: "No text is selected. You can type or paste one here.") }
        } else if let notice = model.notice {
          NoticePart(model: model, notice: notice)
        }
        if let work = model.work, let answers = work.answers {
          VStack(alignment: .leading, spacing: 0) {
            if let check = answers.check {
              CheckBox(model: model, check: check, answer: answers.main)
            } else {
              AnswerBox(model: model, answer: answers.main)
            }
            ComparedAnswers(model: model)
          }
          .id(ObjectIdentifier(work))
          .transition(.swap)
        } else if model.notice == nil {
          FirstProblem(model: model)
        }
      }
    }
  }
}

/// A part of the panel with the room of a text around it.
struct PanelPart<Content: View>: View {
  static var edge: CGFloat { 18 }

  @ViewBuilder let content: Content

  var body: some View {
    content
      .padding(.horizontal, Self.edge)
      .padding(.vertical, 14)
      .frame(maxWidth: .infinity, alignment: .leading)
  }
}

/// What will keep the model from an answer, before the person writes a text for it.
private struct FirstProblem: View {
  let model: PanelModel
  /// The engine is not observed: Portato opens and closes outside of Legato.
  @State private var looks = 0

  var body: some View {
    if let problem = model.engine.problem {
      PanelPart {
        ProblemBox(problem: problem, isMain: true, ready: { looks += 1 }) {
          looks += 1
          model.start()
        }
      }
      .id(looks)
    }
  }
}

private struct ReadsPicture: View {
  var body: some View {
    PanelPart {
      VStack(alignment: .leading, spacing: 8) {
        Text("Reading the text on this Mac").font(.ui(.callout)).foregroundStyle(Theme.secondary)
        WaitLines(line: 23)
      }
    }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Reading the text")
  }
}

private struct DropMark: View {
  var body: some View {
    ZStack {
      RoundedRectangle(cornerRadius: PanelView.radius, style: .continuous).fill(Theme.raised.opacity(0.92))
      RoundedRectangle(cornerRadius: PanelView.radius - 6, style: .continuous)
        .strokeBorder(Theme.borderStrong, style: StrokeStyle(lineWidth: 1, dash: [5, 4])).padding(6)
      HStack(spacing: 8) {
        LegatoIcon("text.viewfinder").foregroundStyle(Theme.secondary)
        Text("Drop it to read its text").font(.ui(.callout, .medium))
      }
    }
    .transition(.opacity)
    .allowsHitTesting(false)
  }
}
