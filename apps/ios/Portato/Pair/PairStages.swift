import PortatoKit
import SwiftUI

/// The stages of one pairing, in a sheet that keeps its size.
struct PairStages: View {
  let stage: PairingFlow.Stage
  /// The name of the request: an address until the computer tells its own name.
  let asked: String
  /// See ``PairingFlow/foundCode``.
  let foundCode: String?
  let submit: (_ code: String, _ pin: String) -> Void
  let again: () -> Void
  let close: () -> Void
  let start: (SavedHost) -> Void
  @State private var found: String?
  @State private var until: Date?
  @State private var sawCodes = false

  private var name: String { Self.name(in: stage) ?? found ?? asked }
  private static func name(in stage: PairingFlow.Stage) -> String? {
    switch stage {
    case .reaching(let name), .asking(let name, _), .codes(let name, _, _), .checking(let name): name
    case .idle, .paired, .failed: nil
    }
  }

  private enum Page { case reaching, asking, codes, paired, failed }

  private var page: Page {
    switch stage {
    case .idle, .reaching: .reaching
    case .asking: .asking
    case .codes: .codes
    case .checking: sawCodes ? .codes : .reaching
    case .paired: .paired
    case .failed: .failed
    }
  }

  var body: some View {
    ZStack(alignment: .top) {
      content.id(page).transition(.stage)
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    .motion(Motion.smooth, value: page)
    .background(Theme.surface)
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    .interactiveDismissDisabled(page == .codes)
    .onChange(of: stage, initial: true) { _, stage in
      found = Self.name(in: stage) ?? found
      if case .codes(_, let date, _) = stage {
        sawCodes = true
        until = date
      }
    }
    .sensoryFeedback(trigger: page) { _, page in
      page == .paired ? .success : page == .failed ? .error : nil
    }
  }

  @ViewBuilder private var content: some View {
    switch page {
    case .reaching:
      StagePage(title: waitTitle) { ProgressView().controlSize(.large) } actions: {
        Button("Cancel", action: close).buttonStyle(.portato(.secondary))
      }
    case .asking: asking
    case .codes:
      CodeStage(
        name: name, foundCode: foundCode, until: until, problem: problem, isChecking: isChecking, submit: submit, cancel: close)
    case .paired:
      if case .paired(let host) = stage {
        StagePage(
          title: "\(host.name) is connected", text: "You have Personal, Chat, Work, Images and the engine here now."
        ) {
          DrawnCheck()
        } actions: {
          Button("Start") { start(host) }.buttonStyle(.portato())
        }
      }
    case .failed:
      if case .failed(let problem) = stage {
        StagePage(title: problem.title(name), text: problem.advice(name)) {
          Image(systemName: "exclamationmark.triangle").font(.display(.largeTitle)).foregroundStyle(Theme.danger)
            .accessibilityHidden(true)
        } actions: {
          Button("Try again", action: again).buttonStyle(.portato())
          Button("Close", action: close).buttonStyle(.portato(.plain))
        }
      }
    }
  }

  private var problem: PairingProblem? { if case .codes(_, _, let problem) = stage { problem } else { nil } }
  private var isChecking: Bool { if case .checking = stage { true } else { false } }
  private var waitTitle: String { isChecking ? "Checking with \(name)" : "Connecting to \(name)" }

  @ViewBuilder private var asking: some View {
    if case .asking(_, let until) = stage {
      StagePage(
        title: "Approve this device on \(name)",
        text: "Portato on \(name) asks if this device gets Full control. Choose Approve there."
      ) {
        CountdownRing(until: until)
      } actions: {
        Button("Cancel", action: close).buttonStyle(.portato(.secondary))
      }
    }
  }
}

/// One centered stage: a picture, a title, a text, what there is to pick, and the buttons at the end.
struct StagePage<Picture: View, Choices: View, Actions: View>: View {
  let title: String
  var text: String?
  @ViewBuilder let picture: Picture
  @ViewBuilder let choices: Choices
  @ViewBuilder let actions: Actions

  var body: some View {
    ScrollView {
      VStack(spacing: 12) {
        picture.frame(minHeight: 84)
        Text(title).font(.display(.title3)).accessibilityAddTraits(.isHeader)
        if let text { Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary) }
        choices
      }
      .multilineTextAlignment(.center)
      .frame(maxWidth: 420)
      .frame(maxWidth: .infinity)
      .padding(.horizontal, 24)
      .padding(.top, 40)
    }
    .scrollBounceBehavior(.basedOnSize)
    .safeAreaInset(edge: .bottom) {
      VStack(spacing: 4) { actions }
        .frame(maxWidth: 420)
        .padding(.horizontal, 24)
        .padding(.vertical, 12)
        .frame(maxWidth: .infinity)
        // A page that is longer than the sheet goes under the buttons.
        .background(Theme.surface)
    }
  }
}

extension StagePage where Choices == EmptyView {
  init(
    title: String, text: String? = nil, @ViewBuilder picture: () -> Picture, @ViewBuilder actions: () -> Actions
  ) {
    self.init(title: title, text: text, picture: picture, choices: { EmptyView() }, actions: actions)
  }
}

private struct CountdownRing: View {
  let until: Date
  @State private var total: TimeInterval = 1

  var body: some View {
    TimelineView(.periodic(from: .now, by: 1)) { context in
      let left = max(0, until.timeIntervalSince(context.date))
      ZStack {
        Circle().stroke(Theme.border, lineWidth: 4)
        Circle().trim(from: 0, to: min(1, left / total))
          .stroke(Theme.accent, style: StrokeStyle(lineWidth: 4, lineCap: .round))
          .rotationEffect(.degrees(-90))
          .motion(.linear(duration: 1), value: Int(left))
        Text(Formats.clock(seconds: Int(left.rounded()))).font(.ui(.subheadline, .medium)).monospacedDigit()
      }
    }
    .frame(width: 76, height: 76)
    .onAppear { total = max(1, until.timeIntervalSinceNow) }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Waiting for the answer")
  }
}
