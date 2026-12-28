import LegatoKit
import SwiftUI

/// The first run, and the same steps again from Settings and the card of the Write page.
struct SetupView: View {
  /// Nil: the first run, from its first step to the text to try.
  let only: SetupStep?
  let close: () -> Void
  @State private var page: Page
  @Environment(AppModel.self) private var app
  @Environment(\.scenePhase) private var phase
  @Environment(\.verticalSizeClass) private var height

  /// A phone on its side: a bar over the keyboard would cover the field, so the buttons scroll with the page.
  private var isLow: Bool { height == .compact }

  enum Page: Hashable { case step(SetupStep), tryIt }

  init(start: SetupStep, isFirstRun: Bool, close: @escaping () -> Void) {
    only = isFirstRun ? nil : start
    self.close = close
    _page = State(initialValue: .step(start))
  }

  var body: some View {
    VStack(spacing: 0) {
      SetupHead(page: page, isFirstRun: only == nil, close: close)
      ZStack(alignment: .top) {
        ScrollView {
          VStack(spacing: 24) {
            switch page {
            case .step(.model): ModelStep()
            case .step(.keyboard): KeyboardStep()
            case .step(.translate): TranslateStep()
            case .tryIt: TryStep()
            }
            if isLow { buttons }
          }
          .padding(.horizontal, 24)
          .padding(.top, 16)
          .padding(.bottom, 24)
          .frame(maxWidth: 560)
          .frame(maxWidth: .infinity)
        }
        .scrollBounceBehavior(.basedOnSize)
        .scrollDismissesKeyboard(.interactively)
        .id(page)
        .transition(.stage)
      }
    }
    .bottomBar(width: 560, isOn: !isLow) { buttons.padding(.horizontal, 24) }
    .font(.ui(.subheadline))
    .foregroundStyle(Theme.foreground)
    .tint(Theme.foreground)
    .background(Theme.background)
    .motion(Motion.smooth, value: page)
    .onChange(of: phase) { _, phase in if phase == .active { app.setup.refresh() } }
  }

  private var buttons: some View { SetupButtons(page: page, isFirstRun: only == nil, next: next) }

  private func next() {
    if page == .tryIt {
      app.write(SetupText.sample)
      return close()
    }
    guard only == nil, case .step(let step) = page else { return close() }
    guard let after = SetupStep(rawValue: step.rawValue + 1) else { return page = .tryIt }
    app.setup.reached = after
    page = .step(after)
  }
}

enum SetupText {
  static let sample = """
    Hi Mrs. Alder,

    thank you for you're message. I have went to the workshop yesterday, but they was closed all ready. Can you tell \
    me when they are open tomorow? I would of called, but I dont have there number.

    Best wishes
    Robin
    """
}

private struct SetupHead: View {
  let page: SetupView.Page
  let isFirstRun: Bool
  let close: () -> Void

  private var place: Int {
    if case .step(let step) = page { step.rawValue } else { SetupStep.allCases.count }
  }

  var body: some View {
    HStack(spacing: 16) {
      if isFirstRun {
        HStack(spacing: 6) {
          ForEach(0...SetupStep.allCases.count, id: \.self) { index in
            Capsule().fill(index <= place ? Theme.foreground : Theme.border)
              .frame(width: index == place ? 28 : 14, height: 4)
          }
        }
        .motion(Motion.morph, value: place)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Step \(place + 1) of \(SetupStep.allCases.count + 1)")
      }
      Spacer(minLength: 0)
      if isFirstRun {
        Button("Skip all", action: close).font(.ui(.subheadline, .medium)).foregroundStyle(Theme.secondary)
          .frame(minHeight: 44).contentShape(.rect).buttonStyle(.row)
      } else {
        Button("Close", systemImage: "xmark", action: close).labelStyle(.iconOnly).font(.ui(.body, .medium))
          .frame(width: 44, height: 44).glassEffect(.regular.interactive(), in: .circle).buttonStyle(.plain)
      }
    }
    .padding(.horizontal, 24)
    .padding(.top, 12)
    .frame(maxWidth: 560)
    .frame(maxWidth: .infinity)
  }
}

private struct SetupButtons: View {
  let page: SetupView.Page
  let isFirstRun: Bool
  let next: () -> Void
  @Environment(AppModel.self) private var app
  @Environment(\.openURL) private var openURL

  private var isDone: Bool {
    switch page {
    // With only the word of the person, the way to the settings stays here.
    case .step(.translate): app.setup.isTranslateSeen
    case .step(let step): app.setup.isDone(step, app)
    case .tryIt: true
    }
  }

  var body: some View {
    VStack(spacing: 4) {
      switch page {
      case .step(let step) where !isDone && step != .model:
        Button("Open the settings of Legato", action: openSettings).buttonStyle(.portato(scales: true))
        HStack(spacing: 8) {
          skip
          if step == .translate {
            Button("I picked Legato") {
              app.setup.markTranslate()
              next()
            }
            .buttonStyle(.portato(.plain, scales: true))
          }
        }
      case .step where !isDone: skip
      case .step: Button(isFirstRun ? "Continue" : "Done", action: next).buttonStyle(.portato(scales: true))
      case .tryIt: Button("Open the text", action: next).buttonStyle(.portato(scales: true))
      }
    }
    .motion(Motion.fast, value: isDone)
  }

  private var skip: some View {
    Button("Not now", action: next).buttonStyle(.portato(.plain, scales: true))
  }

  /// The page of this app has the keyboard and the default translation app. The address for the default apps opens only
  /// the first page of Settings on iOS 27.0.
  private func openSettings() {
    if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
  }
}

struct SetupTitle: View {
  let title: String
  let text: String

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      Text(title).font(.display(.title)).displayTracking(28).accessibilityAddTraits(.isHeader)
      Text(text).font(.ui(.body)).foregroundStyle(Theme.secondary)
    }
    .fixedSize(horizontal: false, vertical: true)
    .frame(maxWidth: .infinity, alignment: .leading)
  }
}

private struct TryStep: View {
  var body: some View {
    VStack(alignment: .leading, spacing: 24) {
      SetupTitle(
        title: "Try it on a text",
        text: "This one has real mistakes. Tap an underlined word to see why, then tap Fix.")
      Text(SetupText.sample).font(.ui(.body)).lineSpacing(5)
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .card()
    }
  }
}
