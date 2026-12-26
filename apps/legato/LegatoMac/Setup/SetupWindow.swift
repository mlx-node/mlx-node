import AppKit
import LegatoKit
import SwiftUI

/// The window of the first run. ``WindowCenter`` opens it.
enum SetupWindow {
  static let size = CGSize(width: 660, height: 660)

  static func make(_ app: DeskModel) -> NSWindow {
    let host = NSHostingController(rootView: SetupView(portato: app.portatoWatch()).desk(app))
    host.sizingOptions = []
    let window = FirstWindow(contentViewController: host)
    window.title = "Welcome to Legato"
    window.styleMask = [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView]
    window.titlebarAppearsTransparent = true
    window.titleVisibility = .hidden
    window.setContentSize(size)
    window.contentMinSize = CGSize(width: 580, height: 480)
    window.onClose = {
      app.settings.mac.finishedSetup = true
      app.ownSelection = nil
    }
    return window
  }
}

/// A person who closes the window skips what is left. An app that quits closes no window, so then it comes again.
private final class FirstWindow: NSWindow {
  var onClose: () -> Void = {}
  override func close() {
    onClose()
    super.close()
  }
}

enum SetupStep: Int, CaseIterable { case show, model, control, test }

/// Four steps. None of them asks for anything before the next one can come.
struct SetupView: View {
  let portato: PortatoWatch
  @State var step = SetupStep.show
  @State private var isBack = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    VStack(spacing: 0) {
      ZStack {
        ScrollView {
          content
            .padding(.horizontal, 40)
            .padding(.top, 12)
            .padding(.bottom, 24)
            .frame(maxWidth: 660)
            .frame(maxWidth: .infinity)
        }
        .scrollBounceBehavior(.basedOnSize)
        .id(step)
        .transition(isBack ? .opacity : .stage)
      }
      .frame(maxHeight: .infinity)
      .clipped()
      SetupBar(step: step, go: go)
    }
    .font(.ui(.callout))
    .background(Theme.background)
    .environment(portato)
    .task { await portato.follow() }
  }

  @ViewBuilder private var content: some View {
    switch step {
    case .show: ShowStep()
    case .model: ModelStep()
    case .control: ControlStep()
    case .test: TryStep { go(.model) }
    }
  }

  private func go(_ new: SetupStep) {
    isBack = new.rawValue < step.rawValue
    withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { step = new }
  }
}

/// Back, how far it is, and the way on.
private struct SetupBar: View {
  let step: SetupStep
  let go: (SetupStep) -> Void
  @Environment(DeskModel.self) private var app
  @Environment(PortatoWatch.self) private var portato

  var body: some View {
    let isReady = step != .model || app.isModelReady(portato)
    ZStack {
      HStack(spacing: 6) {
        ForEach(SetupStep.allCases, id: \.self) { one in
          Capsule().fill(one == step ? Theme.foreground : Theme.borderStrong)
            .frame(width: one == step ? 18 : 6, height: 6)
        }
      }
      .motion(Motion.press, value: step)
      .accessibilityElement()
      .accessibilityLabel("Step \(step.rawValue + 1) of \(SetupStep.allCases.count)")
      HStack {
        if let last = SetupStep(rawValue: step.rawValue - 1) {
          Button("Back") { go(last) }.buttonStyle(.portato(.plain, wide: false, scales: true))
        }
        Spacer(minLength: 0)
        Button(step == .test ? "Done" : isReady ? "Continue" : "Skip") {
          if let next = SetupStep(rawValue: step.rawValue + 1) { go(next) } else { app.windows.close(.setup) }
        }
        .buttonStyle(.portato(isReady ? .primary : .secondary, wide: false, scales: true))
        // Return ends the writing of a key there.
        .keyboardShortcut(step == .model ? nil : .defaultAction)
      }
    }
    .padding(.horizontal, 24)
    .padding(.vertical, 16)
    .overlay(alignment: .top) { RowLine() }
  }
}

struct SetupTitle: View {
  let title: String
  let text: String

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      Text(title).font(.display(.title)).displayTracking(22).accessibilityAddTraits(.isHeader)
      Text(text).font(.ui(.body)).foregroundStyle(Theme.secondary)
    }
    .fixedSize(horizontal: false, vertical: true)
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(.horizontal, 4)
  }
}

private struct ModelStep: View {
  var body: some View {
    VStack(alignment: .leading, spacing: 24) {
      SetupTitle(
        title: "Where does the model run?",
        text: "A language model does the work. It can run on your own computer, or at a company with your own key.")
      ModelChooser()
    }
  }
}

private struct ControlStep: View {
  var body: some View {
    VStack(alignment: .leading, spacing: 24) {
      SetupTitle(
        title: "May Legato see what you select?",
        text: """
          macOS asks for your permission before an app reads a selection in another one. Each level is fine, and you \
          can change it at any time.
          """)
      ControlLevels()
    }
  }
}
