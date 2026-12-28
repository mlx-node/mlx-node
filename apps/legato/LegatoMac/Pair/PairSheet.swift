import PortatoKit
import SwiftUI

/// Pairs with another computer for its models only. First the ways to find one, then the steps of the pairing.
struct PairSheet: View {
  let vault: HostVault
  let paired: (SavedHost) -> Void
  @State private var browser = NearbyBrowser()
  @State private var flow: PairingFlow?
  @State private var request: PairRequest?
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    PairPages(
      hosts: browser.hosts, isDenied: browser.isDenied, stage: flow?.stage, asked: request?.name ?? "",
      foundCode: flow?.foundCode, send: send, submit: { flow?.submit(verificationCode: $0, pin: $1) },
      again: { if let request { send(request) } }, cancel: cancel, close: { dismiss() }
    )
    .onAppear { browser.start() }
    .onDisappear {
      browser.stop()
      flow?.cancel()
    }
    // At once, and not with Done: the person can close the window on the last page.
    .onChange(of: flow?.stage) { _, stage in if case .paired(let host) = stage { paired(host) } }
  }

  private func cancel() {
    flow?.cancel()
    flow = nil
  }

  private func send(_ request: PairRequest) {
    flow?.cancel()
    let flow = PairingFlow(vault: vault, scope: .inference)
    self.flow = flow
    self.request = request
    switch request {
    case .nearby(let host): flow.request(host)
    case .address(let address, let port): flow.request(address: address, port: port)
    case .code(let code): flow.pair(code: code)
    }
  }
}

enum PairRequest: Equatable {
  case nearby(NearbyHost)
  case address(String, Int)
  case code(String)

  var name: String {
    switch self {
    case .nearby(let host): host.name
    case .address(let address, _): address
    case .code: "the computer"
    }
  }
}

/// The pages themselves, on plain values.
struct PairPages: View {
  let hosts: [NearbyHost]
  let isDenied: Bool
  /// Nil: no pairing runs.
  let stage: PairingFlow.Stage?
  let asked: String
  /// See ``PairingFlow/foundCode``.
  let foundCode: String?
  let send: (PairRequest) -> Void
  let submit: (_ code: String, _ pin: String) -> Void
  let again: () -> Void
  let cancel: () -> Void
  let close: () -> Void
  @State private var found: String?
  @State private var sawCodes = false

  private enum Page { case find, wait, ask, codes, paired, failed }

  private var page: Page {
    switch stage {
    case nil: .find
    case .idle, .reaching: .wait
    case .asking: .ask
    case .codes: .codes
    case .checking: sawCodes ? .codes : .wait
    case .paired: .paired
    case .failed: .failed
    }
  }

  private var name: String { Self.name(stage) ?? found ?? asked }
  private static func name(_ stage: PairingFlow.Stage?) -> String? {
    switch stage {
    case .reaching(let name), .asking(let name, _), .codes(let name, _, _), .checking(let name): name
    case nil, .idle, .paired, .failed: nil
    }
  }

  var body: some View {
    ZStack(alignment: .top) { content.id(page).transition(.stage) }
      .frame(width: 460, height: 480, alignment: .top)
      .motion(Motion.smooth, value: page)
      .clipped()
      .font(.ui(.callout))
      .background(Theme.background)
      .onChange(of: stage, initial: true) { _, stage in
        found = Self.name(stage) ?? found
        if case .codes = stage { sawCodes = true } else if stage == nil { sawCodes = false }
      }
      // Escape goes one step back, and never loses a code without a question of the computer.
      .onExitCommand { page == .find || page == .paired ? close() : cancel() }
  }

  @ViewBuilder private var content: some View {
    switch page {
    case .find: FindPage(hosts: hosts, isDenied: isDenied, send: send, close: close)
    case .wait:
      PairStep(title: isChecking ? "Checking with \(name)" : "Connecting to \(name)") {
        ProgressView().controlSize(.regular)
      } actions: {
        Button("Cancel", action: cancel).buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
    case .ask:
      PairStep(
        title: "Approve Legato on \(name)",
        text: """
          Portato on \(name) asks if this Mac gets Engine only access. Choose Approve there. Legato can then use the \
          models of \(name). It cannot read a conversation or a file.
          """
      ) {
        if case .asking(_, let until) = stage { Countdown(until: until) }
      } actions: {
        Button("Cancel", action: cancel).buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
    case .codes:
      CodePage(
        name: name, foundCode: foundCode, until: until, problem: problem, isChecking: isChecking, submit: submit,
        cancel: cancel)
    case .paired:
      if case .paired(let host) = stage {
        PairStep(title: "\(host.name) is connected", text: "Its model works on your texts now.") {
          DrawnCheck(size: 56)
        } actions: {
          Button("Done", action: close).buttonStyle(.portato(wide: false, scales: true))
            .keyboardShortcut(.defaultAction)
        }
      }
    case .failed:
      if case .failed(let problem) = stage {
        PairStep(title: problem.title(name), text: problem.advice(name)) {
          Image(systemName: "exclamationmark.triangle").font(.display(.largeTitle)).foregroundStyle(Theme.danger)
            .accessibilityHidden(true)
        } actions: {
          if problem.needsNewCode {
            Button("Back", action: cancel).buttonStyle(.portato(wide: false, scales: true))
              .keyboardShortcut(.defaultAction)
          } else {
            Button("Back", action: cancel).buttonStyle(.portato(.secondary, wide: false, scales: true))
            Button("Try again", action: again).buttonStyle(.portato(wide: false, scales: true))
              .keyboardShortcut(.defaultAction)
          }
        }
      }
    }
  }

  private var until: Date? { if case .codes(_, let until, _) = stage { until } else { nil } }
  private var problem: PairingProblem? { if case .codes(_, _, let problem) = stage { problem } else { nil } }
  private var isChecking: Bool { if case .checking = stage { true } else { false } }
}

/// A picture, a title, a text, and the buttons at the end.
struct PairStep<Picture: View, Actions: View>: View {
  let title: String
  var text: String?
  @ViewBuilder let picture: Picture
  @ViewBuilder let actions: Actions

  var body: some View {
    VStack(spacing: 0) {
      Spacer(minLength: 0)
      VStack(spacing: 10) {
        picture.frame(minHeight: 64)
        Text(title).font(.display(.title3)).accessibilityAddTraits(.isHeader)
        if let text { Text(text).foregroundStyle(Theme.secondary) }
      }
      .multilineTextAlignment(.center)
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: 360)
      Spacer(minLength: 0)
      HStack(spacing: 8) {
        Spacer(minLength: 0)
        actions
      }
    }
    .padding(24)
  }
}

private struct Countdown: View {
  let until: Date

  var body: some View {
    TimelineView(.periodic(from: .now, by: 1)) { context in
      let left = max(0, Int(until.timeIntervalSince(context.date).rounded()))
      Text(Formats.clock(seconds: left)).font(.display(.title)).monospacedDigit()
        .contentTransition(.numericText(countsDown: true))
        .motion(Motion.fast, value: left)
    }
    .accessibilityLabel("Waiting for the answer")
  }
}
