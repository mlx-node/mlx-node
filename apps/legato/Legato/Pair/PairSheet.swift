import PortatoKit
import SwiftUI

/// Gets the models of a computer, and nothing else there: from Portato on this device, or with a pairing of its own.
struct PairSheet: View {
  @Environment(AppModel.self) private var app
  /// The computer that came from Portato while this sheet is open.
  @State private var given: SavedHost?
  @State private var browser = NearbyBrowser()
  @State private var flow: PairingFlow?
  @State private var request: PairRequest?
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    PairPages(
      hasPortato: app.hasPortato, hosts: browser.hosts, isDenied: browser.isDenied,
      stage: given.map(PairingFlow.Stage.paired) ?? flow?.stage, asked: request?.name ?? "",
      foundCode: flow?.foundCode, connect: app.askPortato, find: browser.start, send: send,
      submit: { flow?.submit(verificationCode: $0, pin: $1) }, again: { if let request { send(request) } },
      cancel: cancel, close: { dismiss() }
    )
    .onDisappear {
      browser.stop()
      flow?.cancel()
    }
    // At once, and not with Done: the person can leave the app from the last page.
    .onChange(of: flow?.stage) { _, stage in if case .paired(let host) = stage { app.paired(host) } }
    .onChange(of: app.given) { _, host in
      cancel()
      given = host
    }
  }

  private func cancel() {
    flow?.cancel()
    flow = nil
  }

  private func send(_ request: PairRequest) {
    flow?.cancel()
    let flow = PairingFlow(vault: app.vault, scope: .inference)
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
  /// The first page then leads there.
  let hasPortato: Bool
  let hosts: [NearbyHost]
  let isDenied: Bool
  /// Nil: no pairing runs.
  let stage: PairingFlow.Stage?
  let asked: String
  /// See ``PairingFlow/foundCode``.
  let foundCode: String?
  /// Opens Portato. False when that did not work.
  let connect: () async -> Bool
  /// The page with the computers of this network is open. iOS asks for the network when the search starts.
  let find: () -> Void
  let send: (PairRequest) -> Void
  let submit: (_ code: String, _ pin: String) -> Void
  let again: () -> Void
  let cancel: () -> Void
  let close: () -> Void
  @State private var found: String?
  @State private var sawCodes = false
  @State private var isByHand = false
  @State private var didNotOpen = false

  private enum Page { case connect, find, wait, ask, codes, paired, failed }

  private var page: Page {
    switch stage {
    case nil: hasPortato && !isByHand ? .connect : .find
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
    NavigationStack {
      ZStack(alignment: .top) { content.id(page).transition(.stage) }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .motion(Motion.smooth, value: page)
        .background(Theme.background)
        .navigationTitle(page == .find ? "Pair a computer" : "")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
          if page == .find, hasPortato {
            ToolbarItem(placement: .topBarLeading) {
              Button("Back", systemImage: "chevron.left") { isByHand = false }
            }
          } else if page == .find || page == .connect {
            ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark", action: close) }
          }
        }
    }
    .foregroundStyle(Theme.foreground)
    .font(.ui(.subheadline))
    .tint(Theme.foreground)
    .presentationDragIndicator(.visible)
    .interactiveDismissDisabled(page == .codes)
    .onChange(of: stage, initial: true) { _, stage in
      found = Self.name(stage) ?? found
      if case .codes = stage { sawCodes = true } else if stage == nil { sawCodes = false }
    }
    .sensoryFeedback(trigger: page) { _, page in page == .paired ? .success : page == .failed ? .error : nil }
  }

  @ViewBuilder private var content: some View {
    switch page {
    case .connect:
      PairStep(
        title: "Connect with Portato",
        text: """
          Portato on this device asks you first. Legato then uses the models of the same computer. You need no PIN.
          """
      ) {
        LinkedTiles(from: "pencil.line", to: "laptopcomputer")
      } actions: {
        if didNotOpen {
          ProblemLine(text: "Legato could not open Portato. Try again, or pair without it.").padding(.bottom, 8)
        }
        AsyncButton("Open Portato") { didNotOpen = await !connect() }.buttonStyle(.portato())
        Button("Pair without it") { isByHand = true }.buttonStyle(.portato(.plain))
      }
    case .find: FindPage(hosts: hosts, isDenied: isDenied, send: send).onAppear(perform: find)
    case .wait:
      PairStep(title: isChecking ? "Checking with \(name)" : "Connecting to \(name)") {
        ProgressView().controlSize(.large)
      } actions: {
        Button("Cancel", action: cancel).buttonStyle(.portato(.secondary))
      }
    case .ask:
      PairStep(
        title: "Approve Legato on \(name)",
        text: """
          Portato on \(name) asks if this device gets Engine only access. Choose Approve there. Legato can then use \
          the models of \(name). It cannot read a conversation or a file.
          """
      ) {
        if case .asking(_, let until) = stage { Countdown(until: until) }
      } actions: {
        Button("Cancel", action: cancel).buttonStyle(.portato(.secondary))
      }
    case .codes:
      CodePage(
        name: name, foundCode: foundCode, until: until, problem: problem, isChecking: isChecking, submit: submit,
        cancel: cancel)
    case .paired:
      if case .paired(let host) = stage {
        PairStep(title: "\(host.name) is connected", text: "Your texts are checked and rewritten there now.") {
          DrawnCheck()
        } actions: {
          Button("Done", action: close).buttonStyle(.portato())
        }
      }
    case .failed:
      if case .failed(let problem) = stage {
        PairStep(title: problem.title(name), text: problem.advice(name)) {
          Image(systemName: "exclamationmark.triangle").font(.display(.largeTitle)).foregroundStyle(Theme.danger)
            .accessibilityHidden(true)
        } actions: {
          if problem.needsNewCode {
            Button("Back", action: cancel).buttonStyle(.portato())
          } else {
            Button("Try again", action: again).buttonStyle(.portato())
            Button("Back", action: cancel).buttonStyle(.portato(.plain))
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
    ScrollView {
      VStack(spacing: 12) {
        picture.frame(minHeight: 84)
        Text(title).font(.display(.title3)).accessibilityAddTraits(.isHeader)
        if let text { Text(text).foregroundStyle(Theme.secondary) }
      }
      .multilineTextAlignment(.center)
      .frame(maxWidth: 420)
      .frame(maxWidth: .infinity)
      .padding(.horizontal, 24)
      .padding(.top, 48)
    }
    .scrollBounceBehavior(.basedOnSize)
    .bottomBar(width: 468) {
      VStack(spacing: 4) { actions }.padding(.horizontal, 24)
    }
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
