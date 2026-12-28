import PortatoKit
import SwiftUI

/// Asks whether Legato, another app on this device, can use the models of a computer.
struct LegatoSheet: View {
  /// Nil: the question is over, and the sheet closes.
  let stage: LegatoAccess.Stage?
  let hosts: [SavedHost]
  /// The one that is picked.
  let host: SavedHost?
  let pick: (SavedHost) -> Void
  let allow: () -> Void
  let close: () -> Void
  @State private var last = LegatoAccess.Stage.asking
  /// What the page needs, when that is more than half of the screen.
  @State private var height: CGFloat?

  private var shown: LegatoAccess.Stage { stage ?? last }
  private var isGiven: Bool { shown == .given }
  private var isWorking: Bool { shown == .working }
  private var problem: LegatoAccess.Problem? { if case .failed(let problem) = shown { problem } else { nil } }
  private var name: String { host?.name ?? "the computer" }
  private var isAlone: Bool { hosts.count < 2 }

  var body: some View {
    ZStack(alignment: .top) {
      if isGiven { given.transition(.stage) } else { question.transition(.stage) }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    .motion(Motion.smooth, value: isGiven)
    .motion(Motion.smooth, value: problem)
    .background(Theme.surface)
    .foregroundStyle(Theme.foreground)
    .onScrollGeometryChange(for: CGFloat?.self) { page in
      // The size of the container has no insets, and the buttons are one.
      guard page.contentSize.height > page.containerSize.height + 1 else { return nil }
      return page.contentSize.height + page.contentInsets.top + page.contentInsets.bottom
    } action: { _, all in
      height = all ?? height
    }
    .presentationDetents([height.map(PresentationDetent.height) ?? .medium, .large])
    .presentationDragIndicator(.visible)
    .onChange(of: stage, initial: true) { last = stage ?? last }
    .sensoryFeedback(trigger: shown) { _, now in now == .given ? .success : problem != nil ? .error : nil }
  }

  private var question: some View {
    StagePage(
      title: isAlone ? "Let Legato use the models on \(name)?" : "Let Legato use the models of a computer?",
      text: """
        Legato can run the models there. It cannot read your conversations or your files. You can end this on \
        \(isAlone ? name : "that computer"), in Settings › Remote.
        """
    ) {
      LinkedTiles(from: "pencil.line", to: DeviceKind.icon(host?.deviceKind))
    } choices: {
      if !isAlone { computers.padding(.top, 8) }
    } actions: {
      if let problem { ProblemLine(text: problem.sentence(name)).padding(.bottom, 8).transition(.opacity) }
      Button(action: allow) {
        Text(problem == nil ? "Allow" : "Try again")
          .opacity(isWorking ? 0 : 1)
          .overlay { if isWorking { ProgressView().controlSize(.small) } }
      }
      .buttonStyle(.portato())
      .disabled(isWorking)
      .accessibilityValue(isWorking ? "In progress" : "")
      Button("Not now", action: close).buttonStyle(.portato(.plain))
    }
  }

  private var computers: some View {
    VStack(spacing: 0) {
      ForEach(hosts) { host in
        if host.id != hosts.first?.id { Divider().overlay(Theme.border).padding(.leading, 60) }
        ComputerRow(host: host, isPicked: host.id == self.host?.id) { pick(host) }
      }
    }
    .card()
    .disabled(isWorking)
    .opacity(isWorking ? 0.5 : 1)
    .motion(Motion.fast, value: isWorking)
    .motion(Motion.press, value: host?.id)
    .sensoryFeedback(.selection, trigger: host?.id)
  }

  private var given: some View {
    StagePage(title: "Legato is connected", text: "Go back to Legato.") {
      DrawnCheck()
    } actions: {
      Button("Done", action: close).buttonStyle(.portato())
    }
  }
}

private struct ComputerRow: View {
  let host: SavedHost
  let isPicked: Bool
  let pick: () -> Void

  var body: some View {
    Button(action: pick) {
      HStack(spacing: 12) {
        IconTile(systemImage: DeviceKind.icon(host.deviceKind))
        VStack(alignment: .leading, spacing: 2) {
          Text(host.name).font(.ui(.body, .medium))
          Text(DeviceKind.name(host.deviceKind)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        .multilineTextAlignment(.leading)
        Spacer(minLength: 0)
        Image(systemName: "checkmark").opacity(isPicked ? 1 : 0).accessibilityHidden(true)
      }
      .padding(12)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }
}

extension LegatoAccess.Problem {
  fileprivate func sentence(_ host: String) -> String {
    switch self {
    case .noAnswer: "\(host) does not answer. Check that Portato runs there."
    case .sharingOff: "Sharing is off on \(host). Turn it on there, in Settings › Remote."
    case .notPaired: "\(host) does not know this device any more. Pair it again in Portato."
    case .outdated: "Update Portato on \(host), then try again."
    case .notStored: "This device could not store the access."
    case .refused: "\(host) did not allow it."
    }
  }
}
