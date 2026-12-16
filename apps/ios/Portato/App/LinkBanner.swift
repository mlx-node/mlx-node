import PortatoKit
import SwiftUI

extension LinkProblem {
  func sentence(_ saved: SavedHost) -> String {
    let host = saved.name
    return switch self {
    case .unreachable:
      "\(host) does not answer. Check that it is on and \(saved.hasRelay ? "has Internet" : "on this network")."
    case .hostOffline: "\(host) is not connected to Cloudflare now. Check that it is on."
    case .sharingOff: "Sharing is off on \(host). Open Settings › Remote there and turn it on."
    case .controlOff: "\(host) shares only its engine now. Open Settings › Remote there and choose Full control."
    case .notPaired: "\(host) does not know this device any more. Pair it again."
    case .identityChanged: "The computer that answers is not the one you paired as \(host). Nothing was sent to it."
    }
  }
  var needsPairing: Bool { self == .notPaired || self == .identityChanged }
}

extension EnvironmentValues {
  /// The open host is the demo, so this device keeps nothing of it.
  @Entry var isDemo = false
}

/// One slim line under the toolbar while the host is not connected, and always in the demo.
private struct LinkBanner: View {
  let session: HostSession
  @Environment(Portato.self) private var portato
  @Environment(Navigator.self) private var navigator
  @State private var isLate = false
  /// Why the link was down before this try. The line stays during the try, so that the page does not jump.
  @State private var last: LinkProblem?

  var body: some View {
    Group {
      switch session.link {
      case .online:
        if session.isDemo {
          row("theatermasks", "This is a demo. Nothing here is real.", .neutral) {
            Button("Leave") { portato.leaveDemo() }.bannerButton().accessibilityLabel("Leave the demo")
          }
        }
      case .connecting:
        if let last {
          row(text: last.sentence(session.host)) { Spinner(tone: .neutral) }
        } else if isLate {
          row(text: "Connecting to \(session.host.name)…") { Spinner(tone: .neutral) }
        }
      case .offline(let problem, let retryAt):
        row(text: problem.sentence(session.host)) {
          if problem.needsPairing {
            Button("Pair again") { navigator.isPairing = true }.bannerButton()
          } else if let retryAt {
            VStack(alignment: .trailing, spacing: 0) {
              AsyncButton(action: { await session.retry() }) { Text("Try again") }.bannerButton()
              TimelineView(.periodic(from: .now, by: 1)) { context in
                Text("in \(max(0, Int(retryAt.timeIntervalSince(context.date).rounded(.up)))) s")
                  .font(.ui(.caption)).monospacedDigit().foregroundStyle(Theme.tertiary)
              }
              .accessibilityLabel("Trying again by itself soon")
            }
          }
        }
      }
    }
    .motion(Motion.smooth, value: session.link)
    .onChange(of: session.link, initial: true) { _, link in
      switch link {
      case .online: last = nil
      case .connecting: break
      case .offline(let problem, _): last = problem
      }
    }
    .task(id: session.link == .connecting) {
      isLate = false
      guard session.link == .connecting else { return }
      try? await Task.sleep(for: .seconds(1))
      if !Task.isCancelled { isLate = true }
    }
  }

  private func row(text: String, @ViewBuilder end: () -> some View) -> some View {
    row("wifi.exclamationmark", text, .warning, end: end)
  }

  private func row(_ icon: String, _ text: String, _ tone: Tone, @ViewBuilder end: () -> some View) -> some View {
    HStack(spacing: 12) {
      Image(systemName: icon).foregroundStyle(tone.color).accessibilityHidden(true)
      Text(text).fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
      end()
    }
    .font(.ui(.footnote))
    .padding(.horizontal, 14)
    .padding(.vertical, 8)
    .frame(minHeight: 44)
    .background(tone.fill, in: .rect(cornerRadius: Theme.panelRadius, style: .continuous))
    .background(Theme.background, in: .rect(cornerRadius: Theme.panelRadius, style: .continuous))
    .padding(.horizontal, 16)
    .padding(.vertical, 4)
    .readableWidth()
    .transition(.opacity)
    .accessibilityElement(children: .contain)
  }
}

extension View {
  fileprivate func bannerButton() -> some View {
    font(.ui(.footnote, .medium)).foregroundStyle(Theme.foreground).buttonStyle(.plain)
      .frame(minHeight: 28).contentShape(.rect)
  }

  func linkBanner(_ session: HostSession) -> some View {
    safeAreaInset(edge: .top, spacing: 0) { LinkBanner(session: session) }
  }
}
