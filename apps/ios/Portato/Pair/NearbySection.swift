import PortatoKit
import SwiftUI

enum DeviceKind {
  static func name(_ kind: String?) -> String {
    switch kind {
    case "mac": "Mac"
    case "rtx-spark": "RTX Spark"
    case "dgx-spark": "DGX Spark"
    default: "Computer"
    }
  }
  static func icon(_ kind: String?) -> String { kind == "mac" ? "laptopcomputer" : "desktopcomputer" }
}

/// The hosts that Bonjour finds, as a live list.
struct NearbySection: View {
  let hosts: [NearbyHost]
  let isDenied: Bool
  let pair: (NearbyHost) -> Void
  @State private var isLate = false
  @Environment(\.openURL) private var openURL

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack(spacing: 8) {
        GroupLabel(title: "On this network")
        if !isDenied { Spinner(tone: .neutral).accessibilityLabel("Looking for computers") }
      }
      if isDenied {
        denied
      } else if hosts.isEmpty {
        empty
      } else {
        VStack(spacing: 0) {
          ForEach(hosts) { host in
            if host.id != hosts.first?.id { Divider().overlay(Theme.border).padding(.leading, 60) }
            NearbyRow(host: host) { pair(host) }
          }
        }
        .card()
      }
    }
    .motion(Motion.smooth, value: hosts)
    .motion(Motion.smooth, value: isLate)
    .task {
      try? await Task.sleep(for: .seconds(4))
      if !Task.isCancelled { isLate = true }
    }
  }

  private var denied: some View {
    VStack(alignment: .leading, spacing: 12) {
      ProblemLine(text: "Portato cannot look for computers on this network", tone: .warning)
      Text("Allow Local Network for Portato in Settings. You can also enter an address below.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      Button("Open Settings") {
        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
      }
      .buttonStyle(.portato(.secondary))
    }
    .padding(16)
    .background(Tone.warning.fill, in: .rect(cornerRadius: Theme.cardRadius, style: .continuous))
  }

  private var empty: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text(isLate ? "No computer found yet" : "Looking for computers").font(.ui(.body, .medium))
      if isLate {
        step(1, "Open Portato on your computer.")
        step(2, "Go to Settings, then Remote.")
        step(3, "Under Sharing mode, choose Full control or Engine only.")
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(16)
    .card()
  }

  private func step(_ number: Int, _ text: String) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      Text("\(number)").font(.ui(.footnote, .medium)).monospacedDigit().foregroundStyle(Theme.tertiary)
      Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
    }
    .accessibilityElement(children: .combine)
  }
}

private struct NearbyRow: View {
  let host: NearbyHost
  let pair: () -> Void
  @Environment(\.dynamicTypeSize) private var size

  var body: some View {
    let layout = size.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 12)) : AnyLayout(HStackLayout(spacing: 12))
    layout {
      HStack(spacing: 12) {
        IconTile(systemImage: DeviceKind.icon(host.deviceKind))
        VStack(alignment: .leading, spacing: 2) {
          Text(host.name).font(.ui(.body, .medium))
          Text(host.canPair ? DeviceKind.name(host.deviceKind) : "Remote access is off")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        .accessibilityElement(children: .combine)
        Spacer(minLength: 0)
      }
      if host.canPair {
        Button("Pair", action: pair).buttonStyle(.portato(.primary, wide: size.isAccessibilitySize))
          .accessibilityLabel("Pair with \(host.name)")
      }
    }
    .padding(12)
  }
}
