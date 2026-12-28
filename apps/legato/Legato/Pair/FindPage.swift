import PortatoKit
import SwiftUI

/// The computers on this network, and the two other ways to one: its address, or a pairing code.
struct FindPage: View {
  let hosts: [NearbyHost]
  let isDenied: Bool
  let send: (PairRequest) -> Void

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 24) {
        Text("Portato runs models on your own Mac or Spark. Pair it once, and Legato uses them, also away from home.")
          .foregroundStyle(Theme.secondary)
        VStack(alignment: .leading, spacing: 8) {
          HStack(spacing: 8) {
            GroupLabel(title: "On this network")
            if !isDenied { Spinner().accessibilityLabel("Looking for computers") }
          }
          .padding(.horizontal, 4)
          if isDenied { NetworkDenied() } else if hosts.isEmpty { NoComputer() } else {
            VStack(spacing: 0) {
              ForEach(hosts) { host in
                if host.id != hosts.first?.id { RowLine().padding(.leading, 60) }
                ComputerRow(host: host) { send(.nearby(host)) }
              }
            }
            .card()
          }
        }
        ByHand(send: send)
      }
      .padding(20)
      .readableWidth()
    }
    .scrollDismissesKeyboard(.interactively)
    .motion(Motion.smooth, value: hosts)
  }
}

private struct ComputerRow: View {
  let host: NearbyHost
  let pair: () -> Void
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    let layout =
      type.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 12)) : AnyLayout(HStackLayout(spacing: 12))
    layout {
      HStack(spacing: 12) {
        IconTile(systemImage: ComputerKind.icon(host.deviceKind))
        VStack(alignment: .leading, spacing: 2) {
          Text(host.name).font(.ui(.body, .medium))
          Text(host.canPair ? ComputerKind.name(host.deviceKind) : "Sharing is off there")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        .accessibilityElement(children: .combine)
        Spacer(minLength: 0)
      }
      if host.canPair {
        Button("Pair", action: pair).buttonStyle(.portato(wide: type.isAccessibilitySize, scales: true))
          .accessibilityLabel("Pair with \(host.name)")
      }
    }
    .padding(12)
  }
}

private struct NoComputer: View {
  @State private var isLate = false

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      Text(isLate ? "No computer found yet" : "Looking for computers").font(.ui(.body, .medium))
      if isLate {
        NumberedStep(number: 1, text: "Open Portato on your computer.")
        NumberedStep(number: 2, text: "Go to Settings, then Remote.")
        NumberedStep(number: 3, text: "Under Sharing mode, choose Engine only or Full control.")
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(16)
    .card()
    .motion(Motion.smooth, value: isLate)
    .task {
      try? await Task.sleep(for: .seconds(4))
      if !Task.isCancelled { isLate = true }
    }
  }
}

private struct NetworkDenied: View {
  @Environment(\.openURL) private var openURL

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      ProblemLine(text: "Legato cannot look for computers on this network", tone: .warning)
      Text("Allow Local Network for Legato in Settings, or enter an address below.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      Button("Open Settings") {
        if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
      }
      .buttonStyle(.portato(.secondary, scales: true))
    }
    .padding(16)
    .card()
  }
}

private struct ByHand: View {
  let send: (PairRequest) -> Void

  private enum Way { case address, code }
  @State private var open: Way?
  @State private var address = ""
  @State private var port = "8443"
  @State private var code = ""
  @State private var problem: String?

  var body: some View {
    VStack(spacing: 0) {
      head(.address, "Enter an address", "network")
      if open == .address {
        VStack(alignment: .leading, spacing: 12) {
          HStack(spacing: 8) {
            input("192.168.1.42", label: "Address", text: $address).keyboardType(.URL)
            input("8443", label: "Port", text: $port).keyboardType(.numberPad).frame(width: 92)
          }
          if let problem { ProblemLine(text: problem) }
          Button("Connect", action: connect).buttonStyle(.portato(scales: true))
        }
        .padding([.horizontal, .bottom], 16)
        .transition(.opacity)
      }
      RowLine()
      head(.code, "Paste a pairing code", "doc.on.clipboard")
      if open == .code {
        VStack(alignment: .leading, spacing: 12) {
          Text("In Portato on the computer, choose Copy pairing code and send it to this device.")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          HStack(spacing: 8) {
            input("portato-pair-v1:…", label: "Pairing code", text: $code)
            PasteButton(payloadType: String.self) { texts in
              guard let text = texts.first else { return }
              Task { @MainActor in code = text.trimmingCharacters(in: .whitespacesAndNewlines) }
            }
            .labelStyle(.iconOnly)
            .buttonBorderShape(.roundedRectangle(radius: Theme.wellRadius))
            .pasteTint()
          }
          if let problem { ProblemLine(text: problem) }
          Button("Pair", action: useCode).buttonStyle(.portato(scales: true))
        }
        .padding([.horizontal, .bottom], 16)
        .transition(.opacity)
      }
    }
    .card()
    .motion(Motion.smooth, value: open)
    .onChange(of: open) { problem = nil }
  }

  private func head(_ way: Way, _ title: String, _ icon: String) -> some View {
    Button { open = open == way ? nil : way } label: {
      HStack(spacing: 12) {
        Image(systemName: icon).iconColumn(24).foregroundStyle(Theme.secondary)
        Text(title)
        Spacer(minLength: 0)
        Image(systemName: "chevron.down").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
          .rotationEffect(.degrees(open == way ? 180 : 0))
      }
      .row()
    }
    .buttonStyle(.row)
    .accessibilityValue(open == way ? "Open" : "Closed")
  }

  private func input(_ prompt: String, label: String, text: Binding<String>) -> some View {
    TextField(label, text: text, prompt: Text(prompt).foregroundStyle(Theme.tertiary))
      .font(.ui(.subheadline))
      .textInputAutocapitalization(.never)
      .autocorrectionDisabled()
      .padding(.horizontal, 12)
      .frame(minHeight: 44)
      .well()
  }

  private func connect() {
    let host = address.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !host.isEmpty else { return problem = "Type the address of the computer." }
    guard let number = Int(port), (1...65_535).contains(number) else {
      return problem = "The port is a number from 1 to 65535."
    }
    send(.address(host, number))
  }

  private func useCode() {
    let text = code.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !text.isEmpty else { return problem = "Paste the pairing code from the computer." }
    send(.code(text))
  }
}
