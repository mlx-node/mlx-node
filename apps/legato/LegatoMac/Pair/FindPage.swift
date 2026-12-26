import PortatoKit
import SwiftUI

/// The computers on this network, and the two other ways to one: its address, or a pairing code.
struct FindPage: View {
  let hosts: [NearbyHost]
  let isDenied: Bool
  let send: (PairRequest) -> Void
  let close: () -> Void

  var body: some View {
    VStack(spacing: 0) {
      ScrollView {
        VStack(alignment: .leading, spacing: 20) {
          VStack(alignment: .leading, spacing: 6) {
            Text("Pair a computer").font(.display(.title2)).accessibilityAddTraits(.isHeader)
            Text(
              "Portato runs models on another Mac or a Spark. Pair it once, and Legato uses them, also from elsewhere."
            )
            .foregroundStyle(Theme.secondary)
            .fixedSize(horizontal: false, vertical: true)
          }
          VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
              GroupLabel(title: "On this network")
              if !isDenied { Spinner().accessibilityLabel("Looking for computers") }
            }
            .padding(.horizontal, 4)
            if isDenied {
              NetworkDenied()
            } else if hosts.isEmpty {
              NoComputer()
            } else {
              VStack(spacing: 0) {
                ForEach(hosts) { host in
                  if host.id != hosts.first?.id { RowLine() }
                  NearbyRow(host: host) { send(.nearby(host)) }
                }
              }
              .card()
            }
          }
          ByHand(send: send)
        }
        .padding([.horizontal, .top], 24)
        .padding(.bottom, 12)
      }
      .scrollBounceBehavior(.basedOnSize)
      HStack {
        Spacer(minLength: 0)
        Button("Cancel", action: close).buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
      .padding([.horizontal, .bottom], 24)
      .padding(.top, 12)
    }
    .motion(Motion.smooth, value: hosts)
  }
}

private struct NearbyRow: View {
  let host: NearbyHost
  let pair: () -> Void

  var body: some View {
    HStack(spacing: 12) {
      IconTile(systemImage: ComputerKind.icon(host.deviceKind))
      VStack(alignment: .leading, spacing: 2) {
        Text(host.name).font(.ui(.callout, .medium))
        Text(host.canPair ? ComputerKind.name(host.deviceKind) : "Sharing is off there")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .accessibilityElement(children: .combine)
      if host.canPair {
        Button("Pair", action: pair).buttonStyle(.portato(wide: false, scales: true))
          .accessibilityLabel("Pair with \(host.name)")
      }
    }
    .padding(10)
  }
}

private struct NoComputer: View {
  @State private var isLate = false

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      Text(isLate ? "No computer found yet" : "Looking for computers").font(.ui(.callout, .medium))
      if isLate {
        NumberedStep(number: 1, text: "Open Portato on the other computer.")
        NumberedStep(number: 2, text: "Go to Settings, then Remote.")
        NumberedStep(number: 3, text: "Under Sharing mode, choose Engine only or Full control.")
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(14)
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

  private static let page = URL(
    string: "x-apple.systempreferences:com.apple.preference.security?Privacy_LocalNetwork")

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      ProblemLine(text: "Legato may not look for computers on this network", tone: .warning)
      Text("In System Settings, open Privacy & Security, then Local Network, and switch Legato on. Or use a way below.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        .fixedSize(horizontal: false, vertical: true)
      Button("Open System Settings") { if let page = Self.page { openURL(page) } }
        .buttonStyle(.portato(.secondary, wide: false, scales: true))
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(14)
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
        VStack(alignment: .leading, spacing: 10) {
          HStack(spacing: 8) {
            input("192.168.1.42", label: "Address", text: $address, submit: connect)
            input("8443", label: "Port", text: $port, submit: connect).frame(width: 84)
            Button("Connect", action: connect).buttonStyle(.portato(wide: false, scales: true))
          }
          if let problem { ProblemLine(text: problem) }
        }
        .padding([.horizontal, .bottom], 14)
        .transition(.opacity)
      }
      RowLine()
      head(.code, "Paste a pairing code", "doc.on.clipboard")
      if open == .code {
        VStack(alignment: .leading, spacing: 10) {
          Text("In Portato on the computer, choose Copy pairing code and send it to this Mac.")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .fixedSize(horizontal: false, vertical: true)
          HStack(spacing: 8) {
            input("portato-pair-v1:", label: "Pairing code", text: $code, submit: useCode)
            Button("Pair", action: useCode).buttonStyle(.portato(wide: false, scales: true))
          }
          if let problem { ProblemLine(text: problem) }
        }
        .padding([.horizontal, .bottom], 14)
        .transition(.opacity)
      }
    }
    .card()
    .motion(Motion.smooth, value: open)
    .motion(Motion.fast, value: problem)
    .onChange(of: open) { problem = nil }
  }

  private func head(_ way: Way, _ title: String, _ icon: String) -> some View {
    Button {
      open = open == way ? nil : way
    } label: {
      HStack(spacing: 10) {
        Image(systemName: icon).iconColumn(20).foregroundStyle(Theme.secondary)
        Text(title)
        Spacer(minLength: 0)
        Image(systemName: "chevron.down").font(.ui(.caption, .medium)).foregroundStyle(Theme.tertiary)
          .rotationEffect(.degrees(open == way ? 180 : 0))
      }
      .row()
    }
    .buttonStyle(.row)
    .accessibilityValue(open == way ? "Open" : "Closed")
  }

  private func input(_ prompt: String, label: String, text: Binding<String>, submit: @escaping () -> Void) -> some View
  {
    TextField(label, text: text, prompt: Text(prompt).foregroundStyle(Theme.tertiary))
      .textFieldStyle(.plain)
      .autocorrectionDisabled()
      .onSubmit(submit)
      .padding(.horizontal, 10)
      .frame(minHeight: 32)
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
