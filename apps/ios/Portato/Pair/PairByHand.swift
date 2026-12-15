import SwiftUI

/// The two other ways to a host: its address, or a pairing code.
struct PairByHand: View {
  let send: (PairRequest) -> Void
  /// A form opened; it can be below the end of the screen.
  let opened: () -> Void

  private enum Way { case address, code }
  @State private var open: Way?
  @State private var address = ""
  @State private var port = "8443"
  @State private var code = ""
  @State private var problem: String?
  @FocusState private var isFocused: Bool

  var body: some View {
    VStack(spacing: 0) {
      row(.address, "Enter an address", "network")
      if open == .address { addressForm }
      Divider().overlay(Theme.border)
      row(.code, "Paste a pairing code", "doc.on.clipboard")
      if open == .code { codeForm }
    }
    .card()
    .motion(Motion.smooth, value: open)
    .onChange(of: open) {
      problem = nil
      if open != nil { opened() }
    }
  }

  private func row(_ way: Way, _ title: String, _ icon: String) -> some View {
    Button {
      open = open == way ? nil : way
      isFocused = open == .address
    } label: {
      HStack(spacing: 12) {
        Image(systemName: icon).iconColumn(24).foregroundStyle(Theme.secondary)
        Text(title)
        Spacer()
        Image(systemName: "chevron.down").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
          .rotationEffect(.degrees(open == way ? 180 : 0))
      }
      .font(.ui(.subheadline))
      .padding(.horizontal, 16)
      .frame(minHeight: 52)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityValue(open == way ? "Open" : "Closed")
  }

  private var addressForm: some View {
    VStack(alignment: .leading, spacing: 12) {
      HStack(spacing: 8) {
        TextField("192.168.1.42", text: $address)
          .keyboardType(.URL).textContentType(.URL).textInputAutocapitalization(.never).autocorrectionDisabled()
          .focused($isFocused)
          .field()
          .accessibilityLabel("Address")
        TextField("8443", text: $port)
          .keyboardType(.numberPad)
          .field()
          .frame(width: 92)
          .accessibilityLabel("Port")
      }
      if let problem { ProblemLine(text: problem) }
      Button("Connect") {
        let host = address.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !host.isEmpty else { return problem = "Type the address of the other device." }
        guard let number = Int(port), (1...65_535).contains(number) else {
          return problem = "The port is a number from 1 to 65535."
        }
        problem = nil
        send(.address(host, number))
      }
      .buttonStyle(.portato())
    }
    .padding([.horizontal, .bottom], 16)
    .transition(.opacity)
  }

  private var codeForm: some View {
    VStack(alignment: .leading, spacing: 12) {
      Text("On the other device, choose Copy pairing code and send it to this device.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      HStack(spacing: 8) {
        TextField("portato-pair-v1:…", text: $code)
          .textInputAutocapitalization(.never).autocorrectionDisabled()
          .field()
          .accessibilityLabel("Pairing code")
        PasteButton(payloadType: String.self) { strings in
          if let text = strings.first { code = text.trimmingCharacters(in: .whitespacesAndNewlines) }
        }
        .labelStyle(.iconOnly)
        .buttonBorderShape(.roundedRectangle(radius: 12))
      }
      if let problem { ProblemLine(text: problem) }
      Button("Pair") {
        let text = code.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { return problem = "Paste the pairing code from the other device." }
        problem = nil
        send(.code(text))
      }
      .buttonStyle(.portato())
    }
    .padding([.horizontal, .bottom], 16)
    .transition(.opacity)
  }
}

extension View {
  /// A one line text field on a muted well.
  func field(isWrong: Bool = false) -> some View {
    font(.body)
      .padding(.horizontal, 12)
      .frame(minHeight: 44)
      .background(Theme.muted, in: .rect(cornerRadius: Theme.wellRadius, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: Theme.wellRadius, style: .continuous)
          .strokeBorder(isWrong ? Theme.danger : Theme.border, lineWidth: 1)
      }
  }
}
