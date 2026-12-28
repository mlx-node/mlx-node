import PortatoKit
import SwiftUI

/// The PIN and the verification code that the computer shows, in the order of its dialog.
struct CodePage: View {
  let name: String
  /// The code of a found computer. The person compares it and does not type it.
  let foundCode: String?
  let until: Date?
  let problem: PairingProblem?
  let isChecking: Bool
  let submit: (_ code: String, _ pin: String) -> Void
  let cancel: () -> Void

  private enum Field { case pin, code }
  @State private var pin = ""
  @State private var code = ""
  @State private var shakes = 0
  /// The device compares the verification code by itself, so a wrong one changes neither `isChecking` nor, the second
  /// time, `problem`.
  @State private var sends = 0
  /// The end of the countdown stays while the answer is under way.
  @State private var end: Date?
  @FocusState private var focus: Field?
  @Environment(\.verticalSizeClass) private var height

  /// A phone on its side: a bar over the keyboard would cover the field, so the buttons scroll with the page.
  private var isLow: Bool { height == .compact }
  private var cleanPin: String { String(pin.filter { $0.isASCII && $0.isNumber }.prefix(6)) }
  private var cleanCode: String { String((foundCode ?? code).uppercased().filter(\.isHexDigit).prefix(8)) }
  private var canSend: Bool { cleanPin.count == 6 && cleanCode.count == 8 && !isChecking }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 20) {
        Text(foundCode == nil ? "Enter the codes from \(name)" : "Enter the PIN from \(name)")
          .font(.display(.title3)).accessibilityAddTraits(.isHeader)
        VStack(alignment: .leading, spacing: 8) {
          Text("PIN").font(.ui(.subheadline, .medium)).accessibilityHidden(true)
          input("000 000", label: "PIN", text: $pin, isWrong: problem == .wrongPin)
            .keyboardType(.numberPad)
            .focused($focus, equals: .pin)
        }
        VStack(alignment: .leading, spacing: 8) {
          Text("Verification code").font(.ui(.subheadline, .medium)).accessibilityHidden(true)
          if let foundCode {
            Text(foundCode).font(.code(.title2, .medium)).tracking(3)
              .accessibilityLabel("Verification code")
              .accessibilityValue(foundCode.map(String.init).joined(separator: " "))
            note("Check that \(name) shows the same code. If it does not, tap Cancel.")
          } else {
            input("0000-0000", label: "Verification code", text: $code, isWrong: problem == .wrongVerificationCode)
              .keyboardType(.asciiCapable)
              .textInputAutocapitalization(.characters)
              .focused($focus, equals: .code)
            note("The verification code proves that this is your computer.")
          }
        }
        if let problem { ProblemLine(text: problem.title(name)).transition(.rise) }
        if let end { PinTime(until: end) }
        if isLow { buttons.padding(.bottom, 16) }
      }
      // Not `disabled`: that takes the focus, and the keyboard closes at each wrong PIN.
      .allowsHitTesting(!isChecking)
      .frame(maxWidth: 420, alignment: .leading)
      .frame(maxWidth: .infinity)
      .padding(.horizontal, 24)
      .padding(.top, 24)
    }
    .scrollBounceBehavior(.basedOnSize)
    .bottomBar(width: 468, isOn: !isLow) { buttons.padding(.horizontal, 24) }
    .motion(Motion.fast, value: problem)
    .onAppear { focus = .pin }
    .onChange(of: until, initial: true) { _, until in end = until ?? end }
    .onChange(of: pin) { if pin.count > 7 { pin = cleanPin } }
    .onChange(of: isChecking) { answered() }
    .onChange(of: sends) { answered() }
    .sensoryFeedback(.error, trigger: shakes)
  }

  private var buttons: some View {
    HStack(spacing: 12) {
      Button("Cancel", action: cancel).buttonStyle(.portato(.secondary, scales: true))
      Button(action: send) {
        if isChecking { ProgressView().controlSize(.small) } else { Text("Pair") }
      }
      .buttonStyle(.portato(scales: true))
      .disabled(!canSend)
    }
  }

  private func input(_ prompt: String, label: String, text: Binding<String>, isWrong: Bool) -> some View {
    TextField(label, text: text, prompt: Text(prompt).foregroundStyle(Theme.borderStrong))
      .font(.code(.title2, .medium)).tracking(3)
      .autocorrectionDisabled()
      .padding(.horizontal, 16)
      .frame(minHeight: 56)
      .card(radius: Theme.controlRadius, border: isWrong ? Theme.danger : Theme.borderStrong)
      .shake(isWrong ? shakes : 0)
  }

  private func note(_ text: String) -> some View {
    Text(text).font(.ui(.footnote)).foregroundStyle(Theme.secondary).fixedSize(horizontal: false, vertical: true)
  }

  private func send() {
    guard canSend else { return }
    submit("\(cleanCode.prefix(4))-\(cleanCode.suffix(4))", cleanPin)
    sends += 1
  }

  private func answered() {
    guard !isChecking, let problem else { return }
    if problem == .wrongPin { pin = "" }
    if problem == .wrongVerificationCode { code = "" }
    focus = problem == .wrongVerificationCode && foundCode == nil ? .code : .pin
    shakes += 1
  }
}

private struct PinTime: View {
  let until: Date

  var body: some View {
    TimelineView(.periodic(from: .now, by: 1)) { context in
      let left = max(0, Int(until.timeIntervalSince(context.date).rounded()))
      Text(left > 0 ? "The PIN expires in \(Formats.clock(seconds: left))" : "The PIN expired.")
        .font(.ui(.footnote)).monospacedDigit()
        .foregroundStyle(left <= 20 ? Theme.warning : Theme.secondary)
    }
  }
}
