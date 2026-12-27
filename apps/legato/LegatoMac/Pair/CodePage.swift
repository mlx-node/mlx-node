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

  private var cleanPin: String { String(pin.filter { $0.isASCII && $0.isNumber }.prefix(6)) }
  private var cleanCode: String { String((foundCode ?? code).uppercased().filter(\.isHexDigit).prefix(8)) }
  private var canSend: Bool { cleanPin.count == 6 && cleanCode.count == 8 && !isChecking }

  var body: some View {
    VStack(alignment: .leading, spacing: 18) {
      Text(foundCode == nil ? "Enter the codes from \(name)" : "Enter the PIN from \(name)")
        .font(.display(.title2)).accessibilityAddTraits(.isHeader)
        .fixedSize(horizontal: false, vertical: true)
      VStack(alignment: .leading, spacing: 6) {
        Text("PIN").font(.ui(.callout, .medium)).accessibilityHidden(true)
        input("000 000", label: "PIN", text: $pin, isWrong: problem == .wrongPin).focused($focus, equals: .pin)
      }
      VStack(alignment: .leading, spacing: 6) {
        Text("Verification code").font(.ui(.callout, .medium)).accessibilityHidden(true)
        if let foundCode {
          Text(foundCode).font(.code(.title2, .medium)).tracking(2)
            .accessibilityLabel("Verification code")
            .accessibilityValue(foundCode.map(String.init).joined(separator: " "))
          note("Check that \(name) shows the same code. If it does not, click Cancel.")
        } else {
          input("0000-0000", label: "Verification code", text: $code, isWrong: problem == .wrongVerificationCode)
            .focused($focus, equals: .code)
          note("The verification code proves that this is your computer.")
        }
      }
      if let problem { ProblemLine(text: problem.title(name)).transition(.rise) }
      if let end { PinTime(until: end) }
      Spacer(minLength: 0)
      HStack(spacing: 8) {
        Spacer(minLength: 0)
        Button("Cancel", action: cancel).buttonStyle(.portato(.secondary, wide: false, scales: true))
        Button(isChecking ? "Checking" : "Pair", action: send)
          .buttonStyle(.portato(wide: false, scales: true))
          .disabled(!canSend)
      }
    }
    .padding(24)
    // Not `disabled`: that takes the focus at each wrong PIN.
    .allowsHitTesting(!isChecking)
    .motion(Motion.fast, value: problem)
    .motion(Motion.fast, value: isChecking)
    .onAppear { focus = .pin }
    .onChange(of: until, initial: true) { _, until in end = until ?? end }
    .onChange(of: pin) { if pin.count > 7 { pin = cleanPin } }
    .onChange(of: isChecking) { answered() }
    .onChange(of: sends) { answered() }
  }

  private func input(_ prompt: String, label: String, text: Binding<String>, isWrong: Bool) -> some View {
    TextField(label, text: text, prompt: Text(prompt).foregroundStyle(Theme.borderStrong))
      .textFieldStyle(.plain)
      .font(.code(.title2, .medium)).tracking(2)
      .autocorrectionDisabled()
      .onSubmit { if canSend { send() } else if focus == .pin, foundCode == nil { focus = .code } }
      .padding(.horizontal, 12)
      .frame(height: 44)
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
