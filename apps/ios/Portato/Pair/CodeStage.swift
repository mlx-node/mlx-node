import PortatoKit
import SwiftUI

/// The PIN and the verification code that the host shows, in the order of its dialog.
struct CodeStage: View {
  let name: String
  /// The code of a found host. The person compares it and does not type it.
  let foundCode: String?
  let until: Date?
  let problem: PairingProblem?
  let isChecking: Bool
  let submit: (_ code: String, _ pin: String) -> Void
  let cancel: () -> Void

  private enum Field { case code, pin }
  @State private var code = ""
  @State private var pin = ""
  @State private var codeProblem: String?
  @State private var pinProblem: String?
  @State private var otherProblem: String?
  @State private var codeShakes = 0
  @State private var pinShakes = 0
  /// A fast host can answer between two frames, so the stage alone does not show that an answer came.
  @State private var isWaiting = false
  @State private var sends = 0
  @State private var shownSends = 0
  @FocusState private var focus: Field?

  private var cleanCode: String { String((foundCode ?? code).uppercased().filter(\.isHexDigit).prefix(8)) }
  private var cleanPin: String { String(pin.filter { $0.isASCII && $0.isNumber }.prefix(6)) }
  private var isBusy: Bool { isChecking || isWaiting }
  private var isAnswered: Bool { isWaiting && shownSends == sends && !isChecking }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 20) {
        Text(foundCode == nil ? "Enter the codes from \(name)" : "Enter the PIN from \(name)")
          .font(.display(.title3)).accessibilityAddTraits(.isHeader)
        CodeCells(
          label: "PIN", groups: [3, 3], separator: nil, text: $pin, problem: pinProblem, isFocused: focus == .pin
        )
        .keyboardType(.numberPad)
        .focused($focus, equals: .pin)
        .shake(pinShakes)
        if foundCode != nil {
          CodeCells(
            label: "Verification code", groups: [4, 4], separator: "-", text: .constant(cleanCode), problem: nil,
            isFocused: false, note: "Check that \(name) shows the same code. If it does not, tap Cancel.", isFixed: true)
        } else {
          CodeCells(
            label: "Verification code", groups: [4, 4], separator: "-", text: $code, problem: codeProblem,
            isFocused: focus == .code, note: "The verification code proves that this is your computer."
          )
          .keyboardType(.asciiCapable)
          .focused($focus, equals: .code)
          .shake(codeShakes)
        }
        if let otherProblem { ProblemLine(text: otherProblem) }
        if let until { PinTime(until: until) }
      }
      // Not `disabled`: that takes the focus, and the keyboard closes at each wrong PIN.
      .allowsHitTesting(!isBusy)
      .frame(maxWidth: 420, alignment: .leading)
      .frame(maxWidth: .infinity)
      .padding(.horizontal, 24)
      .padding(.top, 32)
    }
    .scrollBounceBehavior(.basedOnSize)
    .safeAreaInset(edge: .bottom) {
      HStack(spacing: 12) {
        Button("Cancel", action: cancel).buttonStyle(.portato(.secondary))
        Button(action: send) {
          if isBusy { ProgressView().controlSize(.small) } else { Text("Pair") }
        }
        .buttonStyle(.portato())
        .disabled(isBusy || cleanCode.count < 8 || cleanPin.count < 6)
      }
      .frame(maxWidth: 420)
      .padding(.horizontal, 24)
      .padding(.vertical, 12)
    }
    .onAppear {
      focus = .pin
      show(problem)
    }
    .onChange(of: code) {
      // Not for the case alone: a rewrite during fast typing loses the next letters.
      if code.count != cleanCode.count { code = cleanCode }
      if !code.isEmpty { codeProblem = nil }
    }
    .onChange(of: pin) {
      if pin != cleanPin { pin = cleanPin }
      if !pin.isEmpty { pinProblem = nil }
    }
    .onChange(of: cleanPin.count == 6) { _, isFull in
      // With a found code the person taps Pair, so that there is time to compare it.
      guard isFull, foundCode == nil else { return }
      if cleanCode.count == 8 { send() } else { focus = .code }
    }
    .onChange(of: cleanCode.count == 8) { _, isFull in
      guard isFull else { return }
      if cleanPin.count == 6 { send() } else { focus = .pin }
    }
    .task(id: sends) {
      guard sends > 0 else { return }
      try? await Task.sleep(for: .milliseconds(400))
      if !Task.isCancelled { shownSends = sends }
    }
    .onChange(of: isAnswered) { _, isAnswered in
      guard isAnswered else { return }
      isWaiting = false
      show(problem)
    }
    .sensoryFeedback(.error, trigger: codeShakes + pinShakes)
  }

  private func send() {
    let (code, pin) = (cleanCode, cleanPin)
    guard !isBusy, pin.count == 6, code.count == 8 else { return }
    otherProblem = nil
    isWaiting = true
    sends += 1
    submit("\(code.prefix(4))-\(code.suffix(4))", pin)
  }

  private func show(_ problem: PairingProblem?) {
    switch problem {
    case nil: break
    case .wrongVerificationCode:
      codeProblem = problem?.title(name)
      code = ""
      codeShakes += 1
      focus = .code
    case .wrongPin:
      pinProblem = problem?.title(name)
      pin = ""
      pinShakes += 1
      focus = .pin
    case .some(let other): otherProblem = other.title(name)
    }
  }
}

/// Cells over one real text field, so that paste works and VoiceOver reads one field.
private struct CodeCells: View {
  let label: String
  let groups: [Int]
  let separator: String?
  @Binding var text: String
  let problem: String?
  let isFocused: Bool
  var note: String?
  /// Shows the text and takes no typing.
  var isFixed = false

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      Text(label).font(.ui(.subheadline, .medium)).accessibilityHidden(true)
      if isFixed {
        cells
          .accessibilityElement(children: .ignore)
          .accessibilityLabel(label)
          .accessibilityValue(text.map(String.init).joined(separator: " "))
      } else {
        ZStack {
          TextField("", text: $text)
            .textInputAutocapitalization(.characters)
            .autocorrectionDisabled()
            .foregroundStyle(.clear)
            .tint(.clear)
            .frame(height: 52)
            .accessibilityLabel(label)
            .accessibilityHint(problem ?? note ?? "")
          cells.allowsHitTesting(false).accessibilityHidden(true)
        }
      }
      if let problem {
        ProblemLine(text: problem)
      } else if let note {
        Text(note).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
    }
    .dynamicTypeSize(...DynamicTypeSize.accessibility2)
  }

  private var cells: some View {
    let characters = Array(text.uppercased())
    return HStack(spacing: 5) {
      ForEach(Array(groups.enumerated()), id: \.offset) { group, size in
        if group > 0 {
          if let separator { Text(separator).foregroundStyle(Theme.tertiary) } else { Spacer().frame(width: 8) }
        }
        let start = groups.prefix(group).reduce(0, +)
        ForEach(start..<start + size, id: \.self) { index in
          cell(characters.indices.contains(index) ? String(characters[index]) : "", isNext: index == characters.count)
        }
      }
    }
  }

  private func cell(_ character: String, isNext: Bool) -> some View {
    Text(character)
      .font(.code(.title3, .medium))
      .minimumScaleFactor(0.6)
      .frame(maxWidth: .infinity, minHeight: 48)
      .background(isFixed ? Theme.surface : Theme.muted, in: .rect(cornerRadius: 10, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: 10, style: .continuous)
          .strokeBorder(
            problem != nil ? Theme.danger : isFocused && isNext ? Theme.foreground : Theme.border,
            lineWidth: isFocused && isNext ? 1.5 : 1)
      }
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
