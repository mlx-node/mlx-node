import PortatoKit
import SwiftUI

/// What every bound control shares: its name in the fence state, and whether it can change it now.
struct Bound {
  let part: UiPart
  let scope: UiScope

  var name: String? { part.node.string("bind") }
  var label: String { part.node.string("label") ?? "" }
  var isEnabled: Bool { scope.fence != nil && name.map(scope.act.canSet) == true && !part.node.flag("disabled") }

  /// The value shows at once; the host gets it a moment later.
  func send(_ value: JSON) {
    guard isEnabled, let fence = scope.fence, let name else { return }
    scope.act.input(fence, name, value)
  }
}

struct FieldLabel: View {
  let text: String

  var body: some View {
    if !text.isEmpty { Text(text).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true) }
  }
}

/// The desktop's slider: a thin track, a round thumb, a bubble with the value while the finger is down, and a readout
/// that rolls.
struct UiSlider: View {
  let part: UiPart
  let scope: UiScope
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var held: Double?
  @ScaledMetric(relativeTo: .body) private var thumb: CGFloat = 22
  @State private var bubble: CGFloat = 0

  private var bound: Bound { Bound(part: part, scope: scope) }
  private var range: UiRange { UiRange(part.node) }
  private var value: Double { held ?? part.value?.double ?? range.start }

  private func readout(_ value: Double) -> String {
    let unit = part.node.string("unit"), range = range
    let ends = [range.min ?? 0, range.max ?? 0]
    var style = UiNumberStyle(ends + [range.step], unit: unit)
    style.years = UiNumberStyle(ends, unit: unit).years
    return UiNumbers.withUnit(UiNumbers.text(value, style), unit)
  }

  private func move(to share: CGFloat) {
    let range = range, low = range.min ?? 0, high = range.max ?? low
    let next = range.snap(low + (high - low) * Double(share))
    if held == nil {
      withAnimation(Motion.pick(Motion.press, reduce: reduce)) { held = next }
    } else if next != held {
      held = next
    } else {
      return
    }
    bound.send(.number(next))
  }

  private func release() {
    guard held != nil else { return }
    withAnimation(Motion.pick(Motion.press, reduce: reduce)) { held = nil }
  }

  var body: some View {
    let bound = bound, range = range, value = value
    let low = range.min ?? 0, high = range.max ?? low
    VStack(alignment: .leading, spacing: 8) {
      HStack(alignment: .firstTextBaseline) {
        FieldLabel(text: bound.label)
        Spacer(minLength: 8)
        UiNumber(text: readout(value), value: value).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
      }
      GeometryReader { proxy in
        let width = proxy.size.width
        let share = high > low ? Swift.min(1, Swift.max(0, (value - low) / (high - low))) : 0
        let x = thumb / 2 + (width - thumb) * share
        ZStack(alignment: .leading) {
          Theme.controlTrack
            .overlay(alignment: .leading) { Theme.controlFill.frame(width: x - thumb / 2) }
            .frame(height: 6)
            .clipShape(.capsule)
            .padding(.horizontal, thumb / 2)
          ControlThumb(fill: Theme.controlThumb)
            .frame(width: thumb, height: thumb)
            .scaleEffect(held != nil && !reduce ? 1.16 : 1)
            .position(x: x, y: proxy.size.height / 2)
          if held != nil {
            Text(readout(value))
              .font(.ui(.footnote, .medium))
              .monospacedDigit()
              .foregroundStyle(Theme.background)
              .padding(.horizontal, 12)
              .frame(minHeight: 28)
              .background(Theme.foreground, in: .capsule)
              .fixedSize()
              .onGeometryChange(for: CGFloat.self, of: \.size.width) { bubble = $0 }
              // Over the finger, and never past the ends of the slider.
              .position(
                x: bubble < width ? Swift.min(width - bubble / 2, Swift.max(bubble / 2, x)) : width / 2,
                y: proxy.size.height / 2 - thumb / 2 - 32
              )
              .transition(reduce ? .opacity : .scale(scale: 0.8, anchor: .bottom).combined(with: .opacity))
          }
        }
        .contentShape(.rect)
        .gesture(
          SidewaysPan(
            isOn: bound.isEnabled, moved: { move(to: ($0.x - thumb / 2) / max(1, width - thumb)) }, ended: release)
        )
        .onTapGesture { point in
          guard bound.isEnabled else { return }
          move(to: (point.x - thumb / 2) / max(1, width - thumb))
          release()
        }
      }
      .frame(height: thumb + 4)
    }
    // As one layer, or the track shows through the thumb.
    .compositingGroup()
    .opacity(bound.isEnabled ? 1 : 0.6)
    .sensoryFeedback(.selection, trigger: held) { old, new in old != nil && new != nil }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(bound.label.isEmpty ? "Slider" : bound.label)
    .accessibilityValue(readout(value))
    .accessibilityAdjustableAction { direction in
      bound.send(.number(range.next(value, up: direction == .increment)))
    }
    .disabled(!bound.isEnabled)
  }
}

/// A drag along a slider or a chart. A drag up or down stays with the thread, and the sidebar waits until this one gave
/// up.
struct SidewaysPan: UIGestureRecognizerRepresentable {
  let isOn: Bool
  let moved: (_ point: CGPoint) -> Void
  let ended: () -> Void
  /// The system took the finger away, for a call or an alert. Without it that is an end like the others.
  var cancelled: (() -> Void)?

  final class Coordinator: NSObject, UIGestureRecognizerDelegate {
    var isOn = false

    func gestureRecognizerShouldBegin(_ recognizer: UIGestureRecognizer) -> Bool {
      guard isOn, let pan = recognizer as? UIPanGestureRecognizer else { return false }
      let speed = pan.velocity(in: pan.view)
      return abs(speed.x) > abs(speed.y)
    }

    func gestureRecognizer(
      _ recognizer: UIGestureRecognizer, shouldBeRequiredToFailBy other: UIGestureRecognizer
    ) -> Bool {
      other is UIPanGestureRecognizer
    }
  }

  func makeCoordinator(converter: CoordinateSpaceConverter) -> Coordinator { Coordinator() }

  func makeUIGestureRecognizer(context: Context) -> UIPanGestureRecognizer {
    let pan = UIPanGestureRecognizer()
    pan.maximumNumberOfTouches = 1
    pan.delegate = context.coordinator
    context.coordinator.isOn = isOn
    return pan
  }

  func updateUIGestureRecognizer(_ pan: UIPanGestureRecognizer, context: Context) { context.coordinator.isOn = isOn }

  func handleUIGestureRecognizerAction(_ pan: UIPanGestureRecognizer, context: Context) {
    switch pan.state {
    case .began, .changed: moved(context.converter.localLocation)
    case .ended: ended()
    case .cancelled, .failed: (cancelled ?? ended)()
    default: break
    }
  }
}

/// The desktop's switch: the thumb gets wider under the finger and slides to the other end.
struct UiToggle: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    let isOn = Binding(get: { part.value?.bool ?? false }, set: { bound.send(.bool($0)) })
    Toggle(isOn: isOn) { Text(bound.label) }
      .toggleStyle(UiSwitch())
      .disabled(!bound.isEnabled)
  }
}

private struct UiSwitch: ToggleStyle {
  @Environment(\.isEnabled) private var isEnabled

  func makeBody(configuration: Configuration) -> some View {
    Button {
      configuration.isOn.toggle()
    } label: {
      configuration.label
        .font(.ui(.subheadline))
        .foregroundStyle(Theme.foreground)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
    .buttonStyle(Track(isOn: configuration.isOn))
    // A list to check off stays compact; the touch area keeps its 44 points.
    .padding(.vertical, -6)
    .opacity(isEnabled ? 1 : 0.5)
    .sensoryFeedback(.selection, trigger: configuration.isOn)
    .accessibilityRepresentation { Toggle(isOn: configuration.$isOn) { configuration.label } }
  }

  private struct Track: ButtonStyle {
    let isOn: Bool
    @Environment(\.accessibilityReduceMotion) private var reduce

    func makeBody(configuration: Configuration) -> some View {
      let isPressed = configuration.isPressed && !reduce
      HStack(spacing: 12) {
        configuration.label
        ZStack(alignment: isOn ? .trailing : .leading) {
          Capsule().fill(Theme.controlTrack)
          Capsule().fill(Theme.controlOn).opacity(isOn ? 1 : 0)
          ControlThumb(fill: isOn ? Theme.controlThumbOn : Theme.controlThumb)
            .frame(width: isPressed ? 23 : 18, height: 18)
            .padding(3)
        }
        .frame(width: 42, height: 24)
        .animation(Motion.pick(Motion.thumb, reduce: reduce), value: isOn)
        .animation(Motion.press, value: isPressed)
      }
      .frame(minHeight: 44)
      .contentShape(.rect)
    }
  }
}

/// The thumb of a switch or a slider, with Arc's `--control-thumb-shadow`.
private struct ControlThumb: View {
  let fill: Color

  var body: some View {
    Capsule().fill(fill)
      .shadow(color: .black.opacity(0.14), radius: 1, y: 1)
      .shadow(color: .black.opacity(0.1), radius: 3, y: 2)
  }
}

/// The desktop's field: an outline on the surface it stands on.
struct FieldBox: ViewModifier {
  let border: Color

  func body(content: Content) -> some View {
    let shape = RoundedRectangle(cornerRadius: Theme.wellRadius, style: .continuous)
    content.padding(.horizontal, 12).frame(minHeight: 44)
      .background(Theme.surface, in: shape)
      .overlay { shape.strokeBorder(border, lineWidth: 1) }
  }
}

/// A system menu behind a field that shows the picked option.
struct UiSelect: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    let options = UiFormat.options(part.node.props["options"])
    let picked = UiFormat.picked(options, part.value)
    VStack(alignment: .leading, spacing: 6) {
      FieldLabel(text: bound.label)
      Menu {
        Picker(
          bound.label,
          selection: Binding(
            get: { picked }, set: { if let at = $0, options.indices.contains(at) { bound.send(options[at].value) } })
        ) {
          ForEach(options.indices, id: \.self) { Text(options[$0].label).tag(Optional($0)) }
        }
      } label: {
        HStack(spacing: 8) {
          Text(picked.map { options[$0].label } ?? "")
            .foregroundStyle(Theme.foreground)
            .lineLimit(1)
          Spacer(minLength: 0)
          Image(systemName: "chevron.up.chevron.down").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
        }
        .font(.ui(.subheadline))
        .modifier(FieldBox(border: Theme.border))
        .contentShape(.rect)
      }
      .disabled(!bound.isEnabled)
      .opacity(bound.isEnabled ? 1 : 0.6)
      .accessibilityLabel(bound.label.isEmpty ? "Options" : bound.label)
    }
  }
}

/// The strip of `Tabs`, for a value.
struct UiSegmented: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    let options = UiFormat.options(part.node.props["options"])
    let picked = UiFormat.picked(options, part.value)
    VStack(alignment: .leading, spacing: 6) {
      FieldLabel(text: bound.label)
      UiStrip(
        items: options.indices.map { ("\($0)", options[$0].label) }, picked: picked.map { "\($0)" },
        isEnabled: bound.isEnabled, name: bound.label.isEmpty ? "Options" : bound.label
      ) { id in
        if let index = Int(id), index != picked, options.indices.contains(index) { bound.send(options[index].value) }
      }
    }
  }
}

/// A text field. The host keeps at most 500 UTF-16 units.
struct UiInputField: View {
  let part: UiPart
  let scope: UiScope
  @State private var text = ""
  @FocusState private var isFocused: Bool

  static let limit = 500

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    VStack(alignment: .leading, spacing: 6) {
      FieldLabel(text: bound.label)
      TextField(
        "", text: $text,
        prompt: Text(part.node.string("placeholder") ?? "").foregroundStyle(Theme.tertiary)
      )
      .font(.ui(.subheadline))
      .focused($isFocused)
      .submitLabel(.done)
      .modifier(FieldBox(border: Theme.borderStrong))
      .disabled(!bound.isEnabled)
      .opacity(bound.isEnabled ? 1 : 0.6)
      .accessibilityLabel(bound.label.isEmpty ? "Text" : bound.label)
      .onAppear { text = part.value?.string ?? "" }
      .onChange(of: part.value) { _, value in if !isFocused { text = value?.string ?? "" } }
      // A value the host refused while the field had focus goes back once editing ends.
      .onChange(of: isFocused) { _, focused in if !focused { text = part.value?.string ?? "" } }
      .onChange(of: text) { _, new in
        guard isFocused else { return }
        let cut = Self.cut(new)
        if cut != new { text = cut }
        bound.send(.string(cut))
      }
    }
  }

  private static func cut(_ text: String) -> String {
    guard text.utf16.count > limit else { return text }
    var out = ""
    var count = 0
    for character in text {
      count += character.utf16.count
      if count > limit { break }
      out.append(character)
    }
    return out
  }
}

/// A number with less and more buttons, and a value that rolls. A tap on the value opens it to type.
struct UiNumberField: View {
  let part: UiPart
  let scope: UiScope
  @State private var typed: String?
  @FocusState private var isFocused: Bool

  private var bound: Bound { Bound(part: part, scope: scope) }
  private var range: UiRange { UiRange(part.node) }
  private var value: Double { part.value?.double ?? range.start }

  private var text: String {
    let unit = part.node.string("unit")
    let years = range.min.flatMap { min in range.max.map { UiNumberStyle([min, $0], unit: unit).years } } ?? false
    var style = UiNumberStyle([value], unit: unit)
    style.years = years
    return UiNumbers.withUnit(UiNumbers.text(value, style), unit)
  }

  private func step(up: Bool) {
    typed = nil
    isFocused = false
    bound.send(.number(range.next(value, up: up)))
  }

  var body: some View {
    let bound = bound, range = range, value = value
    let atLow = range.min.map { value <= $0 } ?? false, atHigh = range.max.map { value >= $0 } ?? false
    VStack(alignment: .leading, spacing: 6) {
      FieldLabel(text: bound.label)
      HStack(spacing: 0) {
        IconButton("Less", icon: "minus") { step(up: false) }
          .disabled(!bound.isEnabled || atLow)
          .opacity(bound.isEnabled && !atLow ? 1 : 0.4)
        middle
        IconButton("More", icon: "plus") { step(up: true) }
          .disabled(!bound.isEnabled || atHigh)
          .opacity(bound.isEnabled && !atHigh ? 1 : 0.4)
      }
      .font(.ui(.subheadline, .medium))
      .foregroundStyle(Theme.foreground)
      .background(Theme.surface, in: .rect(cornerRadius: Theme.wellRadius, style: .continuous))
      .overlay {
        RoundedRectangle(cornerRadius: Theme.wellRadius, style: .continuous)
          .strokeBorder(isFocused ? Theme.borderStrong : Theme.border, lineWidth: 1)
      }
      .sensoryFeedback(.selection, trigger: value) { _, _ in !isFocused }
    }
  }

  @ViewBuilder private var middle: some View {
    let bound = bound, name = bound.label.isEmpty ? "Number" : bound.label
    if typed != nil {
      TextField("", text: Binding(get: { typed ?? "" }, set: change))
        .font(.ui(.body, .medium))
        .monospacedDigit()
        .multilineTextAlignment(.center)
        // The number pad has no key that ends the typing.
        .keyboardType(.numbersAndPunctuation)
        .submitLabel(.done)
        .focused($isFocused)
        .frame(maxWidth: .infinity, minHeight: 44)
        .accessibilityLabel(name)
        .onAppear { isFocused = true }
        .onChange(of: isFocused) { _, focused in if !focused { finish() } }
    } else {
      UiNumber(text: text, value: value)
        .font(.ui(.body, .medium))
        .opacity(bound.isEnabled ? 1 : 0.6)
        .frame(maxWidth: .infinity, minHeight: 44)
        .contentShape(.rect)
        .onTapGesture { if bound.isEnabled { typed = UiNumbers.editable(value) } }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(name)
        .accessibilityValue(text)
        .accessibilityAdjustableAction { direction in step(up: direction == .increment) }
        .accessibilityAction(named: "Type a number") { if bound.isEnabled { typed = UiNumbers.editable(value) } }
        .disabled(!bound.isEnabled)
    }
  }

  /// A number the field can hold goes out while the person types, so a button pressed next sends it. One that is not
  /// there yet ("2" on the way to 2000 of 1000 or more) waits for the end.
  private func change(_ text: String) {
    typed = text
    if let number = UiNumbers.typed(text), range.snap(number) == number { bound.send(.number(number)) }
  }

  private func finish() {
    if let text = typed, let number = UiNumbers.typed(text) { bound.send(.number(range.snap(number))) }
    typed = nil
  }
}
