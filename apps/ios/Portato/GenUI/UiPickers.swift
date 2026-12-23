import PortatoKit
import SwiftUI

/// The desktop's checkbox: the box stands at the start, so the words of a list line up.
struct UiCheck: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    let isOn = Binding(get: { part.value?.bool ?? false }, set: { bound.send(.bool($0)) })
    Toggle(isOn: isOn) { Text(bound.label) }
      .toggleStyle(UiCheckbox())
      .disabled(!bound.isEnabled)
  }
}

private struct UiCheckbox: ToggleStyle {
  @Environment(\.isEnabled) private var isEnabled

  func makeBody(configuration: Configuration) -> some View {
    Button {
      configuration.isOn.toggle()
    } label: {
      configuration.label
        .font(.ui(.subheadline))
        .multilineTextAlignment(.leading)
        .fixedSize(horizontal: false, vertical: true)
    }
    .buttonStyle(Row(isOn: configuration.isOn))
    .opacity(isEnabled ? 1 : 0.5)
    .sensoryFeedback(.selection, trigger: configuration.isOn)
    .accessibilityRepresentation { Toggle(isOn: configuration.$isOn) { configuration.label } }
  }

  private struct Row: ButtonStyle {
    let isOn: Bool
    @Environment(\.uiHugs) private var hugs
    @Environment(\.accessibilityReduceMotion) private var reduce
    /// From the baseline to the middle of the capitals.
    @ScaledMetric(relativeTo: .subheadline) private var rise: CGFloat = 5.5

    func makeBody(configuration: Configuration) -> some View {
      let rise = rise
      HStack(alignment: .firstTextBaseline, spacing: 12) {
        CheckBox(isOn: isOn, isPressed: configuration.isPressed)
          .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + rise }
        configuration.label
          .animation(Motion.pick(Motion.fast, reduce: reduce)) {
            $0.foregroundStyle(isOn ? Theme.secondary : Theme.foreground)
          }
      }
      .padding(.vertical, 12)
      .frame(maxWidth: hugs ? nil : .infinity, minHeight: 44, alignment: .leading)
      .contentShape(.rect)
    }
  }
}

private struct CheckBox: View {
  let isOn: Bool
  let isPressed: Bool
  @Environment(\.accessibilityReduceMotion) private var reduce
  @ScaledMetric(relativeTo: .subheadline) private var side: CGFloat = 20

  /// Off, the mark keeps its form until it faded out, so the next one starts small again.
  private func form(_ animation: Animation) -> Animation? {
    reduce ? nil : isOn ? animation : .linear(duration: 0.01).delay(0.16)
  }

  var body: some View {
    let box = RoundedRectangle(cornerRadius: side * 0.3, style: .continuous)
    let isShrunk = isPressed && !reduce
    box.fill(Theme.surface)
      .strokeBorder(Theme.borderStrong, lineWidth: 1)
      .overlay {
        ZStack {
          // The edge takes the color at once; the fill grows to it.
          box.strokeBorder(Theme.controlOn, lineWidth: 1)
          box.fill(Theme.controlOn)
            .animation(form(Motion.press)) { $0.scaleEffect(isOn || reduce ? 1 : 0.85) }
          CheckPath()
            .trim(from: 0, to: isOn || reduce ? 1 : 0)
            .stroke(Theme.controlThumbOn, style: StrokeStyle(lineWidth: side / 10, lineCap: .round, lineJoin: .round))
            .animation(form(Motion.press), value: isOn)
        }
        .animation(Motion.pick(isOn ? Motion.instant : Motion.fast, reduce: reduce)) { $0.opacity(isOn ? 1 : 0) }
      }
      .frame(width: side, height: side)
      .animation(isShrunk ? Motion.instant : Motion.press) { $0.scaleEffect(isShrunk ? 0.95 : 1) }
  }
}

/// The check of the desktop, on its grid of 18.
private struct CheckPath: Shape {
  nonisolated func path(in rect: CGRect) -> Path {
    let unit = rect.width / 18
    return Path {
      $0.move(to: CGPoint(x: rect.minX + 4.25 * unit, y: rect.minY + 9.25 * unit))
      $0.addLine(to: CGPoint(x: rect.minX + 7.25 * unit, y: rect.minY + 12.25 * unit))
      $0.addLine(to: CGPoint(x: rect.minX + 13.75 * unit, y: rect.minY + 5.75 * unit))
    }
  }
}

/// A day of the calendar. Opening the field sets nothing: the first pick or "Done" does.
struct UiDateField: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    let day = part.value?.string.flatMap { UiDay($0) }
    PickerField(
      bound: bound, icon: "calendar", text: day?.shown, spoken: day?.spoken, unset: "Pick a date", name: "Date",
      hint: "Opens a calendar"
    ) {
      DayPicker(
        day: day, min: part.node.string("min").flatMap { UiDay($0) }, max: part.node.string("max").flatMap { UiDay($0) }
      ) { bound.send(.string($0?.text ?? "")) }
    }
  }
}

/// A time of day, with 24 hours.
struct UiTimeField: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let bound = Bound(part: part, scope: scope)
    let time = part.value?.string.flatMap { UiTime($0) }
    PickerField(
      bound: bound, icon: "clock", text: time?.text, spoken: time?.text, unset: "Pick a time", name: "Time",
      hint: "Opens a time picker"
    ) {
      TimePicker(time: time, step: UiTime.step(part.node.number("step"))) { bound.send(.string($0?.text ?? "")) }
    }
  }
}

/// The field of `Select`, with a system picker in a popover behind it.
private struct PickerField<Picker: View>: View {
  let bound: Bound
  let icon: String
  /// Nil for a field that is not set.
  let text: String?
  let spoken: String?
  let unset: String
  let name: String
  let hint: String
  @ViewBuilder let picker: () -> Picker
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isOpen = false

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      FieldLabel(text: bound.label).accessibilityHidden(true)
      Button {
        isOpen = true
      } label: {
        HStack(spacing: 8) {
          Image(systemName: icon).foregroundStyle(Theme.tertiary)
          Text(text ?? unset)
            .foregroundStyle(text == nil ? Theme.tertiary : Theme.foreground)
            .monospacedDigit()
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: false, vertical: true)
            .contentTransition(.opacity)
            .animation(Motion.pick(Motion.press, reduce: reduce), value: text)
          Spacer(minLength: 0)
          Image(systemName: "chevron.down").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
        }
        .font(.ui(.subheadline))
        .padding(.vertical, 8)
        .modifier(FieldBox(border: Theme.border))
        .contentShape(.rect)
      }
      .buttonStyle(.row)
      // On its side a phone has no room for a popover.
      .popover(isPresented: $isOpen) { picker().presentationCompactAdaptation(horizontal: .popover, vertical: .sheet) }
      .disabled(!bound.isEnabled)
      .opacity(bound.isEnabled ? 1 : 0.6)
      .accessibilityLabel(bound.label.isEmpty ? name : bound.label)
      .accessibilityValue(spoken ?? "Not set")
      .accessibilityHint(hint)
    }
  }
}

/// "Clear" and "Done" under a picker.
private struct PickerKeys: View {
  let isSet: Bool
  let clear: () -> Void
  let done: () -> Void
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    HStack(spacing: 0) {
      key("Clear", clear).disabled(!isSet).opacity(isSet ? 1 : 0.4)
      Spacer(minLength: 8)
      key("Done", done)
    }
    .font(.ui(.subheadline))
    .foregroundStyle(Theme.foreground)
  }

  private func key(_ title: String, _ action: @escaping () -> Void) -> some View {
    Button {
      action()
      dismiss()
    } label: {
      Text(title).padding(.horizontal, 16).frame(minHeight: 44).contentShape(.rect)
    }
    .buttonStyle(.row)
  }
}

private struct DayPicker: View {
  let day: UiDay?
  let min: UiDay?
  let max: UiDay?
  /// Nil: no day.
  let set: (UiDay?) -> Void
  @State private var calendar = UiDay.calendar()
  @State private var today = Date.now
  /// The marked day of a field with no date: today, or the same day of the month that the person turned to.
  @State private var marked: UiDay?

  var body: some View {
    let shown = (day ?? marked ?? UiDay(today, in: calendar)).held(min: min, max: max)
    VStack(spacing: 0) {
      // A popover over or under a field in the middle of a small phone has less room than the calendar needs.
      ScrollView {
        DayCalendar(
          day: shown, first: UiDay.first.held(min: min, max: max), last: UiDay.last.held(min: min, max: max),
          calendar: calendar, pick: { set($0) }, turn: { if day == nil { marked = $0 } }
        )
        .frame(width: 320)
      }
      .scrollBounceBehavior(.basedOnSize)
      PickerKeys(isSet: day != nil, clear: { set(nil) }, done: { if day == nil { set(shown) } })
    }
    .padding(.horizontal, 8)
  }
}

/// The calendar of the system's date picker. The `DatePicker` itself does not report a tap on the day that it marks, so
/// a person could not pick today.
private struct DayCalendar: UIViewRepresentable {
  let day: UiDay
  let first: UiDay
  let last: UiDay
  let calendar: Calendar
  let pick: (UiDay) -> Void
  /// The arrows went to another month: the marked day in it.
  let turn: (UiDay) -> Void

  final class Coordinator: NSObject, UICalendarSelectionSingleDateDelegate, UICalendarViewDelegate {
    var shown: DayCalendar

    init(_ shown: DayCalendar) { self.shown = shown }

    func calendarView(_ view: UICalendarView, didChangeVisibleDateComponentsFrom old: DateComponents) {
      guard let date = shown.calendar.date(from: view.visibleDateComponents) else { return }
      let month = UiDay(date, in: shown.calendar), days = UiDay.days(of: month.month, month.year)
      guard let day = UiDay(year: month.year, month: month.month, day: min(shown.day.day, days)) else { return }
      // The wheels set the date, as in the system's date picker. The arrows only turn the page.
      guard hasWheels(view) else { return shown.turn(day) }
      let next = day.held(min: shown.first, max: shown.last)
      if next != shown.day { shown.pick(next) }
    }

    private func hasWheels(_ view: UIView) -> Bool {
      !view.isHidden && view.alpha > 0 && (view is UIPickerView || view.subviews.contains(where: hasWheels))
    }

    /// A tap on the marked day is a pick too.
    func dateSelection(_ selection: UICalendarSelectionSingleDate, canSelectDate parts: DateComponents?) -> Bool {
      true
    }

    func dateSelection(_ selection: UICalendarSelectionSingleDate, didSelectDate parts: DateComponents?) {
      // Nil: the tap was on the marked day, and the system took its mark away.
      if parts == nil { selection.setSelected(shown.parts(shown.day), animated: false) }
      let date = parts.flatMap { shown.calendar.date(from: $0) }
      shown.pick(date.map { UiDay($0, in: shown.calendar).held(min: shown.first, max: shown.last) } ?? shown.day)
    }
  }

  func makeCoordinator() -> Coordinator { Coordinator(self) }

  func makeUIView(context: Context) -> UICalendarView {
    let view = UICalendarView()
    view.calendar = calendar
    view.timeZone = calendar.timeZone
    view.locale = Locale(identifier: "en_US")
    view.wantsDateDecorations = false
    view.availableDateRange = range
    view.delegate = context.coordinator
    let selection = UICalendarSelectionSingleDate(delegate: context.coordinator)
    selection.selectedDate = parts(day)
    view.selectionBehavior = selection
    view.visibleDateComponents = parts(day)
    return view
  }

  func updateUIView(_ view: UICalendarView, context: Context) {
    let old = context.coordinator.shown
    context.coordinator.shown = self
    if old.first != first || old.last != last { view.availableDateRange = range }
    guard let selection = view.selectionBehavior as? UICalendarSelectionSingleDate, old.day != day else { return }
    selection.setSelected(parts(day), animated: true)
    let month = view.visibleDateComponents
    if month.month != day.month || month.year != day.year { view.setVisibleDateComponents(parts(day), animated: true) }
  }

  func sizeThatFits(_ proposal: ProposedViewSize, uiView: UICalendarView, context: Context) -> CGSize? {
    uiView.systemLayoutSizeFitting(
      CGSize(width: proposal.width ?? 320, height: 0), withHorizontalFittingPriority: .required,
      verticalFittingPriority: .fittingSizeLevel)
  }

  /// From the start of the first day: the calendar reads a day with no time as its midnight.
  private var range: DateInterval {
    DateInterval(start: calendar.startOfDay(for: first.date(in: calendar)), end: last.date(in: calendar))
  }

  private func parts(_ day: UiDay) -> DateComponents {
    DateComponents(calendar: calendar, era: 1, year: day.year, month: day.month, day: day.day)
  }
}

private struct TimePicker: View {
  let time: UiTime?
  let step: Int
  /// Nil: no time.
  let set: (UiTime?) -> Void
  @State private var now = Date.now

  var body: some View {
    let shown = time ?? UiTime.now(step: step, at: now)
    VStack(spacing: 0) {
      TimeWheels(time: shown, step: step) { set($0) }.frame(width: 240, height: 216)
      PickerKeys(isSet: time != nil, clear: { set(nil) }, done: { if time == nil { set(shown) } })
    }
    .frame(width: 240)
  }
}

/// The system's wheels. SwiftUI's `DatePicker` has no step.
private struct TimeWheels: UIViewRepresentable {
  let time: UiTime
  let step: Int
  let set: (UiTime) -> Void

  final class Coordinator {
    var set: (UiTime) -> Void = { _ in }
  }

  func makeCoordinator() -> Coordinator { Coordinator() }

  func makeUIView(context: Context) -> UIDatePicker {
    let wheels = UIDatePicker()
    wheels.datePickerMode = .time
    wheels.preferredDatePickerStyle = .wheels
    // 24 hours, whatever the phone uses.
    wheels.locale = Locale(identifier: "en_GB")
    wheels.timeZone = .gmt
    wheels.minuteInterval = step
    wheels.date = Self.date(time)
    let coordinator = context.coordinator
    wheels.addAction(
      UIAction { [weak wheels] _ in if let wheels { coordinator.set(Self.time(wheels.date)) } }, for: .valueChanged)
    return wheels
  }

  func updateUIView(_ wheels: UIDatePicker, context: Context) {
    context.coordinator.set = set
    if wheels.minuteInterval != step { wheels.minuteInterval = step }
    if Self.time(wheels.date) != time { wheels.setDate(Self.date(time), animated: true) }
  }

  func sizeThatFits(_ proposal: ProposedViewSize, uiView: UIDatePicker, context: Context) -> CGSize? {
    proposal.replacingUnspecifiedDimensions(by: CGSize(width: 240, height: 216))
  }

  private static func date(_ time: UiTime) -> Date { Date(timeIntervalSince1970: Double(time.minutes) * 60) }

  private static func time(_ date: Date) -> UiTime {
    let day = 24 * 60, minutes = Int((date.timeIntervalSince1970 / 60).rounded(.down)) % day
    return UiTime(minutes: minutes < 0 ? minutes + day : minutes)
  }
}
