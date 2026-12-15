import PortatoKit
import SwiftUI

/// What the person put in one field.
struct McpFieldValue: Equatable {
  var text = ""
  var isOn = false
  var picks: Set<Int> = []
  var date: Date?
  private var kind: McpAsk.Field.Kind

  /// A day has no time zone. Reading and writing it in the zone of the date picker keeps it the same day.
  private static var day: Date.ISO8601FormatStyle { .init(timeZone: .current).year().month().day() }

  init(_ field: McpAsk.Field) {
    kind = field.kind
    switch field.kind {
    case .text(let format, let initial):
      text = initial
      if format == "date" { date = try? Date(initial, strategy: Self.day) }
      if format == "date-time" { date = try? Date(initial, strategy: .iso8601) }
    case .number(_, let initial): text = initial
    case .toggle(let initial): isOn = initial
    case .choice(_, let initial): picks = initial.map { [$0] } ?? []
    case .choices(_, let initial): picks = Set(initial)
    }
  }

  var isEmpty: Bool {
    switch kind {
    case .text(let format, _): format == "date" || format == "date-time" ? date == nil : text.isEmpty
    case .number: text.isEmpty
    case .toggle: false
    case .choice, .choices: picks.isEmpty
    }
  }

  func answer(_ field: McpAsk.Field) -> InteractionAnswer.McpValue {
    if isEmpty { return .none }
    switch field.kind {
    case .text(let format, _):
      guard let date, format == "date" || format == "date-time" else { return .text(text) }
      let style = format == "date" ? Self.day : Self.day.time(includingFractionalSeconds: false).timeZone(separator: .colon)
      return .text(date.formatted(style))
    case .number: return .text(text.trimmingCharacters(in: .whitespaces))
    case .toggle: return .toggle(isOn)
    case .choice: return picks.first.map { .pick($0) } ?? .none
    case .choices: return .picks(picks.sorted())
    }
  }
}

struct McpFieldView: View {
  let field: McpAsk.Field
  @Binding var value: McpFieldValue
  let error: String?

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      if case .toggle = field.kind {
        Toggle(isOn: $value.isOn) { title }.tint(Theme.success)
      } else {
        title
        control
      }
      if let about = field.description, !about.isEmpty {
        Text(PlainText.visible(about)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      if let error { ProblemLine(text: error) }
    }
  }

  private var title: some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
      Text(PlainText.oneLine(field.title)).font(.ui(.subheadline, .medium))
      if field.required { Text("needed").font(.ui(.caption)).foregroundStyle(Theme.warning) }
    }
    .accessibilityElement(children: .combine)
  }

  @ViewBuilder private var control: some View {
    switch field.kind {
    case .text(let format, _):
      if format == "date" || format == "date-time" {
        dates(isTimed: format == "date-time")
      } else {
        TextField(text: $value.text, axis: format == nil ? .vertical : .horizontal) { Text("") }
          .keyboardType(format == "email" ? .emailAddress : format == "uri" ? .URL : .default)
          .textInputAutocapitalization(format == nil ? .sentences : .never)
          .autocorrectionDisabled(format != nil)
          .lineLimit(1...5)
          .padding(.vertical, 10)
          .field(isWrong: error != nil)
          .accessibilityLabel(spoken)
      }
    case .number(let isInteger, _):
      TextField("", text: $value.text)
        .keyboardType(isInteger ? .numbersAndPunctuation : .decimalPad)
        .field(isWrong: error != nil)
        .accessibilityLabel(spoken)
    case .choice(let options, _): choices(options, isMulti: false)
    case .choices(let options, _): choices(options, isMulti: true)
    case .toggle: EmptyView()
    }
  }

  private var spoken: String { field.required ? "\(field.title), needed" : field.title }

  private func dates(isTimed: Bool) -> some View {
    HStack {
      if let date = value.date {
        DatePicker(
          spoken, selection: Binding(get: { date }, set: { value.date = $0 }),
          displayedComponents: isTimed ? [.date, .hourAndMinute] : [.date]
        )
        .labelsHidden()
        Spacer()
        Button("Clear") { value.date = nil }.font(.ui(.footnote))
      } else {
        Button(isTimed ? "Pick a date and time" : "Pick a date") { value.date = .now }
          .buttonStyle(.portato(.secondary))
      }
    }
  }

  private func choices(_ options: [String], isMulti: Bool) -> some View {
    VStack(spacing: 0) {
      ForEach(Array(options.enumerated()), id: \.offset) { index, option in
        if index > 0 { Divider().overlay(Theme.border) }
        ChoiceRow(title: PlainText.oneLine(option), isMulti: isMulti, isPicked: value.picks.contains(index)) {
          if isMulti {
            value.picks.formSymmetricDifference([index])
          } else {
            value.picks = value.picks == [index] && !field.required ? [] : [index]
          }
        }
      }
    }
    .card(radius: Theme.wellRadius)
  }
}

extension AnswerResult.FieldError {
  var text: String {
    let number = bound.map { $0 == $0.rounded() ? Formats.count(Int($0)) : String($0) } ?? ""
    return switch code {
    case "required": "This field is needed."
    case "minLength": "At least \(number) characters."
    case "maxLength": "At most \(number) characters."
    case "min": "At least \(number)."
    case "max": "At most \(number)."
    case "integer": "A whole number."
    case "number": "A number."
    case "email": "Not an email address."
    case "uri": "Not an address (it needs a scheme, like https:)."
    case "date": "Use YYYY-MM-DD."
    case "dateTime": "Not a date and time."
    case "minItems": "Pick at least \(number)."
    case "maxItems": "Pick at most \(number)."
    default: "This value was not accepted."
    }
  }
}
