import PortatoKit
import SwiftUI

struct UiHeading: View {
  let node: UiNode

  var body: some View {
    Text(node.words())
      .font(.display(.headline))
      .displayTracking(16)
      .fixedSize(horizontal: false, vertical: true)
      .accessibilityAddTraits(.isHeader)
  }
}

extension EnvironmentValues {
  /// The size of a paragraph. In a small card it is that of the words around it.
  @Entry var uiTextStyle = Font.TextStyle.body
}

/// A paragraph with bold, italic, code and links.
struct UiText: View {
  let node: UiNode
  @Environment(\.uiTextStyle) private var style

  var body: some View {
    Text(MarkdownInline.parse(node.words()))
      .font(.ui(style))
      .lineSpacing(3)
      .foregroundStyle(node.flag("muted") ? Theme.secondary : Theme.foreground)
      .fixedSize(horizontal: false, vertical: true)
  }
}

/// A number that rolls to its next value.
struct UiNumber: View {
  let text: String
  /// Which way the digits roll.
  var value: Double = 0
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    Text(text)
      .monospacedDigit()
      .contentTransition(reduce ? .opacity : .numericText(value: value))
      .animation(Motion.pick(Motion.smooth, reduce: reduce), value: text)
  }
}

struct UiStat: View {
  let node: UiNode
  /// Half the height of a digit of the value.
  @ScaledMetric(relativeTo: .title2) private var digit: CGFloat = 7.8

  var body: some View {
    let trend = (node.props["trend"]?.array ?? []).compactMap(\.double).prefix(60)
    Group {
      if trend.count > 1 {
        StatTrendPlace {
          words
          StatTrend(values: Array(trend), tone: Tone(ui: node.props["tone"]))
            .accessibilityElement()
            .accessibilityLabel(spoken(Array(trend)))
        }
      } else {
        words
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .accessibilityElement(children: .combine)
  }

  private func spoken(_ trend: [Double]) -> String {
    let numbers = UiFigureNumbers(trend, unit: node.string("unit"))
    return "Trend of \(trend.count) values, from \(numbers.label(trend[0])) to \(numbers.label(trend[trend.count - 1]))"
  }

  private var words: some View {
    let value = node.props["value"] ?? "", tone = Tone(ui: node.props["tone"])
    let reading = UiNumbers.reading(value, unit: node.string("unit"))
    let delta = node.props["delta"].map(UiFormat.value) ?? ""
    let digit = digit
    return VStack(alignment: .leading, spacing: 4) {
      Text(node.string("label") ?? "").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      HStack(alignment: .firstTextBaseline, spacing: 4) {
        UiNumber(text: reading.text, value: value.double ?? UiNumbers.number(in: reading.text) ?? 0)
          .font(.display(.title2)).displayTracking(22)
          // With no delta to color, the tone is the number's.
          .foregroundStyle(delta.isEmpty && tone != .neutral ? tone.ink : Theme.foreground)
        if let unit = reading.unit {
          Text(unit).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        }
      }
      .alignmentGuide(.digits) { $0[.firstTextBaseline] - digit }
      if let change = node.props["delta"], !delta.isEmpty {
        HStack(alignment: .firstTextBaseline, spacing: 4) {
          if let arrow = arrow(change) { Image(systemName: arrow).accessibilityHidden(true) }
          UiNumber(text: delta, value: change.double ?? 0)
        }
        .font(.ui(.footnote, .medium))
        .foregroundStyle(tone == .neutral ? Theme.secondary : tone.ink)
      }
    }
    .fixedSize(horizontal: false, vertical: true)
  }

  private func arrow(_ delta: JSON) -> String? {
    if let number = delta.double { return number > 0 ? "arrow.up.right" : number < 0 ? "arrow.down.right" : nil }
    guard let first = delta.string?.first else { return nil }
    return first == "+" ? "arrow.up.right" : first == "-" || first == "\u{2212}" ? "arrow.down.right" : nil
  }
}

/// Label and value rows.
struct UiKeyValue: View {
  let part: UiPart
  let scope: UiScope
  /// Stands for a value that is empty.
  var empty = ""

  var body: some View {
    let items = part.kids.filter { $0.node.tag == "Item" }
    Grid(alignment: .topLeading, horizontalSpacing: 16, verticalSpacing: 0) {
      ForEach(items) { item in
        if item.id != items.first?.id {
          Theme.borderSubtle.frame(height: 1).gridCellUnsizedAxes(.horizontal).gridCellColumns(2)
        }
        let value = item.node.words("value")
        GridRow {
          cell(item.node.string("label") ?? "", Theme.secondary).arrives(item.id, scope)
          cell(value.isEmpty ? empty : value, Theme.foreground).frame(maxWidth: .infinity, alignment: .leading)
            .arrives(item.id, scope)
        }
      }
    }
  }
}

extension UiKeyValue {
  private func cell(_ text: String, _ color: Color) -> some View {
    Text(text).font(.ui(.subheadline)).foregroundStyle(color).fixedSize(horizontal: false, vertical: true)
      .padding(.vertical, 8)
  }
}

struct UiBadge: View {
  let node: UiNode
  @Environment(\.uiIsOnTone) private var isOnTone

  var body: some View {
    Badge(tone: Tone(ui: node.props["tone"]), ground: isOnTone ? Theme.surface : nil) { Text(node.words()) }
  }
}

/// A value out of a max. It has no hue until it is full.
struct UiProgress: View {
  let node: UiNode

  var body: some View {
    let top = max(node.number("max") ?? 100, .leastNonzeroMagnitude)
    let share = min(1, max(0, (node.number("value") ?? 0) / top))
    VStack(alignment: .leading, spacing: 6) {
      HStack(alignment: .firstTextBaseline) {
        Text(node.string("label") ?? "").foregroundStyle(Theme.secondary)
        Spacer(minLength: 8)
        if share >= 1 {
          Image(systemName: "checkmark").foregroundStyle(Theme.success).transition(.opacity)
        }
        UiNumber(text: "\(Int((share * 100).rounded()))%", value: share)
      }
      .font(.ui(.footnote))
      .accessibilityHidden(true)
      Capsule().fill(Theme.muted)
        .overlay(alignment: .leading) {
          GeometryReader { proxy in
            Capsule().fill(share >= 1 ? Theme.success : Theme.accent)
              .offset(x: (share - 1) * proxy.size.width)
          }
        }
        .clipShape(.capsule)
        .overlay { Capsule().strokeBorder(Theme.border, lineWidth: 1) }
        .frame(height: 7)
        .motion(Motion.smooth, value: share)
        .accessibilityElement()
        .accessibilityLabel(node.string("label") ?? "Progress")
        .accessibilityValue(share.formatted(.percent.precision(.fractionLength(0))))
    }
  }
}

/// A note with a tone: the card with a rule in the tone's ink. Inside a card it is only the rule and the words.
struct UiCallout: View {
  let node: UiNode
  @Environment(\.uiCardTitle) private var card

  var body: some View {
    let tone = Tone(ui: node.props["tone"] ?? "info")
    if card == nil {
      words(tone)
        .padding(.vertical, 12)
        .padding(.horizontal, 14)
        .card(radius: Theme.cardRadius)
        .overlay(alignment: .leading) { Rectangle().fill(tone.ink).frame(width: 2) }
        .clipShape(.rect(cornerRadius: Theme.cardRadius, style: .continuous))
        .accessibilityElement(children: .combine)
    } else {
      words(tone)
        .padding(.vertical, 2)
        .padding(.leading, 14)
        .overlay(alignment: .leading) { Capsule().fill(tone.ink).frame(width: 2) }
        .accessibilityElement(children: .combine)
    }
  }

  private func words(_ tone: Tone) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 10) {
      Image(systemName: tone.symbol).foregroundStyle(tone.color).accessibilityHidden(true)
      VStack(alignment: .leading, spacing: 4) {
        if let title = node.string("title"), !title.isEmpty {
          Text(title).font(.ui(.subheadline, .medium))
        }
        let text = node.words()
        if !text.isEmpty {
          Text(MarkdownInline.parse(text)).font(.ui(.subheadline)).foregroundStyle(Theme.secondary).lineSpacing(2)
        }
      }
      .fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
    }
  }
}

/// Ordered steps on a rule: done steps have a check, the current one stands out.
struct UiSteps: View {
  let part: UiPart
  let scope: UiScope
  @ScaledMetric(relativeTo: .subheadline) private var dot: CGFloat = 22

  var body: some View {
    let steps = part.kids.filter { $0.node.tag == "Step" }
    VStack(alignment: .leading, spacing: 0) {
      ForEach(Array(steps.enumerated()), id: \.element.id) { number, step in
        let status = step.node.string("status") ?? "todo"
        HStack(alignment: .top, spacing: 12) {
          mark(status, number + 1)
            .frame(maxHeight: .infinity, alignment: .top)
            .background(alignment: .top) {
              if number < steps.count - 1 {
                Theme.border.frame(width: 1).padding(.top, dot + 4).padding(.bottom, 4)
              }
            }
          VStack(alignment: .leading, spacing: 2) {
            Text(step.node.string("title") ?? "")
              .font(.ui(.subheadline, status == "current" ? .medium : .regular))
              .foregroundStyle(status == "todo" ? Theme.secondary : Theme.foreground)
            let detail = step.node.words()
            if !detail.isEmpty {
              Text(MarkdownInline.parse(detail)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            }
          }
          .fixedSize(horizontal: false, vertical: true)
          .padding(.top, 2)
          .padding(.bottom, number < steps.count - 1 ? 14 : 0)
          Spacer(minLength: 0)
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(status == "done" ? "Done" : status == "current" ? "Now" : "")
        .arrives(step.id, scope)
      }
    }
  }

  @ViewBuilder private func mark(_ status: String, _ number: Int) -> some View {
    if status == "done" {
      DrawnCheck(size: dot, draws: false)
    } else {
      Text("\(number)")
        .font(.ui(.caption, .medium))
        .monospacedDigit()
        .foregroundStyle(status == "current" ? Theme.background : Theme.tertiary)
        .frame(width: dot, height: dot)
        .background(status == "current" ? Theme.foreground : .clear, in: .circle)
        .overlay { if status != "current" { Circle().strokeBorder(Theme.border, lineWidth: 1) } }
    }
  }
}
