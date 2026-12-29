import SwiftUI

/// A state dot on the middle of the cap height. Use it in a stack with `.firstTextBaseline`.
struct StatusDot: View {
  let color: Color
  var isPulsing = false
  var size: CGFloat = 8
  @ScaledMetric(relativeTo: .body) private var bodyCap = Theme.bodyCap

  var body: some View {
    let rise = bodyCap / 2
    return Circle()
      .fill(color)
      .frame(width: size, height: size)
      .pulse(isPulsing)
      .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + rise }
  }
}

/// A small activity mark on the middle of the cap height, like ``StatusDot``.
struct Spinner: View {
  var tone = Tone.neutral
  @ScaledMetric(relativeTo: .body) private var bodyCap = Theme.bodyCap

  var body: some View {
    let rise = bodyCap / 2
    return ProgressView()
      .controlSize(.mini)
      .tint(tone.color)
      .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + rise }
      .alignmentGuide(.lastTextBaseline) { $0[VerticalAlignment.center] + rise }
  }
}

private struct IconColumn: ViewModifier {
  @ScaledMetric private var width: CGFloat
  init(_ width: CGFloat) { _width = ScaledMetric(wrappedValue: width, relativeTo: .body) }
  func body(content: Content) -> some View { content.frame(width: width) }
}

extension View {
  /// One width for the icons of rows that stand under each other. It grows with the text.
  func iconColumn(_ width: CGFloat) -> some View { modifier(IconColumn(width)) }
}

/// Parts beside each other. With a large type they stand under each other.
struct SideBySide<Content: View>: View {
  var spacing: CGFloat = 10
  @ViewBuilder let content: Content
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    let layout =
      type.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 4))
      : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: spacing))
    layout { content }
  }
}

private struct Lines: ViewModifier {
  let most: Int
  @Environment(\.dynamicTypeSize) private var type
  func body(content: Content) -> some View { content.lineLimit(type.isAccessibilitySize ? nil : most) }
}

extension View {
  /// The most lines of a text in a list. A large type gets as many as it takes.
  func lines(_ most: Int) -> some View { modifier(Lines(most: most)) }
}

/// A title with a small word beside it, or under it when the line is too short.
struct TaggedTitle: View {
  let title: String
  var tag: String?

  var body: some View {
    if let tag {
      let small = Text(tag).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
      ViewThatFits(in: .horizontal) {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          Text(title).fixedSize()
          small.fixedSize()
        }
        VStack(alignment: .leading, spacing: 2) {
          Text(title)
          small
        }
      }
    } else {
      Text(title)
    }
  }
}

/// A short state or fact on its tint.
struct Badge<Content: View>: View {
  var tone: Tone = .neutral
  var isOutlined = false
  /// What it stands on, when that is not its tint.
  var ground: Color?
  @ViewBuilder let content: Content

  var body: some View {
    content
      .font(.ui(.caption, .medium))
      .monospacedDigit()
      .lineLimit(1)
      .foregroundStyle(tone.ink)
      .padding(.horizontal, 8)
      .padding(.vertical, 4)
      .background(isOutlined ? .clear : ground ?? tone.fill, in: .rect(cornerRadius: 6, style: .continuous))
      .overlay {
        if isOutlined { RoundedRectangle(cornerRadius: 6, style: .continuous).strokeBorder(Theme.border, lineWidth: 1) }
      }
  }
}

/// A state as a badge with a dot. Only a state that needs no dot color of its own takes the tone's.
struct StateBadge: View {
  let text: String
  var tone: Tone = .neutral
  var dot: AnyShapeStyle?
  var isLive = false
  var isOutlined = false
  @ScaledMetric(relativeTo: .caption) private var dotSize: CGFloat = 6

  var body: some View {
    Badge(tone: tone, isOutlined: isOutlined) {
      HStack(spacing: 6) {
        Circle().fill(dot ?? AnyShapeStyle(tone == .neutral ? Theme.tertiary : tone.color)).frame(width: dotSize, height: dotSize)
        Text(text).shimmer(isLive, low: 0.72)
      }
    }
  }
}

/// A thin bar for a share or a progress. It has no hue, because it is no state.
struct Meter: View {
  let value: Double

  var body: some View {
    GeometryReader { proxy in
      Capsule().fill(Theme.accent).frame(width: max(4, proxy.size.width * min(1, max(0, value))))
    }
    .frame(height: 4)
    .background(Theme.accent.opacity(0.16), in: .capsule)
    .motion(Motion.smooth, value: value)
    .accessibilityElement()
    .accessibilityLabel("Progress")
    .accessibilityValue(value.formatted(.percent.precision(.fractionLength(0))))
  }
}

/// The mark of a control or a row. The Mac draws it, and the iPhone app of Portato has no drawings.
struct MarkIcon: View {
  let name: String
  #if os(macOS)
    var size: CGFloat = 16
    var body: some View { LegatoIcon(name, size: size) }
  #else
    var body: some View { Image(systemName: name) }
  #endif
}

struct IconTile: View {
  let systemImage: String
  var tone: Tone = .neutral
  /// The picture of a page, and not the start of a row.
  var isLarge = false
  @ScaledMetric(relativeTo: .body) private var side: CGFloat = 36

  var body: some View {
    let side = side * (isLarge ? 1.75 : 1)
    icon
      .foregroundStyle(tone.color)
      .frame(width: side, height: side)
      .background(tone.fill, in: .rect(cornerRadius: isLarge ? 18 : 10, style: .continuous))
      .accessibilityHidden(true)
  }

  #if os(macOS)
    private var icon: some View { MarkIcon(name: systemImage, size: isLarge ? 30 : 18) }
  #else
    private var icon: some View {
      MarkIcon(name: systemImage).font(.ui(isLarge ? .title : .body)).contentTransition(.symbolEffect(.replace))
    }
  #endif
}

/// Who asks, and what it gets.
struct LinkedTiles: View {
  let from: String
  let to: String

  var body: some View {
    HStack(spacing: 12) {
      IconTile(systemImage: from, isLarge: true)
      MarkIcon(name: "link").font(.ui(.subheadline, .medium)).foregroundStyle(Theme.tertiary)
        .accessibilityHidden(true)
      IconTile(systemImage: to, isLarge: true)
    }
    // Two larger ones are wider than a phone.
    .dynamicTypeSize(...DynamicTypeSize.accessibility1)
  }
}

/// One sentence beside the action that failed.
struct ProblemLine: View {
  let text: String
  var tone: Tone = .danger

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      MarkIcon(name: "exclamationmark.triangle").foregroundStyle(tone.color)
        .accessibilityHidden(true)
      Text(text).foregroundStyle(tone == .danger ? Theme.danger : Theme.foreground)
        .fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
    }
    .font(.ui(.footnote))
  }
}

/// The title of a card.
struct CardHeading: View {
  let title: String
  var body: some View {
    Text(title).font(.ui(.headline, .medium)).accessibilityAddTraits(.isHeader)
  }
}

/// The quiet title above a group of rows.
struct GroupLabel: View {
  let title: String
  var body: some View {
    Text(title).font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary).accessibilityAddTraits(.isHeader)
  }
}

/// The pasteboard that all apps share.
@MainActor enum Pasteboard {
  static func copy(_ text: String) {
    #if os(macOS)
      NSPasteboard.general.clearContents()
      NSPasteboard.general.setString(text, forType: .string)
    #else
      UIPasteboard.general.string = text
    #endif
  }
}

/// Puts its text on the pasteboard and shows a check for a moment.
struct CopyButton: View {
  let text: String
  var label = "Copy"
  @State private var copies = 0
  @State private var isCopied = false

  var body: some View {
    Button {
      Pasteboard.copy(text)
      copies += 1
      isCopied = true
    } label: {
      MarkIcon(name: isCopied ? "checkmark" : "square.on.square")
        .contentTransition(.symbolEffect(.replace))
        .font(.ui(.footnote))
        .foregroundStyle(isCopied ? Theme.success : Theme.secondary)
        .frame(width: Theme.reach, height: Theme.reach)
        .hoverGround()
        .contentShape(.rect)
    }
    .plainButton()
    .motion(Motion.snappy, value: isCopied)
    .sensoryFeedback(.selection, trigger: copies)
    .accessibilityLabel(isCopied ? "Copied" : label)
    .task(id: copies) {
      guard copies > 0 else { return }
      try? await Task.sleep(for: .seconds(1.6))
      if !Task.isCancelled { isCopied = false }
    }
  }
}

/// A check that draws itself.
struct DrawnCheck: View {
  var size: CGFloat = 72
  /// False: it is drawn already.
  var draws = true
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isDrawn = false

  var body: some View {
    ZStack {
      Circle().fill(Tone.success.fill)
      CheckShape()
        .trim(from: 0, to: isDrawn || reduce || !draws ? 1 : 0)
        .stroke(Theme.success, style: StrokeStyle(lineWidth: size / 18, lineCap: .round, lineJoin: .round))
        .padding(size * 0.28)
    }
    .frame(width: size, height: size)
    .animation(reduce ? nil : .easeOut(duration: 0.5), value: isDrawn)
    .onAppear { isDrawn = true }
    .accessibilityHidden(true)
  }
}

private struct CheckShape: Shape {
  /// A check is the same from right to left.
  nonisolated let layoutDirectionBehavior = LayoutDirectionBehavior.fixed

  nonisolated func path(in rect: CGRect) -> Path {
    var path = Path()
    path.move(to: CGPoint(x: rect.minX, y: rect.minY + rect.height * 0.55))
    path.addLine(to: CGPoint(x: rect.minX + rect.width * 0.36, y: rect.minY + rect.height * 0.88))
    path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY + rect.height * 0.14))
    return path
  }
}

/// Puts its items in rows, and starts a new row when one is full.
struct FlowLayout: Layout {
  var spacing: CGFloat = 8
  /// Between lines; nil is the same as `spacing`.
  var lineSpacing: CGFloat?

  nonisolated func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    place(subviews, in: proposal.width ?? .infinity).size
  }

  nonisolated func placeSubviews(
    in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()
  ) {
    for (view, frame) in zip(subviews, place(subviews, in: bounds.width).frames) {
      view.place(
        at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY), proposal: ProposedViewSize(frame.size))
    }
  }

  nonisolated private func place(_ subviews: Subviews, in width: CGFloat) -> (size: CGSize, frames: [CGRect]) {
    var frames: [CGRect] = []
    var x: CGFloat = 0, y: CGFloat = 0, line: CGFloat = 0, widest: CGFloat = 0
    var first = 0
    func center() { for index in first..<frames.count { frames[index].origin.y += (line - frames[index].height) / 2 } }
    for view in subviews {
      var size = view.sizeThatFits(.unspecified)
      if size.width > width { size = view.sizeThatFits(ProposedViewSize(width: width, height: nil)) }
      if x > 0, x + size.width > width {
        center()
        first = frames.count
        x = 0
        y += line + (lineSpacing ?? spacing)
        line = 0
      }
      frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
      x += size.width + spacing
      line = max(line, size.height)
      widest = max(widest, x - spacing)
    }
    center()
    return (CGSize(width: widest, height: y + line), frames)
  }
}

/// A number on a bar button, drawn and not a text: a folded iPhone Duo keeps only buttons without text in its side bar.
/// A button that gets a text later does not find its new place and covers the page.
struct CountBadge: View {
  let count: Int

  var body: some View {
    Canvas { context, size in
      context.fill(Capsule().path(in: CGRect(origin: .zero, size: size)), with: .color(Theme.accentStrong))
      let number = Text("\(count)").font(.ui(.caption2, .medium)).monospacedDigit().foregroundStyle(Theme.background)
      context.draw(number, at: CGPoint(x: size.width / 2, y: size.height / 2))
    }
    .frame(width: count > 9 ? 22 : 16, height: 16)
    .dynamicTypeSize(.large)
  }
}
