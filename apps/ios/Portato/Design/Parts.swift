import SwiftUI

/// A state dot on the middle of the cap height. Use it in a stack with `.firstTextBaseline`.
struct StatusDot: View {
  let color: Color
  var isPulsing = false
  var size: CGFloat = 8
  @ScaledMetric(relativeTo: .body) private var bodyCap: CGFloat = 12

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
  var tone = Tone.info
  @ScaledMetric(relativeTo: .body) private var bodyCap: CGFloat = 12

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

/// A title with a small word beside it, or under it when the line is too short.
struct TaggedTitle: View {
  let title: String
  var tag: String?

  var body: some View {
    if let tag {
      let small = Text(tag).font(.caption).foregroundStyle(Theme.tertiary)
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

struct Chip<Content: View>: View {
  var tone: Tone = .neutral
  @ViewBuilder let content: Content

  var body: some View {
    content
      .font(.footnote.weight(.medium))
      .lineLimit(1)
      .foregroundStyle(tone == .neutral || tone == .warning ? Theme.foreground : tone.color)
      .padding(.horizontal, 10)
      .padding(.vertical, 5)
      .background(tone.fill, in: .capsule)
  }
}

struct IconTile: View {
  let systemImage: String
  var tone: Tone = .neutral
  @ScaledMetric(relativeTo: .body) private var side: CGFloat = 36

  var body: some View {
    Image(systemName: systemImage)
      .font(.body)
      .foregroundStyle(tone.color)
      .frame(width: side, height: side)
      .background(tone.fill, in: .rect(cornerRadius: 10, style: .continuous))
      .accessibilityHidden(true)
  }
}

/// One sentence beside the action that failed.
struct ProblemLine: View {
  let text: String
  var tone: Tone = .danger

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      Image(systemName: "exclamationmark.triangle").foregroundStyle(tone.color)
        .accessibilityHidden(true)
      Text(text).foregroundStyle(tone == .danger ? Theme.danger : Theme.foreground)
        .fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
    }
    .font(.footnote)
  }
}

struct CardHeading: View {
  let title: String
  var body: some View {
    Text(title).font(.subheadline.weight(.medium)).foregroundStyle(Theme.secondary)
      .accessibilityAddTraits(.isHeader)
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
      UIPasteboard.general.string = text
      copies += 1
      isCopied = true
    } label: {
      Image(systemName: isCopied ? "checkmark" : "square.on.square")
        .contentTransition(.symbolEffect(.replace))
        .font(.footnote)
        .foregroundStyle(isCopied ? Theme.success : Theme.secondary)
        .frame(width: 44, height: 44)
        .contentShape(.rect)
    }
    .buttonStyle(.plain)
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
  @Environment(\.accessibilityReduceMotion) private var reduce
  @State private var isDrawn = false

  var body: some View {
    ZStack {
      Circle().fill(Tone.success.fill)
      CheckShape()
        .trim(from: 0, to: isDrawn || reduce ? 1 : 0)
        .stroke(Theme.success, style: StrokeStyle(lineWidth: 4, lineCap: .round, lineJoin: .round))
        .padding(20)
    }
    .frame(width: 72, height: 72)
    .animation(reduce ? nil : .easeOut(duration: 0.5), value: isDrawn)
    .onAppear { isDrawn = true }
    .accessibilityHidden(true)
  }
}

private struct CheckShape: Shape {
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
        y += line + spacing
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
