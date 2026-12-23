import PortatoKit
import SwiftUI

struct UserRow: View {
  let message: UserMessage
  var index = 0
  /// Nil for a message that is still on its way.
  let context: ThreadContext?

  var body: some View {
    VStack(alignment: .trailing, spacing: 6) {
      if let context, !pictures.isEmpty {
        FlowLayout(spacing: 6) {
          ForEach(pictures, id: \.self) { block in
            LoadedPicture { [store = context.store, ref = message.picturesRef ?? ""] in
              await store.picture(ref: ref, block: block)
            }
          }
        }
      }
      ForEach(Array(files.enumerated()), id: \.offset) { _, file in
        Badge { Label(file.text, systemImage: file.icon) }
      }
      if !message.text.isEmpty {
        Text(message.text)
          .padding(.horizontal, 14)
          .padding(.vertical, 10)
          .background(Theme.muted, in: .rect(cornerRadius: Theme.panelRadius, style: .continuous))
          .contentShape(.contextMenuPreview, .rect(cornerRadius: Theme.panelRadius, style: .continuous))
          .contextMenu {
            Button("Copy", systemImage: "square.on.square") { UIPasteboard.general.string = message.text }
            if let context {
              Button("Select text", systemImage: "character.cursor.ibeam") { context.selectText(message.text) }
              if context.canBranch, !message.isInterjection, !message.isNote {
                Divider()
                Button("Rewind to here…", systemImage: "arrow.uturn.backward") { context.rewind(index) }
                Button("Fork with this answer", systemImage: "arrow.triangle.branch") { context.fork(index) }
              }
            }
          }
      }
      if let caption {
        Text(caption).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
      }
    }
    .containerRelativeFrame(.horizontal, alignment: .trailing) { width, _ in
      min(width, Theme.readableWidth) * 0.8 - 24
    }
    .frame(maxWidth: .infinity, alignment: .trailing)
    .accessibilityElement(children: .combine)
    .accessibilityLabel("You: \(message.text)")
  }

  private var caption: String? {
    message.isNote ? "Your note" : message.isInterjection ? "Sent into the answer" : nil
  }

  private var pictures: [Int] {
    guard message.picturesRef != nil else { return [] }
    return message.attachments.compactMap { if case .image(_, let block?) = $0 { block } else { nil } }
  }

  private var files: [(icon: String, text: String)] {
    message.attachments.compactMap { file in
      switch file {
      case .file(let name, let bytes): ("doc", "\(PlainText.oneLine(name)) · \(Formats.bytes(Double(bytes)))")
      case .pdf(let name, let pages):
        ("doc.richtext", "\(PlainText.oneLine(name)) · \(Formats.counted(pages, "page", "pages"))")
      case .folder(let name, _): ("folder", PlainText.oneLine(name))
      case .image(_, let block): block == nil || message.picturesRef == nil ? ("photo", "Picture") : nil
      }
    }
  }
}

/// A picture that stays on the host, read when it comes on screen.
struct LoadedPicture: View {
  enum Box {
    case tile(CGFloat)
    /// As wide as the page.
    case wide
    /// Its own size, 320 points a side at most. The size is known before the bytes, so the page does not move.
    case own(CGSize?)
  }
  var box = Box.tile(112)
  let load: () async -> Data?
  @State private var image: UIImage?
  @State private var isGone = false
  @State private var isOpen = false

  var body: some View {
    Button {
      isOpen = image != nil
    } label: {
      ZStack {
        Theme.muted
        if let image {
          Image(uiImage: image).resizable().aspectRatio(contentMode: isTile ? .fill : .fit).transition(.opacity)
        } else if isGone {
          VStack(spacing: 6) {
            Image(systemName: "photo")
            if !isTile { Text("This picture is not on the computer any more.").font(.ui(.footnote)) }
          }
          .multilineTextAlignment(.center)
          .foregroundStyle(Theme.tertiary)
        } else {
          ProgressView()
        }
      }
      .frame(width: side.width, height: side.height)
      .frame(maxWidth: isWide ? .infinity : nil)
      .clipShape(.rect(cornerRadius: Theme.panelRadius, style: .continuous))
      .overlay { RoundedRectangle(cornerRadius: Theme.panelRadius, style: .continuous).strokeBorder(Theme.border, lineWidth: 1) }
    }
    .buttonStyle(.plain)
    .motion(Motion.exit, value: image == nil)
    .accessibilityLabel(isGone ? "Picture, not on the computer any more" : "Picture")
    .task {
      guard image == nil else { return }
      let data = await load()
      image = await data.flatMap { UIImage(data: $0) }?.byPreparingForDisplay()
      isGone = image == nil
    }
    .sheet(isPresented: $isOpen) {
      if let image { PictureView(image: image) }
    }
    .covers(isOpen)
  }

  private var isTile: Bool { if case .tile = box { true } else { false } }
  private var isWide: Bool { if case .wide = box { true } else { false } }

  private var side: (width: CGFloat?, height: CGFloat?) {
    switch box {
    case .tile(let side): return (side, side)
    case .wide: return (nil, image == nil ? 180 : nil)
    case .own(let known):
      guard !isGone, let size = known ?? image?.size else { return (isGone ? 240 : 160, isGone ? 112 : 160) }
      let scale = min(1, 320 / size.width, 320 / size.height)
      return (max(44, size.width * scale), max(44, size.height * scale))
    }
  }
}

private struct PictureView: View {
  let image: UIImage
  @Environment(\.dismiss) private var dismiss
  @State private var scale: CGFloat = 1

  var body: some View {
    NavigationStack {
      ScrollView([.horizontal, .vertical]) {
        Image(uiImage: image).resizable().scaledToFit()
          .containerRelativeFrame([.horizontal, .vertical]) { length, _ in length * scale }
      }
      .scrollIndicators(.hidden)
      .gesture(MagnifyGesture().onChanged { scale = min(4, max(1, $0.magnification)) })
      .background(Theme.background)
      .toolbar {
        ToolbarItem(placement: .topBarTrailing) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
  }
}

struct AssistantRow: View {
  let stored: String
  let isLive: Bool
  let index: Int
  let context: ThreadContext

  var body: some View {
    let text = isLive ? context.words(index) ?? stored : stored
    let menu = AnswerMenu(stored: stored, isLive: isLive, index: index, context: context)
    MarkdownView(
      blocks: context.markdown.blocks(index, text, isStreaming: isLive),
      ui: context.ui == nil ? nil : context.store.ui.row(index), act: context.ui
    )
    .frame(maxWidth: .infinity, alignment: .leading)
    .liftsMenu { menu }
    .environment(\.answerMenu, menu)
  }
}

extension View {
  /// The menu of a long press. It lifts the view on a sheet of the page, or what is behind would show through.
  func liftsMenu(@ViewBuilder _ items: () -> some View) -> some View { modifier(LiftsMenu(items: items())) }
}

private struct LiftsMenu<Items: View>: ViewModifier {
  let items: Items
  @Environment(\.threadGround) private var ground

  func body(content: Content) -> some View {
    content
      .padding(10)
      .background(ground)
      .contentShape(.contextMenuPreview, .rect(cornerRadius: Theme.cardRadius + 10, style: .continuous))
      .contextMenu { items }
      .padding(-10)
  }
}

/// What a long press on an answer offers. A view in it has its own menu, which ends with this one.
struct AnswerMenu: View, Equatable {
  let stored: String
  let isLive: Bool
  let index: Int
  let context: ThreadContext

  static func == (a: AnswerMenu, b: AnswerMenu) -> Bool {
    a.stored == b.stored && a.isLive == b.isLive && a.index == b.index && a.context === b.context
  }

  var body: some View {
    let text = isLive ? context.words(index) ?? stored : stored
    // Personal draws no views, so there a `ui` fence is code of the answer like any other.
    let plain = context.store.hasViews ? UiSource.strip(text) : text
    Button("Copy", systemImage: "square.on.square") { UIPasteboard.general.string = plain }
    Button("Select text", systemImage: "character.cursor.ibeam") { context.selectText(plain) }
    ShareLink(item: plain)
    if context.canBranch {
      Divider()
      Button("Fork with this answer", systemImage: "arrow.triangle.branch") { context.fork(index) }
    }
  }
}

extension EnvironmentValues {
  /// What the messages stand on.
  @Entry var threadGround = Theme.background
  @Entry var answerMenu: AnswerMenu?
}

struct ThinkingRow: View {
  let stored: String
  let seconds: Double?
  let isLive: Bool
  let index: Int
  let context: ThreadContext
  @State private var isOpen = false

  private var text: String { isLive ? context.words(index) ?? stored : stored }

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      Button {
        isOpen.toggle()
      } label: {
        HStack(spacing: 6) {
          Text(title).shimmer(isLive)
          Image(systemName: "chevron.right").font(.ui(.caption2, .medium))
            .rotationEffect(.degrees(isOpen ? 90 : 0))
        }
        .font(.ui(.subheadline))
        .foregroundStyle(Theme.secondary)
        .frame(minHeight: 32)
        .contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityValue(isOpen ? "Open" : "Closed")
      if isOpen {
        rail(Text(text.trimmingCharacters(in: .whitespacesAndNewlines))).textSelection(.enabled).transition(.opacity)
      } else if isLive, !text.isEmpty {
        // The lines that do not show lie over the title and would take its taps.
        rail(ThoughtTail(text: text)).allowsHitTesting(false).transition(.identity)
      }
    }
    .motion(Motion.smooth, value: isOpen)
  }

  private func rail(_ words: some View) -> some View {
    words.font(.ui(.footnote)).lineSpacing(3).foregroundStyle(Theme.tertiary)
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.leading, 12)
      .overlay(alignment: .leading) { Theme.border.frame(width: 2) }
  }

  private var title: String {
    if isLive { return "Thinking" }
    guard let seconds, seconds > 0 else { return "Thought" }
    return "Thought for \(Formats.duration(ms: seconds * 1_000))"
  }
}

/// The last three lines of a thought that still grows. A new line pushes the others up.
private struct ThoughtTail: View {
  let text: String
  @State private var height: CGFloat = 0
  @State private var room: CGFloat = 0
  @Environment(\.accessibilityReduceMotion) private var reduce

  var body: some View {
    let start = start
    LastLines {
      Text(" ").lineLimit(3, reservesSpace: true).hidden()
      Text(words(from: start))
        .contentTransition(.identity)
        .fixedSize(horizontal: false, vertical: true)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height = $0 }
        .animation(reduce ? nil : .easeOut(duration: 0.2), value: text)
        .id(start)
        .transition(.identity)
    }
    .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { room = $0 }
    .mask {
      LinearGradient(
        stops: [.init(color: .black.opacity(height > room + 1 ? 0 : 1), location: 0), .init(color: .black, location: 0.4)],
        startPoint: .top, endPoint: .bottom)
    }
  }

  private func words(from start: Int) -> String {
    let words = text.utf8
    return text[words.index(words.startIndex, offsetBy: start)...].split(separator: "\n").joined(separator: "\n")
  }

  /// Where the drawn part starts. It moves in large steps and to the start of a line, so the lines that show keep their
  /// breaks.
  private var start: Int {
    let words = text.utf8
    let from = (words.count - 1_200) / 2_000 * 2_000
    guard from > 0 else { return 0 }
    let near = words.dropFirst(from).prefix(800)
    let cut = near.firstIndex(of: UInt8(ascii: "\n")) ?? near.firstIndex(of: UInt8(ascii: " ")) ?? near.startIndex
    return words.distance(from: words.startIndex, to: cut)
  }
}

/// The second view at the bottom of a box that is as tall as it, but not taller than the first one.
private struct LastLines: Layout {
  func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
    let width = ProposedViewSize(width: proposal.width, height: nil)
    let heights = subviews.map { $0.sizeThatFits(width).height }
    return CGSize(width: proposal.width ?? 0, height: heights.min() ?? 0)
  }

  func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
    for view in subviews {
      view.place(
        at: CGPoint(x: bounds.minX, y: bounds.maxY), anchor: .bottomLeading,
        proposal: ProposedViewSize(width: bounds.width, height: nil))
    }
  }
}

struct QuietRow: View {
  let text: QuietText
  @State private var isOpen = false

  var body: some View {
    VStack(spacing: 6) {
      if text.isRule {
        HStack(spacing: 12) {
          Theme.border.frame(height: 1)
          label.layoutPriority(1)
          Theme.border.frame(height: 1)
        }
      } else if text.detail != nil {
        Button {
          isOpen.toggle()
        } label: {
          label.frame(minHeight: 32).contentShape(.rect)
        }
        .buttonStyle(.plain)
        .accessibilityHint("Shows more")
      } else {
        label
      }
      if isOpen, let detail = text.detail {
        Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
          .transition(.opacity)
      }
    }
    .frame(maxWidth: .infinity)
    .motion(Motion.smooth, value: isOpen)
  }

  private var label: some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
      if let icon = text.icon { Image(systemName: icon).accessibilityHidden(true) }
      Text(text.text).multilineTextAlignment(.center)
      if text.detail != nil {
        Image(systemName: "chevron.down").font(.ui(.caption2)).rotationEffect(.degrees(isOpen ? 180 : 0))
          .accessibilityHidden(true)
      }
    }
    .font(.ui(.footnote))
    .foregroundStyle(text.tone == .neutral ? Theme.tertiary : text.tone.color)
  }
}

struct OutcomeRow: View {
  let outcome: Outcome
  let act: (Outcome.Action) -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      words
      if let action = outcome.action {
        Button {
          act(action)
        } label: {
          Label(action.name, systemImage: action.icon)
        }
        .buttonStyle(.portato(.secondary, wide: false))
      }
    }
  }

  private var words: some View {
    VStack(alignment: .leading, spacing: 4) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Image(systemName: outcome.tone == .neutral ? "stop.circle" : "exclamationmark.triangle")
          .foregroundStyle(outcome.tone == .neutral ? Theme.tertiary : outcome.tone.color)
          .accessibilityHidden(true)
        Text(outcome.text).foregroundStyle(outcome.tone == .neutral ? Theme.tertiary : outcome.tone.color)
      }
      if let detail = outcome.detail, detail != outcome.text {
        Text(detail).foregroundStyle(Theme.secondary).padding(.leading, 26)
      }
    }
    .font(.ui(.footnote))
    .accessibilityElement(children: .combine)
  }
}
