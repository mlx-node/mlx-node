import PortatoKit
import SwiftUI

struct UserRow: View {
  let message: UserMessage
  let index: Int
  let context: ThreadContext

  var body: some View {
    VStack(alignment: .trailing, spacing: 6) {
      if !pictures.isEmpty {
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
            Button("Select text", systemImage: "character.cursor.ibeam") { context.selectText(message.text) }
            if context.agent == nil, !message.isInterjection, !message.isNote {
              Divider()
              Button("Rewind to here…", systemImage: "arrow.uturn.backward") { context.rewind(index) }
              Button("Fork with this answer", systemImage: "arrow.triangle.branch") { context.fork(index) }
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
  var isWide = false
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
          Image(uiImage: image).resizable().aspectRatio(contentMode: isWide ? .fit : .fill).transition(.opacity)
        } else if isGone {
          VStack(spacing: 6) {
            Image(systemName: "photo")
            if isWide { Text("This picture is not on the computer any more.").font(.ui(.footnote)) }
          }
          .foregroundStyle(Theme.tertiary)
        } else {
          ProgressView()
        }
      }
      .frame(width: isWide ? nil : 112, height: isWide ? (image == nil ? 180 : nil) : 112)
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
    MarkdownView(blocks: context.markdown.blocks(index, text, isStreaming: isLive))
      .frame(maxWidth: .infinity, alignment: .leading)
      .contentShape(.rect)
      .contextMenu {
        Button("Copy", systemImage: "square.on.square") { UIPasteboard.general.string = text }
        Button("Select text", systemImage: "character.cursor.ibeam") { context.selectText(text) }
        ShareLink(item: text)
        if context.agent == nil {
          Divider()
          Button("Fork with this answer", systemImage: "arrow.triangle.branch") { context.fork(index) }
        }
      }
  }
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
        body(text).textSelection(.enabled).transition(.opacity)
      } else if isLive, !text.isEmpty {
        body(tail).lineLimit(3, reservesSpace: false).transaction { $0.animation = nil }
      }
    }
    .motion(Motion.smooth, value: isOpen)
  }

  private func body(_ text: String) -> some View {
    Text(text.trimmingCharacters(in: .whitespacesAndNewlines))
      .font(.ui(.footnote)).lineSpacing(3).foregroundStyle(Theme.tertiary)
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(.leading, 12)
      .overlay(alignment: .leading) { Theme.border.frame(width: 2) }
  }

  /// The last words, about three lines of them.
  private var tail: String {
    let lines = text.suffix(600).split(separator: "\n", omittingEmptySubsequences: true).suffix(3)
    let text = lines.joined(separator: "\n")
    guard text.count > 130 else { return text }
    let end = text.suffix(130)
    return end.firstIndex(of: " ").map { String(end[end.index(after: $0)...]) } ?? String(end)
  }

  private var title: String {
    if isLive { return "Thinking" }
    guard let seconds, seconds > 0 else { return "Thought" }
    return "Thought for \(Formats.duration(ms: seconds * 1_000))"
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
