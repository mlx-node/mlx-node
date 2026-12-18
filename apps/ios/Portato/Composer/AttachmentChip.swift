import PhotosUI
import PortatoKit
import SwiftUI

/// A file or a folder that goes with the message. Pictures have their own thumbnail.
struct AttachmentChip: View {
  let attachment: Attachment
  let remove: () -> Void

  var body: some View {
    switch attachment.body {
    case .image: chip("photo", "Picture", "")
    case .text(let name, let text): chip("doc.text", name, Formats.bytes(Double(text.utf8.count)))
    case .pdf(let name, let pages): chip("doc.richtext", name, Formats.counted(pages.count, "page", "pages"))
    case .folder(let name, let path): chip("folder", name, path)
    case .upload(let upload): UploadChip(upload: upload, remove: remove)
    }
  }

  private func chip(_ icon: String, _ name: String, _ detail: String) -> some View {
    ChipFrame(icon: icon, removeLabel: "Remove \(PlainText.oneLine(name))", remove: remove) {
      ChipWords(name: name, detail: detail).frame(maxWidth: 160, alignment: .leading)
    }
  }
}

/// A file that goes to the computer, with its progress.
private struct UploadChip: View {
  let upload: Upload
  let remove: () -> Void

  private var name: String { PlainText.oneLine(upload.name) }
  private var size: String { Formats.bytes(Double(upload.bytes)) }
  private var share: Double { upload.bytes > 0 ? Double(upload.sent) / Double(upload.bytes) : 0 }
  private var isVideo: Bool {
    let type = UTType(filenameExtension: (upload.name as NSString).pathExtension)
    return upload.state == .loading || type?.conforms(to: .movie) == true
  }

  private var detail: String {
    switch upload.state {
    case .held, .done: size
    case .loading: "Loading from Photos"
    case .sending: "\(Formats.percent(share)) of \(size)"
    case .waiting: "Waiting to reconnect"
    case .failed: "Not uploaded"
    }
  }

  private var spoken: String {
    switch upload.state {
    case .held, .loading, .failed: detail
    case .sending: "Uploading, \(detail)"
    case .waiting: "\(detail), \(Formats.percent(share)) uploaded"
    case .done: "Uploaded, \(size)"
    }
  }

  var body: some View {
    let isRunning = upload.isRunning
    ChipFrame(
      icon: isVideo ? "film" : "doc", removeLabel: isRunning ? "Cancel the upload of \(name)" : "Remove \(name)",
      remove: remove
    ) {
      VStack(alignment: .leading, spacing: 6) {
        ChipWords(name: upload.name, detail: detail, isFailed: upload.failure != nil, cut: .tail)
          .shimmer(upload.state == .loading, low: 0.6)
        if isRunning, upload.state != .loading {
          Meter(value: share).opacity(upload.state == .waiting ? 0.5 : 1).transition(.opacity)
        }
      }
      // One width while the numbers change.
      .frame(width: isRunning ? 160 : nil, alignment: .leading)
      .frame(maxWidth: 160, alignment: .leading)
      .accessibilityElement(children: .ignore)
      .accessibilityLabel(name)
      .accessibilityValue(spoken)
      .accessibilityAddTraits(isRunning ? .updatesFrequently : [])
    }
    .motion(Motion.smooth, value: upload.state)
    .onChange(of: upload.state) { _, state in
      switch state {
      case .done: AccessibilityNotification.Announcement("\(name) is uploaded").post()
      case .failed(let message): AccessibilityNotification.Announcement(message).post()
      default: break
      }
    }
  }
}

private struct ChipWords: View {
  let name: String
  let detail: String
  var isFailed = false
  /// A path shows its end.
  var cut = Text.TruncationMode.head

  var body: some View {
    VStack(alignment: .leading, spacing: 1) {
      Text(PlainText.oneLine(name)).font(.ui(.footnote, .medium)).lineLimit(1)
      Text(PlainText.oneLine(detail)).font(.ui(.caption)).monospacedDigit()
        .foregroundStyle(isFailed ? Theme.danger : Theme.tertiary)
        .lineLimit(1).truncationMode(cut)
    }
  }
}

private struct ChipFrame<Content: View>: View {
  let icon: String
  let removeLabel: String
  let remove: () -> Void
  @ViewBuilder let content: Content

  var body: some View {
    HStack(spacing: 8) {
      Image(systemName: icon).foregroundStyle(Theme.secondary).accessibilityHidden(true)
      content
      Button(action: remove) {
        Image(systemName: "xmark").font(.ui(.caption, .medium)).foregroundStyle(Theme.secondary)
          .frame(width: 36, height: 44).contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityLabel(removeLabel)
    }
    .padding(.leading, 12)
    .frame(height: 64)
    .background(Theme.muted, in: .rect(cornerRadius: Theme.wellRadius, style: .continuous))
  }
}

/// A quiet sentence in the message box.
struct NoteLine: View {
  let text: String

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      Image(systemName: "info.circle").accessibilityHidden(true)
      Text(text).fixedSize(horizontal: false, vertical: true)
      Spacer(minLength: 0)
    }
    .font(.ui(.footnote))
    .foregroundStyle(Theme.secondary)
  }
}

/// Chat cannot take a file, and Work can.
struct ToWorkStrip: View {
  let text: String
  let open: () -> Void
  @Environment(\.dynamicTypeSize) private var size
  @Environment(\.isEnabled) private var isEnabled

  var body: some View {
    let layout =
      size.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 0)) : AnyLayout(HStackLayout(spacing: 8))
    layout {
      NoteLine(text: text)
      Button(action: open) {
        Text("Open in Work").font(.ui(.footnote, .medium))
          .foregroundStyle(isEnabled ? Theme.foreground : Theme.tertiary)
          .fixedSize().frame(minHeight: 44).contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityHint("Takes this message and its files to a new Work conversation")
    }
    .padding(.horizontal, 6)
  }
}

// MARK: Videos of Photos

private nonisolated struct PickedVideo: Transferable {
  let file: Result<UploadFile, AttachRefusal>

  static var transferRepresentation: some TransferRepresentation {
    FileRepresentation(importedContentType: .movie) { received in
      PickedVideo(file: Result { () throws(AttachRefusal) in try UploadFile.copy(received.file) })
    }
  }
}

extension PhotosPickerItem {
  /// A Live Photo has a movie too, beside its picture.
  var isVideo: Bool {
    supportedContentTypes.contains { $0.conforms(to: .movie) }
      && !supportedContentTypes.contains { $0.conforms(to: .image) }
  }

  /// Its file, which iCloud can send first.
  nonisolated var video: @Sendable () async throws(AttachRefusal) -> UploadFile {
    { () async throws(AttachRefusal) in
      guard let video = try? await loadTransferable(type: PickedVideo.self) else {
        throw AttachRefusal(message: "The video could not be loaded from Photos.")
      }
      return try video.file.get()
    }
  }
}
