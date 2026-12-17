import ImageIO
import Photos
import PortatoKit
import SwiftUI
import UniformTypeIdentifiers

/// Takes the file of a picture out of the app: to Photos, to the pasteboard, or to the share sheet.
@Observable
final class PictureExport {
  struct Shared: Identifiable {
    let url: URL
    var id: URL { url }
  }

  var shared: Shared?
  var problem: String?
  private(set) var isReading = false
  private(set) var saves = 0
  /// Shows a check for a moment.
  private(set) var isDone = false

  func share(_ record: ImageRecord, from images: ImagesStore) {
    run(record, images, "The picture was not shared.") { data in
      let all = FileManager.default.temporaryDirectory.appending(path: "pictures")
      // Only the last one stays: an app that got it can still read it after the sheet is closed.
      try? FileManager.default.removeItem(at: all)
      let folder = all.appending(path: record.id)
      let file = folder.appending(path: Self.name(record)).appendingPathExtension(for: Self.type(data))
      try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
      try data.write(to: file)
      self.shared = Shared(url: file)
    }
  }

  func copy(_ record: ImageRecord, from images: ImagesStore) {
    run(record, images, "The picture was not copied.") { data in
      UIPasteboard.general.setData(data, forPasteboardType: Self.type(data).identifier)
      self.done()
    }
  }

  func save(_ record: ImageRecord, from images: ImagesStore) {
    run(record, images, "The picture was not saved.") { data in
      guard await PHPhotoLibrary.requestAuthorization(for: .addOnly) != .denied else {
        self.problem = "Portato may not add to Photos. Allow it in Settings › Apps › Portato."
        return
      }
      try await Self.add(data)
      self.done()
    }
  }

  // Photos calls the block on a queue of its own.
  @concurrent
  private nonisolated static func add(_ data: Data) async throws {
    try await PHPhotoLibrary.shared().performChanges {
      PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: nil)
    }
  }

  private func done() {
    saves += 1
    isDone = true
    let save = saves
    Task {
      try? await Task.sleep(for: .seconds(1.6))
      if saves == save { isDone = false }
    }
  }

  private func run(
    _ record: ImageRecord, _ images: ImagesStore, _ failure: String, _ use: @escaping (Data) async throws -> Void
  ) {
    guard !isReading else { return }
    (isReading, problem) = (true, nil)
    Task {
      do {
        guard let data = await images.picture(record.id, isFull: true) else { throw CocoaError(.fileReadUnknown) }
        try await use(data)
      } catch {
        problem = failure
      }
      isReading = false
    }
  }

  /// A picture that a person gave on the computer can also be a JPEG or a WebP.
  private static func type(_ data: Data) -> UTType {
    let type = CGImageSourceCreateWithData(data as CFData, nil).flatMap(CGImageSourceGetType)
    return type.flatMap { UTType($0 as String) } ?? .png
  }

  /// The first words of the picture, without the characters that a file name cannot have.
  private static func name(_ record: ImageRecord) -> String {
    let words = record.prompt.split { !$0.isLetter && !$0.isNumber }.prefix(6).joined(separator: " ")
    return words.isEmpty ? "Picture" : String(words.prefix(60))
  }
}

struct ShareSheet: UIViewControllerRepresentable {
  let file: URL

  func makeUIViewController(context: Context) -> UIActivityViewController {
    UIActivityViewController(activityItems: [file], applicationActivities: nil)
  }

  func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
