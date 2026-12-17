import PortatoKit
import SwiftUI

/// The decoded small pictures of the last screens, so that a tile that comes back does not blink.
private enum Pictures {
  private static let cache: NSCache<NSString, UIImage> = {
    let cache = NSCache<NSString, UIImage>()
    cache.totalCostLimit = 96 * 1024 * 1024
    return cache
  }()

  static func small(_ id: String) -> UIImage? { cache.object(forKey: id as NSString) }

  static func keep(_ image: UIImage, _ id: String) {
    let pixels = image.size.width * image.size.height * image.scale * image.scale
    cache.setObject(image, forKey: id as NSString, cost: Int(pixels) * 4)
  }
}

/// A saved picture of the host: the small one first, then the file itself when `isFull`. It fills its frame.
struct PictureImage: View {
  let session: HostSession
  let id: String
  var isFull = false
  var isFitted = false
  var loaded: () -> Void = {}
  @State private var image: UIImage?
  /// The picture that `image` shows.
  @State private var shown: String?
  @State private var missing: String?
  /// On a slow line the file itself can end the link, so each one gets a single try.
  @State private var tried: Set<String> = []

  init(
    session: HostSession, id: String, isFull: Bool = false, isFitted: Bool = false, loaded: @escaping () -> Void = {}
  ) {
    (self.session, self.id, self.isFull, self.isFitted, self.loaded) = (session, id, isFull, isFitted, loaded)
    let small = Pictures.small(id)
    (_image, _shown) = (State(initialValue: small), State(initialValue: small == nil ? nil : id))
  }

  private struct Read: Equatable {
    var id: String
    var isFull: Bool
    var isOnline: Bool
  }

  var body: some View {
    Color.clear
      .background { if !isFitted { Theme.muted } }
      .overlay {
        // Never the picture before it: Share and Delete are already for this one.
        if let image = shown == id ? image : Pictures.small(id) {
          Image(uiImage: image).resizable().aspectRatio(contentMode: isFitted ? .fit : .fill)
        } else if missing == id {
          Image(systemName: "photo").font(.ui(.title3)).foregroundStyle(Theme.tertiary)
        }
      }
      .clipped()
      .contentShape(.rect)
      .task(id: Read(id: id, isFull: isFull, isOnline: session.link.isOnline)) { await read() }
  }

  private func read() async {
    if let small = Pictures.small(id) {
      (image, shown) = (small, id)
    } else if let small = await Self.decode(await session.images.picture(id)) {
      Pictures.keep(small, id)
      guard !Task.isCancelled else { return }
      (image, shown) = (small, id)
    } else {
      guard !Task.isCancelled else { return }
      missing = session.link.isOnline ? id : nil
    }
    loaded()
    guard isFull, !tried.contains(id), session.link.isOnline else { return }
    tried.insert(id)
    if let full = await Self.decode(await session.images.picture(id, isFull: true)), !Task.isCancelled {
      (image, shown) = (full, id)
    }
  }

  private static func decode(_ data: Data?) async -> UIImage? {
    await data.flatMap(UIImage.init)?.byPreparingForDisplay()
  }
}
