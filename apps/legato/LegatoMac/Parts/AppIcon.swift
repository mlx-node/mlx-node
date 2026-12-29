import AppKit
import SwiftUI

/// The icon of an app, or a plain sign for one that is not on this Mac any more. `id` nil: its place, still empty.
struct AppIcon: View {
  let id: String?
  var side: CGFloat = 24
  @State private var image: NSImage?
  @State private var isMissing = false

  var body: some View {
    ZStack {
      if let image {
        Image(nsImage: image).resizable()
      } else if isMissing {
        LegatoIcon("app.dashed", size: side * 0.8).foregroundStyle(Theme.tertiary)
      }
    }
    .frame(width: side, height: side)
    .accessibilityHidden(true)
    .task(id: id) {
      guard let id else { return }
      let place = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id)
      image = place.map { NSWorkspace.shared.icon(forFile: $0.path(percentEncoded: false)) }
      isMissing = place == nil
    }
  }
}
