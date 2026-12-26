#if DEBUG
  import AppKit
  import SwiftUI

  extension Shot {
    static var overlay: [Shot] {
      let size = CGSize(width: 720, height: 450)
      return [
        Shot("overlay", ground: .none, size: size) { OverlayView(image: screen) { _ in } },
        Shot("overlay-frame", ground: .none, size: size) {
          OverlayView(image: screen, frame: CGRect(x: 48, y: 50, width: 300, height: 76)) { _ in }
        },
      ]
    }

    /// An invented screen.
    private static var screen: CGImage {
      let image = NSImage(size: NSSize(width: 720, height: 450), flipped: true) { area in
        NSColor.white.setFill()
        area.fill()
        ("Wind on the upper deck\nBring a warm coat." as NSString).draw(
          in: area.insetBy(dx: 60, dy: 60),
          withAttributes: [.font: NSFont.systemFont(ofSize: 22), .foregroundColor: NSColor.black])
        return true
      }
      return image.cgImage(forProposedRect: nil, context: nil, hints: nil)!
    }
  }
#endif
