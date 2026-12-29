#if DEBUG
  import AppKit
  import SwiftUI

  /// A motion that `-frames` draws at several times. Its windows never come to the screen.
  struct Film {
    let name: String
    let play: @MainActor (FilmStage) async throws -> Void

    init(_ name: String, play: @escaping @MainActor (FilmStage) async throws -> Void) {
      (self.name, self.play) = (name, play)
    }
  }

  enum FilmMaker {
    static func run(into folder: URL) {
      NSApp.setActivationPolicy(.prohibited)
      DeskPanel.staysHidden = true
      // As VoiceOver does it. Without it SwiftUI tells nothing about its buttons.
      let set = NSSelectorFromString("accessibilitySetValue:forAttribute:")
      _ = NSApp.perform(set, with: true, with: "AXEnhancedUserInterface")
      Task {
        do {
          try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
          for film in Film.all where DebugArguments.only.map({ film.name.contains($0) }) ?? true {
            for scheme in [ColorScheme.light, .dark] {
              try await film.play(FilmStage(name: film.name, folder: folder, scheme: scheme))
            }
          }
          exit(0)
        } catch {
          print("no film: \(error)")
          exit(1)
        }
      }
    }
  }

  /// Where the windows of a film stand, and what takes their pictures.
  final class FilmStage {
    /// The part of the screen in the pictures.
    var area = CGRect(x: 300, y: 300, width: 500, height: 420)

    let name: String
    let folder: URL
    let scheme: ColorScheme
    /// The first one is under the others.
    var windows: [NSWindow] = []

    init(name: String, folder: URL, scheme: ColorScheme) {
      (self.name, self.folder, self.scheme) = (name, folder, scheme)
    }

    var appearance: NSAppearance? { NSAppearance(named: scheme == .dark ? .darkAqua : .aqua) }

    /// A view on its ground, in a window.
    func show(_ view: some View, _ app: DeskModel, radius: CGFloat) {
      let top = CGPoint(x: 330, y: 690)
      let host = NSHostingView(
        rootView: VStack(spacing: 0) {
          view.raised(radius: radius)
          Spacer(minLength: 0)
        }.desk(app))
      let size = CGSize(width: max(host.fittingSize.width, 1), height: 380)
      let window = ShotWindow(
        contentRect: CGRect(x: top.x, y: top.y - size.height, width: size.width, height: size.height),
        styleMask: .borderless, backing: .buffered, defer: false)
      window.appearance = appearance
      window.backgroundColor = .clear
      window.isOpaque = false
      window.contentView = host
      host.layoutSubtreeIfNeeded()
      windows.append(window)
    }

    func wait(_ milliseconds: Int) async throws { try await Task.sleep(for: .milliseconds(milliseconds)) }

    /// `act`, and then a picture every `pause` milliseconds. A picture takes time too, so its name has the real one.
    /// `first`: the number of the first picture.
    func follow(for time: Int, every pause: Int = 30, from first: Int = 0, _ act: () -> Void) async throws {
      act()
      let start = CACurrentMediaTime()
      var now = 0
      while now < time {
        try take(at: first + now)
        try await wait(pause)
        now = Int((CACurrentMediaTime() - start) * 1000)
      }
      try take(at: first + now)
    }

    func take(at time: Int) throws {
      guard
        let rep = NSBitmapImageRep(
          bitmapDataPlanes: nil, pixelsWide: Int(area.width * 2), pixelsHigh: Int(area.height * 2),
          bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
          bytesPerRow: 0, bitsPerPixel: 0)?.retagging(with: .sRGB)
      else { throw CocoaError(.fileWriteUnknown) }
      rep.size = area.size
      let pictures = try windows.compactMap { window in
        try window.contentView.map { view in
          ShotMaker.tellRings(of: view, in: name)
          return (window, try ShotMaker.picture(of: view))
        }
      }
      NSGraphicsContext.saveGraphicsState()
      NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
      (scheme == .dark ? NSColor(white: 0.32, alpha: 1) : NSColor(white: 0.8, alpha: 1)).setFill()
      CGRect(origin: .zero, size: area.size).fill()
      for (window, picture) in pictures {
        picture.draw(
          in: window.frame.offsetBy(dx: -area.minX, dy: -area.minY), from: .zero, operation: .sourceOver,
          fraction: window.alphaValue, respectFlipped: true, hints: nil)
      }
      NSGraphicsContext.restoreGraphicsState()
      // With four digits, so the pictures are in order.
      let moment = time.formatted(.number.precision(.integerLength(4...)).grouping(.never))
      let file = "\(name)-\(scheme == .dark ? "dark" : "light")-\(moment)"
      guard let data = rep.representation(using: .png, properties: [:]) else { throw CocoaError(.fileWriteUnknown) }
      try data.write(to: folder.appending(path: file + ".png"))
      print(file)
    }
  }
#endif
