#if os(macOS)
  import AppKit
  import ImageIO
  import LegatoKit
  import ScreenCaptureKit
  import VisionKit

  /// Pictures of the displays, and the text in a picture. The analyzer of the system reads it, on this Mac. The
  /// accurate mode of Vision needs 25 seconds for its first picture.
  @MainActor
  public final class ScreenText: PictureText {
    public init() {}

    // MARK: Displays

    public func displays() async throws(PictureProblem) -> [DisplayPicture] {
      // Without it the first call below would bring the question of the system. ``DeskAccess/askForScreen()`` does
      // that.
      guard CGPreflightScreenCaptureAccess() else { throw .noAccess }
      do {
        let pictures = try await Self.pictures()
        if !pictures.isEmpty { return pictures }
      } catch {
        let error = error as NSError
        if error.domain == SCStreamErrorDomain, error.code == SCStreamError.userDeclined.rawValue { throw .noAccess }
      }
      throw .failed
    }

    private nonisolated static func pictures() async throws -> [DisplayPicture] {
      let content = try await SCShareableContent.excludingDesktopWindows(false, onScreenWindowsOnly: true)
      let own = content.applications.filter { $0.processID == getpid() }
      var pictures: [DisplayPicture] = []
      for display in content.displays {
        let filter = SCContentFilter(display: display, excludingApplications: own, exceptingWindows: [])
        let settings = SCStreamConfiguration()
        // In pixels, not in points: small text at half its size cannot be read.
        settings.width = Int(filter.contentRect.width * CGFloat(filter.pointPixelScale))
        settings.height = Int(filter.contentRect.height * CGFloat(filter.pointPixelScale))
        settings.showsCursor = false
        let image = try await SCScreenshotManager.captureImage(contentFilter: filter, configuration: settings)
        pictures.append(DisplayPicture(screenId: display.displayID, image: image))
      }
      return pictures
    }

    // MARK: Text

    public func text(in image: CGImage) async throws(PictureProblem) -> String {
      guard ImageAnalyzer.isSupported else { throw .failed }
      let text: String
      do { text = try await Self.read(image) } catch { throw .failed }
      let joined = Paragraphs.join(text, isWord: Self.words(of: text))
      guard joined.contains(where: { !$0.isWhitespace }) else { throw .noText }
      return joined
    }

    public func text(inFile url: URL) async throws(PictureProblem) -> String {
      guard let image = await Self.image(at: url) else { throw .notAPicture }
      return try await text(in: image)
    }

    /// The words of the language of `text`. No word at all in a language that the Mac has no list for.
    static func words(of text: String) -> (String) -> Bool {
      let checker = NSSpellChecker.shared
      let code = Locale.Language(identifier: Languages.detect(text) ?? "en").languageCode?.identifier ?? "en"
      let list = checker.availableLanguages.first { $0 == code || $0.hasPrefix(code + "_") }
      return { word in
        guard let list else { return false }
        return checker.checkSpelling(
          of: word, startingAt: 0, language: list, wrap: false, inSpellDocumentWithTag: 0, wordCount: nil
        ).location == NSNotFound
      }
    }

    private nonisolated static func read(_ image: CGImage) async throws -> String {
      let analyzer = ImageAnalyzer()
      let settings = ImageAnalyzer.Configuration([.text])
      let factor = factor(width: image.width, height: image.height)
      let shown = factor > 1 ? scaled(image, by: factor) ?? image : image
      let text = try await analyzer.analyze(shown, orientation: .up, configuration: settings).transcript
      // It finds nothing in some wide pictures with long lines, and the same picture a little smaller works.
      let widest = 2400
      guard text.isEmpty, image.width > widest,
        let smaller = scaled(image, by: Double(widest) / Double(image.width))
      else { return text }
      return try await analyzer.analyze(smaller, orientation: .up, configuration: settings).transcript
    }

    /// A small frame, or one from a display without Retina, has letters of a few pixels. At twice the size, 11 pt
    /// English went from three wrong letters to none, and Korean from 21 to none. It costs 20 ms.
    nonisolated static func factor(width: Int, height: Int) -> Double { width * height <= 1_500_000 ? 2 : 1 }

    private nonisolated static func scaled(_ image: CGImage, by factor: Double) -> CGImage? {
      let size = CGSize(
        width: max(1, (Double(image.width) * factor).rounded()),
        height: max(1, (Double(image.height) * factor).rounded()))
      guard let space = CGColorSpace(name: CGColorSpace.sRGB),
        let context = CGContext(
          data: nil, width: Int(size.width), height: Int(size.height), bitsPerComponent: 8, bytesPerRow: 0,
          space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
      else { return nil }
      context.interpolationQuality = .high
      context.draw(image, in: CGRect(origin: .zero, size: size))
      return context.makeImage()
    }

    /// The first picture of a file, turned the right way up, and at most 8192 pixels long.
    @concurrent
    private nonisolated static func image(at url: URL) async -> CGImage? {
      guard let source = CGImageSourceCreateWithURL(url as CFURL, nil), CGImageSourceGetCount(source) > 0 else {
        return nil
      }
      let options: [CFString: Any] = [
        kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
        kCGImageSourceThumbnailMaxPixelSize: 8192,
      ]
      return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }
  }
#endif
