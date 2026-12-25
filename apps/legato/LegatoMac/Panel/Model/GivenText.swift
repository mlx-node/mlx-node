import AppKit
import LegatoDesk
import UniformTypeIdentifiers

/// What a person pasted or dropped.
enum GivenText {
  case text(String)
  case picture(CGImage)
  case file(URL)

  static let types: [NSPasteboard.PasteboardType] = [.fileURL, .string, .png, .tiff]

  /// Nil: nothing that has a text in it.
  init?(_ board: NSPasteboard) {
    // First, because a copied file has its name as a text too.
    let files = board.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL]
    if let file = files?.first {
      self = .file(file)
      return
    }
    let text = board.string(forType: .string).flatMap { $0.contains { !$0.isWhitespace } ? $0 : nil }
    // A picture of a web page comes with its address as the text.
    if let text, !Self.isAddress(text) {
      self = .text(text)
    } else if let data = board.data(forType: .png) ?? board.data(forType: .tiff), let picture = Self.picture(data) {
      self = .picture(picture)
    } else if let text {
      self = .text(text)
    } else {
      return nil
    }
  }

  private static func isAddress(_ text: String) -> Bool {
    !text.contains(where: \.isWhitespace) && (text.hasPrefix("http://") || text.hasPrefix("https://"))
  }

  private static func picture(_ data: Data) -> CGImage? {
    CGImageSourceCreateWithData(data as CFData, nil).flatMap { CGImageSourceCreateImageAtIndex($0, 0, nil) }
  }
}

/// What a dropped file is for Legato.
enum GivenFile: Equatable {
  case picture, text, letter, other

  init(_ url: URL) {
    let stored = (try? url.resourceValues(forKeys: [.contentTypeKey]))?.contentType
    let type = stored ?? UTType(filenameExtension: url.pathExtension)
    let letters = [UTType.rtf, UTType("org.openxmlformats.wordprocessingml.document")]
    if type?.conforms(to: .image) == true {
      self = .picture
    } else if letters.contains(where: { $0.map { type?.conforms(to: $0) == true } == true }) {
      self = .letter
    } else {
      self = type?.conforms(to: .text) == true ? .text : .other
    }
  }

  /// The text of a file with a text in it.
  @concurrent
  nonisolated func read(_ url: URL) async -> Result<String, PanelNotice> {
    // Four bytes for a character are the most.
    let limit = 4 * DeskLimits.characters
    let text: String?
    switch self {
    case .text:
      guard let file = try? FileHandle(forReadingFrom: url), let data = try? file.read(upToCount: limit + 1) else {
        return .failure(.file)
      }
      if data.count > limit { return .failure(.selection(.tooLong)) }
      text = Self.decode(data)
    case .letter: text = (try? NSAttributedString(url: url, options: [:], documentAttributes: nil))?.string
    case .picture, .other: text = nil
    }
    guard let text, text.contains(where: { !$0.isWhitespace }) else { return .failure(.file) }
    return text.count > DeskLimits.characters ? .failure(.selection(.tooLong)) : .success(text)
  }

  private nonisolated static func decode(_ data: Data) -> String? {
    if let text = String(data: data, encoding: .utf8) { return text }
    var text: NSString?
    let encoding = NSString.stringEncoding(
      for: data, encodingOptions: nil, convertedString: &text, usedLossyConversion: nil)
    return encoding == 0 ? nil : text as String?
  }
}
