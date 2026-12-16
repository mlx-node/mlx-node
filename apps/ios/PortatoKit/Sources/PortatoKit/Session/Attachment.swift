import CoreGraphics
import Foundation
import ImageIO
import PDFKit

/// Why a file was not added: the sentence for the person.
public struct AttachRefusal: Error, Sendable, Equatable {
  public let message: String
  public init(message: String) { self.message = message }
}

/// One thing a message carries. The limits are the host's (`packages/dashboard/src/chat/attachment-rule.ts`).
public struct Attachment: Sendable, Equatable, Identifiable {
  /// Files, pictures and folders that one message holds at most.
  public static let maxPerMessage = 4
  static let maxTextBytes = 20_000
  /// The text of one message with its text files.
  static let maxMessageBytes = 90_000
  /// PDF pages of one message.
  static let maxPdfPages = 20
  static let maxPageBytes = 589_824
  /// Base64 of all pictures and pages of one message.
  static let maxPictureCharacters = 6 * 1024 * 1024
  static let maxFileBytes = 50 * 1024 * 1024

  public enum Body: Sendable, Equatable {
    case image(PreparedImage)
    case text(name: String, text: String)
    /// JPEG pages.
    case pdf(name: String, pages: [Data])
    case folder(name: String, path: String)
  }
  public let id = UUID()
  public let body: Body

  public init(_ body: Body) { self.body = body }

  /// The model must see pictures to read it.
  public var needsSight: Bool {
    switch body {
    case .image, .pdf: true
    case .text, .folder: false
    }
  }

  /// The characters of its pictures as the host stores them.
  private var pictureCharacters: Int {
    func stored(_ data: Data) -> Int { (data.count + 2) / 3 * 4 }
    return switch body {
    case .image(let image): stored(image.jpeg)
    case .pdf(_, let pages): pages.map(stored).reduce(0, +)
    case .text, .folder: 0
    }
  }

  private var pdfPages: Int { if case .pdf(_, let pages) = body { pages.count } else { 0 } }

  /// Why these cannot go together with `text`; nil when they can.
  public static func problem(_ attachments: [Attachment], text: String) -> String? {
    var bytes = text.utf8.count
    var folders: Set<String> = []
    for attachment in attachments {
      switch attachment.body {
      case .text(_, let text): bytes += numberedBytes(text)
      case .folder(let name, let path):
        if !folders.insert(path).inserted { return "\(name) is attached twice. Remove one." }
      case .image, .pdf: break
      }
    }
    if !attachments.isEmpty, bytes > maxMessageBytes {
      return "The text and the files are too large for one message. Remove a file or shorten the text."
    }
    let pages = attachments.map(\.pdfPages).reduce(0, +)
    if pages > maxPdfPages {
      return "The PDFs have \(pages) pages. Up to \(maxPdfPages) pages fit in one message. Remove one."
    }
    return attachments.map(\.pictureCharacters).reduce(0, +) > maxPictureCharacters
      ? "The pictures and pages are too large for one message. Remove one." : nil
  }

  var json: JSON {
    switch body {
    case .image(let image): image.json
    case .text(let name, let text): ["kind": "file", "name": .string(name), "text": .string(text)]
    case .pdf(let name, let pages):
      ["kind": "pdf", "name": .string(name), "images": .array(pages.map { .string($0.base64EncodedString()) })]
    case .folder(_, let path): ["kind": "folder", "path": .string(path)]
    }
  }

  // MARK: Read a file

  /// Reads a file that the person picked: a picture, a PDF or a text file.
  @concurrent
  public static func read(_ url: URL, seesImages: Bool) async throws(AttachRefusal) -> Attachment {
    let name = safeName(url.lastPathComponent)
    let isScoped = url.startAccessingSecurityScopedResource()
    defer { if isScoped { url.stopAccessingSecurityScopedResource() } }
    let size = (try? url.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
    guard size <= maxFileBytes else {
      throw AttachRefusal(message: "\(name) is too large. Files can be up to 50 MB.")
    }
    guard let data = try? Data(contentsOf: url) else { throw AttachRefusal(message: "\(name) could not be read.") }
    return try await read(data, name: name, seesImages: seesImages)
  }

  static func read(_ data: Data, name: String, seesImages: Bool) async throws(AttachRefusal) -> Attachment {
    guard !data.isEmpty else { throw AttachRefusal(message: "\(name) is empty.") }
    if data.prefix(1024).range(of: Data("%PDF-".utf8)) != nil {
      guard seesImages else {
        throw AttachRefusal(
          message: "\(name) was not added. This model cannot see images, and PDF pages are sent as images.")
      }
      return Attachment(.pdf(name: name, pages: try pages(of: data, name: name)))
    }
    if let source = CGImageSourceCreateWithData(data as CFData, nil), CGImageSourceGetType(source) != nil,
      CGImageSourceGetCount(source) > 0
    {
      guard seesImages else {
        throw AttachRefusal(message: "\(name) was not added. This model cannot see images.")
      }
      do throws(PreparedImage.Problem) {
        return Attachment(.image(try await PreparedImage.prepare(data)))
      } catch {
        throw AttachRefusal(message: error.sentence(name))
      }
    }
    return Attachment(.text(name: name, text: try text(of: data, name: name)))
  }

  private static func text(of data: Data, name: String) throws(AttachRefusal) -> String {
    guard !data.prefix(8192).contains(0), var text = String(validating: data, as: UTF8.self) else {
      throw AttachRefusal(message: "\(name) is not a text file, a PDF or a picture.")
    }
    if text.unicodeScalars.first == "\u{FEFF}" { text.unicodeScalars.removeFirst() }
    guard numberedBytes(text) <= maxTextBytes else {
      throw AttachRefusal(message: "\(name) is too long. Text files can have about 5,000 tokens (20 KB).")
    }
    return text
  }

  /// The bytes of the text as the agent shows it to the model: each line with its number and an arrow.
  static func numberedBytes(_ text: String) -> Int {
    var lines = text.utf8.split(separator: 0x0A, omittingEmptySubsequences: false)
    let last = lines.removeLast()
    var bytes = 0, count = 0
    func add(_ length: Int) {
      count += 1
      bytes += length + String(count).utf8.count + 3
    }
    for line in lines { add(line.last == 0x0D ? line.count - 1 : line.count) }
    if !last.isEmpty { add(last.count) }
    return count == 0 ? 0 : bytes + count - 1
  }

  /// The name as the host keeps it: no path, no control character and none of `# " < > / \`, 120 characters at most.
  static func safeName(_ name: String) -> String {
    let last = name.split(whereSeparator: { $0 == "/" || $0 == "\\" }).last.map(String.init) ?? ""
    var out = ""
    for scalar in last.unicodeScalars {
      let isUnsafe = scalar.value < 0x20 || (0x7F...0x9F).contains(scalar.value) || "#\"<>".unicodeScalars.contains(scalar)
      let next = isUnsafe ? "_" : String(scalar)
      if out.utf16.count + next.utf16.count > 120 { break }
      out += next
    }
    return out.isEmpty || out == "." || out == ".." ? "file" : out
  }

  // MARK: PDF

  private static func pages(of data: Data, name: String) throws(AttachRefusal) -> [Data] {
    guard let document = PDFDocument(data: data) else {
      throw AttachRefusal(message: "\(name) could not be opened. The file is damaged or is not a PDF.")
    }
    guard !document.isLocked || document.unlock(withPassword: "") else {
      throw AttachRefusal(message: "\(name) is locked with a password. Remove the password and add it again.")
    }
    let count = document.pageCount
    guard count > 0 else { throw AttachRefusal(message: "\(name) has no pages.") }
    guard count <= maxPdfPages else {
      throw AttachRefusal(message: "\(name) has \(count) pages. Up to \(maxPdfPages) pages fit in one message.")
    }
    var pages: [Data] = []
    for number in 1...count {
      guard let page = document.page(at: number - 1).flatMap(draw) else {
        throw AttachRefusal(message: "Page \(number) of \(name) could not be drawn.")
      }
      pages.append(page)
    }
    return pages
  }

  /// The drawn size: the long side at most 1,280 and the area at most 1,048,576.
  static func pageSize(_ width: Double, _ height: Double) -> CGSize {
    let scale = min(1280 / max(width, height), (1_048_576 / (width * height)).squareRoot())
    return CGSize(width: max(1, (width * scale).rounded(.down)), height: max(1, (height * scale).rounded(.down)))
  }

  /// PDFKit and not Core Graphics, which leaves out marks on the page: what a person covered would be readable.
  private static func draw(_ page: PDFPage) -> Data? {
    let box = page.bounds(for: .cropBox)
    guard box.width > 0, box.height > 0 else { return nil }
    let isTurned = page.rotation % 180 != 0
    let natural = isTurned ? CGSize(width: box.height, height: box.width) : box.size
    let size = pageSize(natural.width, natural.height)
    guard
      let context = CGContext(
        data: nil, width: Int(size.width), height: Int(size.height), bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
    else { return nil }
    context.setFillColor(gray: 1, alpha: 1)
    context.fill(CGRect(origin: .zero, size: size))
    context.scaleBy(x: size.width / natural.width, y: size.height / natural.height)
    page.draw(with: .cropBox, to: context)
    guard let image = context.makeImage() else { return nil }
    for quality in [0.85, 0.7, 0.5] {
      if let jpeg = PreparedImage.encode(image, quality: quality), jpeg.count <= maxPageBytes { return jpeg }
    }
    return nil
  }
}

extension PreparedImage.Problem {
  public func sentence(_ name: String) -> String {
    switch self {
    case .unreadable: "\(name) could not be read."
    case .tooSmall: "\(name) is too small for the model to see."
    case .tooLarge: "\(name) could not be made small enough to attach."
    }
  }
}
