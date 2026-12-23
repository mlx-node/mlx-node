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
    /// Only Work takes it: its agent opens the file on the computer.
    case upload(Upload)
  }
  public let id = UUID()
  public let body: Body

  public init(_ body: Body) { self.body = body }

  public var upload: Upload? { if case .upload(let upload) = body { upload } else { nil } }

  /// The model must see pictures to read it.
  public var needsSight: Bool {
    switch body {
    case .image, .pdf: true
    case .text, .folder, .upload: false
    }
  }

  /// The characters of its pictures as the host stores them.
  private var pictureCharacters: Int {
    func stored(_ data: Data) -> Int { (data.count + 2) / 3 * 4 }
    return switch body {
    case .image(let image): stored(image.jpeg)
    case .pdf(_, let pages): pages.map(stored).reduce(0, +)
    case .text, .folder, .upload: 0
    }
  }

  private var pdfPages: Int { if case .pdf(_, let pages) = body { pages.count } else { 0 } }

  /// Why these cannot go together with `text`; nil when they can.
  public static func problem(_ attachments: [Attachment], text: String) -> String? {
    if attachments.count > maxPerMessage { return "Up to 4 files or folders per message. Remove one." }
    var bytes = text.utf8.count
    var folders: Set<String> = []
    for attachment in attachments {
      switch attachment.body {
      case .text(_, let text): bytes += numberedBytes(text)
      case .folder(let name, let path):
        if !folders.insert(path).inserted { return "\(name) is attached twice. Remove one." }
      case .image, .pdf, .upload: break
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

  /// As the transcript has it. A picture has no place on the computer yet.
  @MainActor var shown: UserAttachment {
    switch body {
    case .image(let image): .image(bytes: image.jpeg.count, block: nil)
    case .text(let name, let text): .file(name: name, bytes: text.utf8.count)
    case .pdf(let name, let pages): .pdf(name: name, pages: pages.count)
    case .folder(let name, let path): .folder(name: name, path: path)
    case .upload(let upload): .file(name: upload.name, bytes: upload.bytes)
    }
  }

  @MainActor var json: JSON {
    switch body {
    case .image(let image): image.json
    case .text(let name, let text): ["kind": "file", "name": .string(name), "text": .string(text)]
    case .pdf(let name, let pages):
      ["kind": "pdf", "name": .string(name), "images": .array(pages.map { .string($0.base64EncodedString()) })]
    case .folder(_, let path): ["kind": "folder", "path": .string(path)]
    case .upload(let upload): upload.json
    }
  }

  // MARK: Read a file

  /// Reads a file that the person picked. One that cannot go inside a message becomes an upload that has not started.
  @concurrent
  public static func read(_ url: URL, seesImages: Bool) async throws(AttachRefusal) -> Attachment {
    let file = try UploadFile.open(url)
    switch try await fit(file, seesImages: seesImages) {
    case .inside(let body): return Attachment(body)
    case .outside(let reason): return Attachment(.upload(await Upload(file, reason: reason)))
    }
  }

  /// Whether a file goes inside a message.
  enum Fit: Sendable, Equatable {
    case inside(Body)
    case outside(Upload.Reason)
  }

  private static func fit(_ file: UploadFile, seesImages: Bool) async throws(AttachRefusal) -> Fit {
    let unreadable = AttachRefusal(message: "\(file.name) could not be read.")
    guard file.bytes <= maxFileBytes else {
      guard let head = file.read(at: 0, count: headBytes) else { throw unreadable }
      return .outside(isPdf(head) ? .large : isText(head) ? .long : .kind)
    }
    guard let data = file.data() else { throw unreadable }
    return try await fit(data, name: file.name, seesImages: seesImages)
  }

  static func fit(_ data: Data, name: String, seesImages: Bool) async throws(AttachRefusal) -> Fit {
    if isPdf(data) {
      let document = try document(data, name: name)
      guard document.pageCount <= maxPdfPages else { return .outside(.long) }
      guard seesImages else {
        throw AttachRefusal(
          message: "\(name) was not added. This model cannot see images, and PDF pages are sent as images.")
      }
      return .inside(.pdf(name: name, pages: try pages(of: document, name: name)))
    }
    if let source = CGImageSourceCreateWithData(data as CFData, nil), CGImageSourceGetType(source) != nil,
      CGImageSourceGetCount(source) > 0
    {
      guard seesImages else {
        throw AttachRefusal(message: "\(name) was not added. This model cannot see images.")
      }
      do throws(PreparedImage.Problem) {
        return .inside(.image(try await PreparedImage.prepare(data)))
      } catch {
        throw AttachRefusal(message: error.sentence(name))
      }
    }
    guard isText(data) else { return .outside(.kind) }
    // The line numbers only add to the size, so a long file needs no full read.
    guard data.count <= maxTextBytes + byteOrderMark.utf8.count else { return .outside(.long) }
    guard var text = String(validating: data, as: UTF8.self) else { return .outside(.kind) }
    if text.hasPrefix(byteOrderMark) { text.unicodeScalars.removeFirst() }
    return numberedBytes(text) <= maxTextBytes ? .inside(.text(name: name, text: text)) : .outside(.long)
  }

  private static let headBytes = 8192
  private static let byteOrderMark = "\u{FEFF}"

  private static func isPdf(_ data: Data) -> Bool { data.prefix(1024).range(of: Data("%PDF-".utf8)) != nil }

  /// Looks at the start only. Its end can cut a character of 2 to 4 bytes.
  private static func isText(_ data: Data) -> Bool {
    let head = data.prefix(headBytes)
    return !head.contains(0) && (0...3).contains { String(validating: head.dropLast($0), as: UTF8.self) != nil }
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

  private static func document(_ data: Data, name: String) throws(AttachRefusal) -> PDFDocument {
    guard let document = PDFDocument(data: data) else {
      throw AttachRefusal(message: "\(name) could not be opened. The file is damaged or is not a PDF.")
    }
    guard !document.isLocked || document.unlock(withPassword: "") else {
      throw AttachRefusal(message: "\(name) is locked with a password. Remove the password and add it again.")
    }
    guard document.pageCount > 0 else { throw AttachRefusal(message: "\(name) has no pages.") }
    return document
  }

  private static func pages(of document: PDFDocument, name: String) throws(AttachRefusal) -> [Data] {
    var pages: [Data] = []
    for number in 1...document.pageCount {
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
