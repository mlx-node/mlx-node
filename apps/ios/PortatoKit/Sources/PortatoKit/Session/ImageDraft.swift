import Foundation
import Observation

/// A picture in the box: a saved one, or one from this device.
public enum DraftPicture: Sendable, Equatable, Identifiable {
  case saved(String)
  case given(PreparedImage)

  public var id: String {
    switch self {
    case .saved(let id): id
    case .given(let image): image.id.uuidString
    }
  }

  var json: JSON {
    switch self {
    case .saved(let id): ["imageId": .string(id)]
    case .given(let image): ["dataBase64": .string(image.jpeg.base64EncodedString()), "mimeType": "image/jpeg"]
    }
  }
}

/// The words and the pictures of one box that are not sent yet.
@MainActor @Observable
public final class ImageDraft {
  /// The engine takes at most 16 pictures in one run, the open one too.
  public static let maxPictures = 15

  public var text = ""
  public var pictures: [DraftPicture] = []
  /// The pictures that the app reads now.
  public private(set) var reads: [Read] = []
  /// A run is on its way to the host.
  public internal(set) var isSending = false
  public var hasText: Bool { !text.allSatisfy(\.isWhitespace) }
  public var isEmpty: Bool { !hasText && pictures.isEmpty }
  public var isFull: Bool { pictures.count >= Self.maxPictures }

  /// A group of pictures on its way into a box. It follows its words when they go to another box.
  @MainActor
  public final class Read {
    public fileprivate(set) var draft: ImageDraft
    fileprivate init(_ draft: ImageDraft) { self.draft = draft }

    public func end() { draft.reads.removeAll { $0 === self } }
  }

  public func startRead() -> Read {
    let read = Read(self)
    reads.append(read)
    return read
  }

  struct Sent {
    var text: String
    var pictures: [DraftPicture]
    var reads: [Read] = []
  }

  func take() -> Sent {
    defer { (text, pictures, reads) = ("", [], []) }
    return Sent(text: text, pictures: pictures, reads: reads)
  }

  /// Puts words and pictures back, before what came after them.
  func giveBack(_ sent: Sent) {
    text = [sent.text, text].filter { !$0.allSatisfy(\.isWhitespace) }.joined(separator: "\n")
    let new = sent.pictures.filter { picture in !pictures.contains { $0.id == picture.id } }
    pictures = Array((new + pictures).prefix(Self.maxPictures))
    for read in sent.reads { read.draft = self }
    reads += sent.reads
  }
}

/// The choices of the box. They stay from one picture to the next.
public struct ImageChoices: Sendable, Equatable {
  public var shape = ImageShape.square
  /// The shape of a change; nil keeps the shape of the picture.
  public var editShape: ImageShape?
  public var isLarge = false
  public var speed = ImageSpeed.fast
  /// Nil is a new one each time.
  public var seed: Int?
  /// Words for what the picture must not show. Only a fine run takes them.
  public var leaveOut = ""

  public init() {}

  /// Nil keeps the shape of the last picture.
  public func size(_ task: ImageTask) -> ImageSize? {
    (task == .edit ? editShape : shape)?.size(isLarge: isLarge)
  }

  func body(_ text: String, sources: [DraftPicture]) -> JSON {
    var body: [String: JSON] = [
      "prompt": .string(text.trimmingCharacters(in: .whitespacesAndNewlines)),
      "sources": .array(sources.map(\.json)), "speed": .string(speed.rawValue),
    ]
    if let size = size(sources.isEmpty ? .create : .edit) { body["size"] = size.json }
    if let seed { body["seed"] = .number(Double(seed)) }
    let leaveOut = leaveOut.trimmingCharacters(in: .whitespacesAndNewlines)
    if speed == .fine, !leaveOut.isEmpty { body["leaveOut"] = .string(leaveOut) }
    return .object(body)
  }
}

/// A change that the person wrote while its picture was drawn. It starts on the finished picture.
public struct HeldChange: Sendable, Equatable, Identifiable {
  public let id = UUID()
  public var jobId: String
  public var text: String
  /// It is on its way to the host, so it is too late to remove it.
  public internal(set) var isStarting = false
  var pictures: [DraftPicture]
  var choices: ImageChoices
}
