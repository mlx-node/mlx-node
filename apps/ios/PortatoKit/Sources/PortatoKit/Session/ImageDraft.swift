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

/// The shape of a change: keep the picture's shape, let the prompt rewriter pick it, or fix an aspect ratio.
public enum EditShape: Sendable, Hashable {
  case same
  case auto
  case fixed(ImageShape)
}

/// The choices of the box. They stay from one picture to the next.
public struct ImageChoices: Sendable, Equatable {
  /// The shape of a new picture; nil lets the prompt rewriter pick the aspect ratio (Auto) when active,
  /// and falls back to square otherwise.
  public var shape: ImageShape? = nil
  /// The shape of a change; `.same` keeps the shape of the picture, `.auto` lets the prompt rewriter pick it when active.
  public var editShape: EditShape = .same
  public var isLarge = false
  public var speed = ImageSpeed.fine
  /// Nil is a new one each time.
  public var seed: Int?
  /// Words for what the picture must not show.
  public var leaveOut = ""
  /// Rewrite the prompt with the prompt rewriter before drawing, when installed on the host.
  public var rewritePrompt = true

  public init() {}

  /// Whether prompt rewriting will run for the given host availability.
  public func isRewriting(promptRewriterReady: Bool) -> Bool {
    promptRewriterReady && rewritePrompt
  }

  /// Whether Auto aspect ratio applies for `task` with the given host availability.
  public func isAutoShape(_ task: ImageTask, promptRewriterReady: Bool) -> Bool {
    guard isRewriting(promptRewriterReady: promptRewriterReady) else { return false }
    return switch task {
    case .create: shape == nil
    case .edit: editShape == .auto
    }
  }

  /// Nil keeps the shape of the last picture (for edit) or lets the prompt rewriter pick it (Auto).
  public func size(_ task: ImageTask, promptRewriterReady: Bool = false) -> ImageSize? {
    if task == .edit {
      switch editShape {
      case .same, .auto: return nil
      case .fixed(let shape): return shape.size(isLarge: isLarge)
      }
    }
    if isAutoShape(.create, promptRewriterReady: promptRewriterReady) { return nil }
    return (shape ?? .square).size(isLarge: isLarge)
  }

  func body(_ text: String, sources: [DraftPicture], promptRewriterReady: Bool = false) -> JSON {
    let task: ImageTask = sources.isEmpty ? .create : .edit
    var body: [String: JSON] = [
      "prompt": .string(text.trimmingCharacters(in: .whitespacesAndNewlines)),
      "sources": .array(sources.map(\.json)), "speed": .string(speed.rawValue),
    ]
    if isAutoShape(task, promptRewriterReady: promptRewriterReady) {
      body["autoSize"] = .bool(true)
      body["targetResolution"] = .number(isLarge ? 2_048 : 1_024)
    } else if let size = size(task, promptRewriterReady: promptRewriterReady) {
      body["size"] = size.json
    }
    if !rewritePrompt {
      body["rewritePrompt"] = .bool(false)
    }
    if let seed { body["seed"] = .number(Double(seed)) }
    let leaveOut = leaveOut.trimmingCharacters(in: .whitespacesAndNewlines)
    if !leaveOut.isEmpty { body["leaveOut"] = .string(leaveOut) }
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
