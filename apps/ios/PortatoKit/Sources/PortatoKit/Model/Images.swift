import Foundation

public enum ImageTask: String, Sendable, CaseIterable { case create, edit }
public enum ImageSpeed: String, Sendable, CaseIterable { case fast, fine }

public struct ImageSize: Sendable, Hashable {
  public var width: Int
  public var height: Int
  public init(_ width: Int, _ height: Int) { (self.width, self.height) = (width, height) }

  init(_ json: JSON) { self.init(json.width.int ?? 0, json.height.int ?? 0) }
  public var ratio: Double { width > 0 && height > 0 ? Double(width) / Double(height) : 1 }
  public var megapixels: Double { Double(width * height) / 1_000_000 }
  var json: JSON { ["width": .number(Double(width)), "height": .number(Double(height))] }
}

/// One saved picture (`packages/dashboard/src/images/types.ts`). Pictures made from each other share a family.
public struct ImageRecord: Sendable, Equatable, Identifiable {
  /// `given`: a picture that a person gave; it has no words. `variation`: the words of its parent with a new seed.
  public enum Kind: String, Sendable { case create, edit, variation, given = "import" }

  public var id: String
  public var familyId: String
  public var parentId: String?
  public var kind: Kind
  public var prompt: String
  public var rewrittenPrompt: String?
  public var size: ImageSize
  public var seed: Int?
  public var steps: Int?
  public var speed: ImageSpeed?
  public var model: String?
  public var sourceIds: [String]
  public var createdAt: Date
  /// Milliseconds of the run without the load of the model.
  public var elapsedMs: Double?
  public var license: ImageModelLicense? { model.flatMap(ImageModelLicense.forModel) }

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    familyId = json.familyId.string ?? id
    parentId = json.parentId.string
    kind = json.kind.string.flatMap(Kind.init) ?? .create
    prompt = json.prompt.string ?? ""
    rewrittenPrompt = json.rewrittenPrompt.string
    size = ImageSize(json)
    seed = json.seed.int
    steps = json.steps.int
    speed = json.speed.string.flatMap(ImageSpeed.init)
    model = json.model.string
    sourceIds = json.sourceIds.array.compactMap(\.string)
    createdAt = json.createdAt.date ?? .distantPast
    elapsedMs = json.elapsedMs.double
  }
}

/// A run that draws or waits. Its picture has its id.
public struct ImageJob: Sendable, Equatable, Identifiable {
  public enum Status: String, Sendable { case waiting, rewriting, loading, drawing, finishing }

  public var id: String
  public var task: ImageTask
  public var kind: ImageRecord.Kind
  public var status: Status
  public var prompt: String
  public var rewrittenPrompt: String?
  public var speed: ImageSpeed
  public var size: ImageSize
  /// True when the prompt rewriter is choosing the output aspect ratio (`size: "auto"`).
  public var autoSize: Bool
  public var sourceIds: [String]
  public var parentId: String?
  public var familyId: String?
  public var step: Int
  public var totalSteps: Int
  /// The picture after the last step, small.
  public var preview: Data?
  /// Milliseconds that the drawing takes by the runs before it, without the load of the model.
  public var estimateMs: Double?

  init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    task = json.task.string.flatMap(ImageTask.init) ?? .create
    kind = json.kind.string.flatMap(ImageRecord.Kind.init) ?? .create
    status = json.status.string.flatMap(Status.init) ?? .waiting
    prompt = json.prompt.string ?? ""
    rewrittenPrompt = json.rewrittenPrompt.string
    speed = json.speed.string.flatMap(ImageSpeed.init) ?? .fine
    size = ImageSize(json)
    autoSize = json.autoSize.bool ?? false
    sourceIds = json.sourceIds.array.compactMap(\.string)
    parentId = json.parentId.string
    familyId = json.familyId.string
    step = json.step.int ?? 0
    totalSteps = json.totalSteps.int ?? 0
    preview = json.preview.dataUrl.string.flatMap { url in
      url.firstIndex(of: ",").flatMap { Data(base64Encoded: String(url[url.index(after: $0)...])) }
    }
    estimateMs = json.estimateMs.double
  }
}

/// A run that failed. The host keeps it until it is drawn again or dismissed.
public struct ImageFailure: Sendable, Equatable, Identifiable {
  public var id: String
  public var job: ImageJob
  public var code: String
  public var message: String
  public var isOutOfMemory: Bool { code == "out_of_memory" }

  init?(_ json: JSON) {
    guard let id = json.id.string, let job = ImageJob(json.job) else { return nil }
    self.id = id
    self.job = job
    code = json.code.string ?? ""
    message = json.message.string ?? ""
  }
}

/// One download of the picture models. The two models share some parts.
public struct ImagePart: Sendable, Equatable, Identifiable {
  public var slug: String
  public var label: String
  public var sizeBytes: Double
  public var isPresent: Bool
  /// The folder that holds its files for `POST /api/images/delete-folders`, or nil when absent / not in one folder.
  public var folder: String?
  /// Whether this part can be deleted independently without erasing another part's files in the same folder.
  public var isDeletable: Bool
  /// True for optional enhancements (such as prompt rewriters) downloaded separately from core models.
  public var optional: Bool
  public var tasks: [ImageTask]
  public var id: String { slug }

  init?(_ json: JSON) {
    guard let slug = json.slug.string else { return nil }
    self.slug = slug
    label = json.label.string ?? slug
    sizeBytes = json.sizeBytes.double ?? 0
    isPresent = json.present.bool ?? false
    folder = json.folder.string
    isDeletable = json.deletable.bool ?? (isPresent && folder != nil)
    optional = json.optional.bool ?? false
    tasks = json.tasks.array.compactMap { $0.string.flatMap(ImageTask.init) }
  }
}

/// License notice for a picture model with special usage restrictions.
/// The desktop's `imageModelLicense` (`packages/dashboard/ui/src/lib/images/families.ts`). Change both together.
public struct ImageModelLicense: Sendable, Equatable, Hashable {
  public let tag: String
  public let title: String
  public let summary: String
  public let footnote: String
  public let urlString: String
  public var url: URL? { URL(string: urlString) }

  public static let qwenImage21 = ImageModelLicense(
    tag: "Non-commercial",
    title: "Qwen Research License",
    summary: "For research and evaluation only. Commercial use needs a separate license from Qwen.",
    footnote:
      "Downloading or using Qwen Image 2.1 accepts the Qwen Research License Agreement. Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd.",
    urlString: "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE")

  public static func forModel(_ name: String) -> ImageModelLicense? {
    name == "Qwen-Image-2.1" ? .qwenImage21 : nil
  }
}

public struct ImageModel: Sendable, Equatable {
  public var name: String
  /// Every file is on the host's disk.
  public var isReady: Bool
  /// The engine holds it in memory.
  public var isLoaded: Bool
  /// The optional prompt rewriter for this task is on the host's disk.
  public var promptRewriterReady: Bool
  public var license: ImageModelLicense? { ImageModelLicense.forModel(name) }

  init(_ json: JSON) {
    name = json.name.string ?? ""
    isReady = json.ready.bool ?? false
    isLoaded = json.loaded.bool ?? false
    promptRewriterReady = json.promptRewriterReady.bool ?? false
  }
}

/// How long the host's last runs took.
public struct ImageTiming: Sendable, Equatable {
  public var fixedMs: Double
  public var msPerMegapixelStep: Double
  /// Milliseconds the prompt rewriter took on the last rewritten run, when known.
  public var rewriteMs: Double?

  init?(_ json: JSON) {
    guard let fixed = json.fixedMs.double, let step = json.msPerMegapixelStep.double else { return nil }
    (fixedMs, msPerMegapixelStep) = (fixed, step)
    rewriteMs = json.rewriteMs.double
  }

  /// Milliseconds of a run. A source costs an edit about as much as a megapixel of its result.
  public func estimate(_ task: ImageTask, _ speed: ImageSpeed, size: ImageSize?, sources: Int) -> Double {
    // An edit with no size draws about this many pixels.
    let megapixels = (size ?? ImageSize(1024, 1024)).megapixels
    let amount = task == .edit ? (megapixels + Double(max(1, sources))) / 2 : megapixels
    return fixedMs + Double(task.steps(speed)) * amount * msPerMegapixelStep
  }
}

extension ImageTask {
  /// The engine's `IMAGE_STEPS`.
  public func steps(_ speed: ImageSpeed) -> Int { speed == .fast ? 20 : 40 }
}

/// What the host has for the Images page.
public struct ImagesState: Sendable, Equatable {
  public var isEngineRunning: Bool
  /// The computer can run the models at all.
  public var isSupported: Bool
  public var minMemoryGb: Int
  public var memoryGb: Int
  public var create: ImageModel
  public var edit: ImageModel
  public var parts: [ImagePart]
  /// Newest first.
  public var images: [ImageRecord]
  /// The first one draws, the others wait.
  public var jobs: [ImageJob]
  public var failures: [ImageFailure]
  var timings: [ImageTask: [ImageSpeed: ImageTiming]]

  init(_ json: JSON) {
    isEngineRunning = json.engineRunning.bool ?? false
    isSupported = json.supported.bool ?? false
    minMemoryGb = json.minMemoryGb.int ?? 0
    memoryGb = json.memoryGb.int ?? 0
    create = ImageModel(json.models.create)
    edit = ImageModel(json.models.edit)
    parts = json.parts.array.compactMap(ImagePart.init)
    images = Self.images(json.images)
    jobs = json.jobs.array.compactMap(ImageJob.init)
    failures = json.failures.array.compactMap(ImageFailure.init)
    timings = Self.timings(json.timings)
  }

  static func images(_ json: JSON) -> [ImageRecord] { json.array.compactMap(ImageRecord.init) }

  static func timings(_ json: JSON) -> [ImageTask: [ImageSpeed: ImageTiming]] {
    Dictionary(
      uniqueKeysWithValues: ImageTask.allCases.map { task in
        let row = json[task.rawValue]
        let known = ImageSpeed.allCases.compactMap { speed in ImageTiming(row[speed.rawValue]).map { (speed, $0) } }
        return (task, Dictionary(uniqueKeysWithValues: known))
      })
  }

  public func model(_ task: ImageTask) -> ImageModel { task == .create ? create : edit }
  public func image(_ id: String?) -> ImageRecord? { images.first { $0.id == id } }
  public func job(_ id: String?) -> ImageJob? { jobs.first { $0.id == id } }
  public func timing(_ task: ImageTask, _ speed: ImageSpeed) -> ImageTiming? { timings[task]?[speed] }

  /// Distinct license notices across this host's image models, in order.
  public var licenses: [ImageModelLicense] {
    var seen: Set<String> = []
    return [create.license, edit.license].compactMap { $0 }.filter { seen.insert($0.urlString).inserted }
  }

  /// The pictures of a family, oldest first.
  public func versions(_ familyId: String) -> [ImageRecord] {
    images.filter { $0.familyId == familyId }.sorted { $0.createdAt < $1.createdAt }
  }

  /// Nothing was drawn here and no model can draw: the page offers the download.
  public var needsSetup: Bool {
    !create.isReady && !edit.isReady && jobs.isEmpty && failures.isEmpty && images.allSatisfy { $0.kind == .given }
  }

  /// Required parts that core picture models need to draw.
  public var requiredParts: [ImagePart] { parts.filter { !$0.optional } }
  /// Optional parts (such as prompt rewriters) downloaded separately.
  public var optionalParts: [ImagePart] { parts.filter(\.optional) }

  /// Whether `part`'s folder can be deleted without removing another part's files (including incomplete parts).
  public func canDeletePart(_ part: ImagePart) -> Bool {
    guard part.isPresent, part.isDeletable, let folder = part.folder else { return false }
    return !parts.contains { $0.isPresent && $0.slug != part.slug && $0.folder == folder }
  }

  /// The required parts that each model brings, in the order of `tasks`. A shared part counts for the first one alone.
  public func parts(of tasks: [ImageTask]) -> [(task: ImageTask, parts: [ImagePart])] {
    var taken: Set<String> = []
    return tasks.map { task in
      (task, requiredParts.filter { $0.tasks.contains(task) && taken.insert($0.slug).inserted })
    }
  }
}

/// A shape of a picture. Every side is a multiple of 32, which the engine asks for.
public struct ImageShape: Sendable, Hashable, Identifiable {
  public let ratio: ImageSize
  public let standard: ImageSize
  public let large: ImageSize
  public var id: String { "\(ratio.width):\(ratio.height)" }

  public func size(isLarge: Bool) -> ImageSize { isLarge ? large : standard }

  private init(_ ratio: ImageSize, _ standard: ImageSize, _ large: ImageSize) {
    (self.ratio, self.standard, self.large) = (ratio, standard, large)
  }

  /// The desktop's `IMAGE_SHAPES` (`packages/dashboard/ui/src/lib/images/shapes.ts`). Change both together.
  public static let all = [
    ImageShape(ImageSize(1, 1), ImageSize(1024, 1024), ImageSize(2048, 2048)),
    ImageShape(ImageSize(16, 9), ImageSize(1344, 768), ImageSize(2752, 1536)),
    ImageShape(ImageSize(9, 16), ImageSize(768, 1344), ImageSize(1536, 2752)),
    ImageShape(ImageSize(4, 3), ImageSize(1152, 864), ImageSize(2400, 1792)),
    ImageShape(ImageSize(3, 4), ImageSize(864, 1152), ImageSize(1792, 2400)),
    ImageShape(ImageSize(3, 2), ImageSize(1248, 832), ImageSize(2528, 1696)),
    ImageShape(ImageSize(2, 3), ImageSize(832, 1248), ImageSize(1696, 2528)),
  ]
  public static let square = all[0]
}
