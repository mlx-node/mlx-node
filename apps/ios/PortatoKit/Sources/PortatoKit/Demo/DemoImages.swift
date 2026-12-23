import Foundation

/// The Images page of the demo host, in the shapes of the dashboard's routes.
struct DemoImages: Sendable {
  enum Start: String, Sendable { case gallery, empty, setup, unsupported, failing, old }

  struct Picture: Sendable {
    var record: [String: JSON]
    var light: DemoPainter.Light
    var shape: Int
    /// A picture that the person gave.
    var given: Data?
    var id: String { record["id"]?.string ?? "" }
    var size: ImageSize { ImageSize(.object(record)) }
  }

  let start: Start
  var pictures: [Picture] = []
  /// The first one draws.
  var jobs: [[String: JSON]] = []
  var failures: [JSON] = []
  var loaded: String?

  init(_ start: Start) {
    self.start = start
    guard start == .gallery || start == .failing else { return }
    let hour = 3_600.0
    add("Paper-cut hills at sunrise, soft shadows between the layers", .sunrise, 3, ImageSize(1248, 832), 0.6 * hour)
    add("Make it night, with a full moon", .night, 3, ImageSize(1248, 832), 0.4 * hour, parent: pictures[0])
    add("A calm paper sea under a low sun", .sea, 8, ImageSize(1024, 1024), 1.5 * hour)
    add("Dunes of orange paper in the evening", .desert, 5, ImageSize(864, 1152), 25 * hour)
    add("Forest hills in fog, layers of green card", .forest, 12, ImageSize(1344, 768), 27 * hour)
  }

  private mutating func add(
    _ prompt: String, _ light: DemoPainter.Light, _ shape: Int, _ size: ImageSize, _ ago: Double,
    parent: Picture? = nil
  ) {
    let id = "demo-picture-\(pictures.count)", task = parent == nil ? ImageTask.create : .edit
    let record: [String: JSON] = [
      "id": .string(id), "familyId": parent?.record["familyId"] ?? .string(id),
      "parentId": parent?.record["id"] ?? .null, "kind": .string(task.rawValue), "prompt": .string(prompt),
      "width": .number(Double(size.width)), "height": .number(Double(size.height)),
      "seed": .number(Double(41_873 + shape * 977)), "steps": 40, "speed": "fine", "model": Self.name(task),
      "sourceIds": .array(parent.map { [.string($0.id)] } ?? []), "createdAt": DemoData.time(ago),
      "elapsedMs": task == .create ? 5_700 : 13_100,
    ]
    pictures.append(Picture(record: record, light: light, shape: shape))
  }

  static func name(_ task: ImageTask) -> JSON { "Qwen-Image-2.1" }

  private var images: JSON {
    .array(
      pictures.map(\.record).sorted { ($0["createdAt"]?.double ?? 0) > ($1["createdAt"]?.double ?? 0) }
        .map(JSON.object))
  }

  func event(images withImages: Bool) -> JSON {
    var event: [String: JSON] = ["jobs": .array(jobs.map(JSON.object)), "failures": .array(failures)]
    if withImages { (event["images"], event["timings"]) = (images, Self.timings) }
    return .object(event)
  }

  func state(isEngineOn: Bool) -> JSON {
    let isHere = start != .setup
    func model(_ task: ImageTask) -> JSON {
      [
        "task": .string(task.rawValue), "name": Self.name(task), "ready": .bool(isHere),
        "loaded": .bool(loaded != nil), "promptRewriterReady": false, "missing": [],
      ]
    }
    func part(
      _ slug: String, _ label: JSON, _ gigabytes: Double, _ tasks: JSON, optional: Bool = false, present: Bool? = nil
    ) -> JSON {
      let isPresent = present ?? isHere
      return [
        "slug": .string(slug), "label": label, "sizeBytes": .number(gigabytes * 1_073_741_824), "tasks": tasks,
        "present": .bool(isPresent), "folder": isPresent ? .string(slug) : .null, "optional": .bool(optional),
      ]
    }
    let state: [String: JSON] = [
      "engineRunning": .bool(isEngineOn), "supported": .bool(start != .unsupported), "minMemoryGb": 16,
      "memoryGb": start == .unsupported ? 8 : 128, "models": ["create": model(.create), "edit": model(.edit)],
      "parts": [
        part("qwen-image-2.1-gguf", "Qwen-Image-2.1", 7.1, ["create", "edit"]),
        part("qwen3-vl-8b-instruct-gguf", "Text encoder", 5.9, ["create", "edit"]),
        part("qwen-image-2.1", "Picture decoder and tokenizer", 1.3, ["create", "edit"]),
        part(
          "qwen-image-2.1-pe-t2i-gguf-q8_0", "Prompt rewriter (Create)", 8.9, ["create"],
          optional: true, present: false),
        part(
          "qwen-image-2.1-pe-i2i-gguf-q8_0", "Prompt rewriter (Edit)", 9.7, ["edit"],
          optional: true, present: false),
      ],
    ]
    return .object(state.merging(event(images: true).object ?? [:]) { $1 })
  }

  private static let timings: JSON = [
    "create": [
      "fast": ["fixedMs": 900, "msPerMegapixelStep": 1_150], "fine": ["fixedMs": 900, "msPerMegapixelStep": 2_300],
    ],
    "edit": [
      "fast": ["fixedMs": 1_400, "msPerMegapixelStep": 2_800], "fine": ["fixedMs": 1_400, "msPerMegapixelStep": 5_600],
    ],
  ]

  func picture(_ id: String) -> Picture? { pictures.first { $0.id == id } }
}

extension DemoChannel {
  func images(_ method: String, _ route: [String], _ body: JSON) throws(RemoteError) -> JSON {
    guard shelf.start != .old, route.count > 2 else { throw Self.refuse("No such route.", status: 404) }
    switch (method, route[2], route.count) {
    case ("GET", "state", 3): return shelf.state(isEngineOn: isEngineOn)
    case ("POST", "run", 3): return ["jobId": .string(try line(body))]
    case ("POST", "unload", 3):
      shelf.loaded = nil
      return ["unloaded": []]
    case ("POST", "delete-folders", 3):
      guard shelf.jobs.isEmpty else {
        throw Self.refuse("A picture is running. Stop it before deleting models.", status: 409)
      }
      shelf.loaded = nil
      let folders = body.folders.array.compactMap(\.string)
      return ["deleted": .array(folders.map(JSON.string))]
    case ("POST", "jobs", 5):
      guard let index = shelf.jobs.firstIndex(where: { $0["id"]?.string == route[3] }) else {
        throw Self.refuse("This picture is not in the line any more.", status: 404)
      }
      shelf.jobs.remove(at: index)
      if index == 0 { painting?.cancel() }
      sendImages()
      if index == 0 { paint() }
    case (_, "failures", _):
      guard let failure = shelf.failures.first(where: { $0.id.string == route[3] }) else {
        throw Self.refuse("This failed picture is not in the list any more.", status: 404)
      }
      let job = failure.job
      let again: JSON = [
        "prompt": job.prompt, "speed": job.speed, "size": ["width": job.width, "height": job.height],
        "sources": .array(job.sourceIds.array.map { ["imageId": $0] }),
      ]
      let id = method == "DELETE" ? nil : try line(again)
      shelf.failures.removeAll { $0 == failure }
      sendImages()
      return id.map { ["jobId": .string($0)] } ?? [:]
    case ("GET", _, 4):
      guard let picture = shelf.picture(route[2]) else { throw Self.refuse("This picture is gone.", status: 404) }
      let data = picture.given ?? DemoPainter.draw(picture.light, shape: picture.shape, size: picture.size)
      return ["mimeType": "image/jpeg", "dataBase64": .string(data.base64EncodedString())]
    case ("DELETE", "families", 4):
      shelf.pictures.removeAll { $0.record["familyId"]?.string == route[3] }
      sendImages(withImages: true)
    case ("DELETE", _, 3):
      shelf.pictures.removeAll { $0.id == route[2] }
      sendImages(withImages: true)
    default: throw Self.refuse()
    }
    return [:]
  }

  func sendImages(withImages: Bool = false) { send(.images, shelf.event(images: withImages)) }

  private func line(_ body: JSON) throws(RemoteError) -> String {
    guard isEngineOn else { throw Self.refuse("The engine is off. Start it first.") }
    guard shelf.jobs.count < ImagesStore.maxJobs else {
      throw Self.refuse("4 pictures already wait. Try again when one is done.")
    }
    let varied = body.variationOf.string.flatMap(shelf.picture)
    var sources = varied?.record["sourceIds"]?.array.compactMap(\.string) ?? []
    for source in varied == nil ? body.sources.array : [] {
      if let id = source.imageId.string { sources.append(id) } else { sources.append(keep(source)) }
    }
    let first = varied ?? sources.first.flatMap(shelf.picture), last = varied ?? sources.last.flatMap(shelf.picture)
    let task = sources.isEmpty ? ImageTask.create : .edit
    let speed = body.speed.string.flatMap(ImageSpeed.init) ?? .fine
    let fallbackSide = body.targetResolution.int ?? 1_024
    let size = body.size.isNull ? last?.size ?? ImageSize(fallbackSide, fallbackSide) : ImageSize(body.size)
    let id = UUID().uuidString.lowercased()
    shelf.jobs.append([
      "id": .string(id), "task": .string(task.rawValue), "kind": varied == nil ? .string(task.rawValue) : "variation",
      "status": "waiting", "prompt": varied?.record["prompt"] ?? body.prompt, "speed": .string(speed.rawValue),
      "seed": body.seed.isNull ? .number(Double(Int.random(in: 0..<4_294_967_296))) : body.seed,
      "width": .number(Double(size.width)), "height": .number(Double(size.height)),
      "autoSize": .bool(body.autoSize.bool ?? false),
      "sourceIds": .array(sources.map(JSON.string)), "parentId": first.map { .string($0.id) } ?? .null,
      "familyId": first?.record["familyId"] ?? .null, "step": 0, "totalSteps": .number(Double(task.steps(speed))),
      "estimateMs": 5_600,
    ])
    sendImages(withImages: !sources.isEmpty)
    if shelf.jobs.count == 1 { paint() }
    return id
  }

  /// Keeps a picture of the person in memory.
  private func keep(_ source: JSON) -> String {
    let id = UUID().uuidString.lowercased()
    let record: [String: JSON] = [
      "id": .string(id), "familyId": .string(id), "kind": "import", "prompt": "", "width": 1_024, "height": 1_024,
      "sourceIds": [], "createdAt": DemoData.time(0),
    ]
    let data = source.dataBase64.string.flatMap { Data(base64Encoded: $0) }
    shelf.pictures.append(.init(record: record, light: .sunrise, shape: 0, given: data ?? Data()))
    return id
  }

  private func paint() { painting = Task { await self.paintFirst() } }

  private func paintFirst() async {
    guard let id = shelf.jobs.first?["id"]?.string, let task = shelf.jobs.first?["task"]?.string else { return }
    func set(_ fields: [String: JSON]) -> Bool {
      guard !Task.isCancelled, shelf.jobs.first?["id"]?.string == id else { return false }
      shelf.jobs[0].merge(fields) { $1 }
      sendImages()
      return true
    }
    if shelf.loaded == nil {
      guard set(["status": "loading"]) else { return }
      await wait(1.8)
      shelf.loaded = task
    }
    guard set(["status": "drawing"]), let job = shelf.jobs.first else { return }
    let size = ImageSize(.object(job)), steps = job["totalSteps"]?.int ?? 40
    let parent = job["parentId"]?.string.flatMap(shelf.picture), number = shelf.pictures.count
    let light = DemoPainter.Light(rawValue: ((parent?.light.rawValue ?? number) + 1) % 5) ?? .sea
    let shape = parent?.given == nil ? parent?.shape ?? number * 7 : number * 7
    let pause = steps > 20 ? 0.1 : 0.25
    for step in 1...steps {
      await wait(pause)
      let side = max(20, 220 * step / steps)
      let preview = DemoPainter.draw(light, shape: shape, size: size, side: side).base64EncodedString()
      let isLast = step == steps
      guard
        set([
          "step": .number(Double(step)), "status": isLast ? "finishing" : "drawing",
          "preview": ["dataUrl": .string("data:image/jpeg;base64," + preview)],
        ])
      else { return }
    }
    await wait(0.6)
    guard !Task.isCancelled, shelf.jobs.first?["id"]?.string == id else { return }
    var done = shelf.jobs.removeFirst()
    if shelf.start == .failing {
      done["preview"] = nil
      shelf.failures.insert(
        ["id": .string(UUID().uuidString), "job": .object(done), "code": "out_of_memory", "message": "Not enough memory"],
        at: 0)
    } else {
      done["familyId"] = done["familyId"]?.string.map(JSON.string) ?? .string(id)
      done["createdAt"] = DemoData.time(0)
      done["elapsedMs"] = .number(Double(steps) * pause * 1_000 + 600)
      done["steps"] = .number(Double(steps))
      done["model"] = DemoImages.name(task == "edit" ? .edit : .create)
      for key in ["preview", "status", "step", "totalSteps"] { done[key] = nil }
      shelf.pictures.append(.init(record: done, light: light, shape: shape))
    }
    sendImages(withImages: true)
    paint()
  }
}
