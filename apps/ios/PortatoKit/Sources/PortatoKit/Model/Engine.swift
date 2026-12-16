import Foundation

/// One reading of the host's engine.
public struct EngineLive: Sendable, Equatable {
  public enum Status: String, Sendable {
    case running, loading, starting, restarting, failed, untrusted, unresponsive, stopped
  }
  public struct Model: Sendable, Equatable, Identifiable {
    public var name: String
    public var contextWindow: Int
    public var inFlight: Int
    public var queued: Int
    public var maxConcurrent: Int
    public var id: String { name }
  }
  public struct Turn: Sendable, Equatable, Identifiable {
    public var id: String
    public var model: String
    /// `queued`, `slot`, `prepare`, `prefill`, `decode`.
    public var phase: String?
    public var startedAt: Date
    public var promptTokens: Int?
    public var cachedTokens: Int?
    public var prefillDone: Int?
    public var prefillTotal: Int?
    public var generated: Int?
    public var decodeMs: Double?
  }

  /// Milliseconds that all lanes together spent in each phase since the engine started. They only go up.
  public struct Work: Sendable, Equatable {
    public var loading: Double
    public var waiting: Double
    public var prepare: Double
    public var prefill: Double
    public var decode: Double
    public var running: Double

    init?(_ json: JSON) {
      guard let decode = json.decode.double, let prefill = json.prefill.double else { return nil }
      self.decode = decode
      self.prefill = prefill
      loading = json.loading.double ?? 0
      waiting = json.waiting.double ?? 0
      prepare = json.prepare.double ?? 0
      running = json.running.double ?? 0
    }

    func isAfter(_ old: Work) -> Bool {
      loading >= old.loading && waiting >= old.waiting && prepare >= old.prepare && prefill >= old.prefill
        && decode >= old.decode && running >= old.running
    }
  }

  public var status: Status
  public var at: Date
  public var pid: Int?
  /// When the engine wrote these numbers.
  public var wroteAt: Date?
  public var work: Work?
  public var startedAt: Date?
  public var version: String?
  public var gpuName: String?
  public var memoryActive: Double
  public var memoryPeak: Double
  public var memoryCache: Double
  /// The most memory the engine keeps for the GPU; 0 when unknown.
  public var memoryLimit: Double
  /// All memory of the engine's process; 0 when unknown.
  public var memoryProcess: Double
  /// Tokens per second; nil when nothing ran in the window.
  public var outputTps: Double?
  public var prefillTps: Double?
  public var models: [Model]
  public var turns: [Turn]
  public var loading: [HostState.Load]
  public var answersDone: Int
  public var answersFailed: Int
  public var outputTokens: Int
  public var failure: String?

  public init(_ json: JSON) {
    status = json.status.string.flatMap(Status.init) ?? .stopped
    at = json.now.date ?? .now
    let process = json.processes.array.first { $0.status.string == "running" } ?? .null
    pid = process.pid.int
    wroteAt = process.ts.date
    work = Work(process.work.ms)
    startedAt = process.startedAt.date
    version = process.version.string
    gpuName = process.gpuName.string
    memoryActive = process.mem.active.double ?? 0
    memoryPeak = process.mem.peak.double ?? 0
    memoryCache = process.mem.cache.double ?? 0
    memoryLimit = process.mem.wiredLimit.double ?? 0
    memoryProcess = process.mem.rss.double ?? 0
    outputTps = process.rates.outputTps.double
    prefillTps = process.rates.prefillTps.double
    models = process.models.array.map {
      Model(
        name: $0.name.string ?? "", contextWindow: $0.ctxWindow.int ?? 0, inFlight: $0.inFlight.int ?? 0,
        queued: $0.queued.int ?? 0, maxConcurrent: $0.maxConcurrent.int ?? 1)
    }
    turns = process.turns.array.map {
      Turn(
        id: $0.traceId.string ?? UUID().uuidString, model: $0.modelId.string ?? $0.model.string ?? "",
        phase: $0.phase.string, startedAt: $0.startedAt.date ?? .now, promptTokens: $0.promptTokens.int,
        cachedTokens: $0.cachedTokens.int, prefillDone: $0.prefillDone.int, prefillTotal: $0.prefillTotal.int,
        generated: $0.generatedTokens.int, decodeMs: $0.decodeElapsedMs.double)
    }
    loading = process.loading.array.map { load in
      let done = load.stepsDone.double, steps = load.steps.double
      return HostState.Load(
        modelId: load.model.string ?? "", startedAt: load.startedAt.date ?? .now,
        progress: done.flatMap { done in steps.flatMap { $0 > 0 ? min(1, done / $0) : nil } })
    }
    answersDone = process.counters.ok.int ?? 0
    answersFailed = process.counters.error.int ?? 0
    outputTokens = process.counters.outputTokens.int ?? 0
    failure = json.supervisor.failureReason.string
  }
}

public struct FolderListing: Sendable, Equatable {
  public struct Entry: Sendable, Equatable, Identifiable {
    public var name: String
    public var path: String
    public var isGitRepo: Bool
    public var id: String { path }
  }
  public var path: String
  public var parent: String?
  public var home: String
  /// Folders only.
  public var entries: [Entry]

  init(_ json: JSON) {
    path = json.path.string ?? ""
    parent = json.parent.string
    home = json.home.string ?? ""
    entries = json.entries.array.compactMap { entry in
      guard entry.isDirectory.bool == true, let path = entry.path.string else { return nil }
      return Entry(name: entry.name.string ?? "", path: path, isGitRepo: entry.isGitRepo.bool ?? false)
    }
  }
}
