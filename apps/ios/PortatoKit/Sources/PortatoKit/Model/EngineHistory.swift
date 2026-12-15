import Foundation

/// The readings of the last two minutes: the speeds, and the lanes by phase. The same math as the desktop app's
/// Engine page (`packages/dashboard/ui/src/lib/engine-view.ts`).
public struct EngineHistory: Sendable, Equatable {
  public struct Point: Sendable, Equatable, Identifiable {
    public var id: Int
    public var at: Date
    /// Tokens per second. Nil is "nothing ran", which is not zero.
    public var output: Double?
    /// Points of one run have no gap between them, so one line joins them.
    public var run: Int
  }

  /// The mean number of lanes in each phase between two writes of the engine.
  public struct Step: Sendable, Equatable, Identifiable {
    public var id: Int
    public var from: Date
    public var to: Date
    public var decode: Double
    public var prefill: Double
    public var other: Double
    public var waiting: Double
    public var total: Double { decode + prefill + other + waiting }
  }

  public static let window: TimeInterval = 120
  static let gap: TimeInterval = 20

  public private(set) var points: [Point] = []
  public private(set) var steps: [Step] = []
  private var last: (pid: Int, at: Date, work: EngineLive.Work)?
  private var nextId = 0

  public init() {}

  public mutating func add(_ live: EngineLive) {
    if let newest = points.last?.at, live.at < newest { self = EngineHistory() }
    nextId += 1
    let previous = points.last
    let isJoined = previous.map { $0.output != nil && live.at.timeIntervalSince($0.at) <= Self.gap } ?? false
    let run = (previous?.run ?? 0) + (isJoined ? 0 : 1)
    points.append(Point(id: nextId, at: live.at, output: live.outputTps, run: run))
    addStep(live)
    let start = live.at.addingTimeInterval(-Self.window)
    points.removeAll { $0.at < start }
    steps.removeAll { $0.to < start }
  }

  private mutating func addStep(_ live: EngineLive) {
    guard let pid = live.pid, let at = live.wroteAt, let work = live.work else {
      last = nil
      return
    }
    defer { last = (pid, at, work) }
    guard let last, last.pid == pid else { return }
    let span = at.timeIntervalSince(last.at)
    guard span > 0, span <= Self.gap, work.isAfter(last.work) else { return }
    let lanes = { (key: KeyPath<EngineLive.Work, Double>) in
      (work[keyPath: key] - last.work[keyPath: key]) / (span * 1_000)
    }
    steps.append(
      Step(
        id: nextId, from: last.at, to: at, decode: lanes(\.decode), prefill: lanes(\.prefill),
        other: lanes(\.prepare) + lanes(\.running) + lanes(\.loading), waiting: lanes(\.waiting)))
  }

  public static func == (a: EngineHistory, b: EngineHistory) -> Bool { a.points == b.points && a.steps == b.steps }
}

extension EngineLive {
  /// The lanes of this moment by phase.
  public struct Lanes: Sendable, Equatable {
    public var decode = 0
    public var prefill = 0
    /// Preparing, or without a phase.
    public var other = 0
    public var waiting = 0
    public var total: Int { decode + prefill + other + waiting }
  }

  public var lanes: Lanes {
    var lanes = Lanes()
    for turn in turns {
      switch turn.phase {
      case "decode": lanes.decode += 1
      case "prefill": lanes.prefill += 1
      case "queued", "slot": lanes.waiting += 1
      default: lanes.other += 1
      }
    }
    lanes.other += max(0, models.reduce(0) { $0 + $1.inFlight } - turns.count)
    return lanes
  }
}
