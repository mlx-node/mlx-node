import Foundation

/// The readings of an engine that is not there. The same minute of work comes again and again. Each phase starts at a
/// multiple of four seconds, so that ``seconds(from:)`` can skip readings.
struct DemoEngine: Sendable {
  /// The seconds of the minute in which one answer waits, reads its prompt and writes.
  private struct Turn {
    var id: String
    var model = DemoData.defaultModel
    var prompt: Int
    var queued: Range<Int> = 0..<0
    var prefill: Range<Int>
    var decode: Range<Int>

    func phase(_ second: Int) -> String? {
      queued ~= second ? "queued" : prefill ~= second ? "prefill" : decode ~= second ? "decode" : nil
    }
    var start: Int { queued.isEmpty ? prefill.lowerBound : queued.lowerBound }
  }

  private static let turns = [
    Turn(id: "a", prompt: 8_412, prefill: 4..<8, decode: 8..<44),
    Turn(id: "b", prompt: 24_000, prefill: 16..<28, decode: 28..<56),
    Turn(id: "c", model: "LFM2.5-8B-Q8", prompt: 912, queued: 28..<32, prefill: 32..<36, decode: 36..<52),
  ]
  private static let speeds = [0, 58.0, 94, 117]
  private static let names = [DemoData.defaultModel, "LFM2.5-8B-Q8"]

  /// A new process has a new one.
  var pid = 4_021
  var startedAt = Date.now - 9_320

  static func stopped(_ status: String = "stopped") -> JSON {
    ["type": "runtime", "snapshot": ["now": DemoData.time(0), "status": .string(status), "processes": []]]
  }

  private static func count(_ phase: String, _ second: Int) -> Int { turns.count { $0.phase(second) == phase } }

  /// Milliseconds that all lanes spent in `phase` up to `second`.
  private static func work(_ phase: String, _ second: Int) -> Double {
    let sum = { (seconds: Range<Int>) in seconds.reduce(0) { $0 + count(phase, $1) } }
    return Double(second / 60 * sum(0..<60) + sum(0..<second % 60)) * 1_000
  }

  /// The seconds since the start that have a reading, after the ones before `next`. Old ones are four seconds apart:
  /// the app draws its chart for each reading.
  func seconds(from next: Int) -> [Int] {
    let last = Int(Date.now.timeIntervalSince(startedAt)), first = max(next, last - 100)
    let isOld = last - first > 4
    return Array(stride(from: isOld ? (first + 3) / 4 * 4 : first, through: last, by: isOld ? 4 : 1))
  }

  func reading(_ total: Int) -> JSON {
    let second = total % 60
    let wave = sin(Double(total) / 7) * 5 + sin(Double(total) / 2.3) * 2
    func at(_ seconds: Int) -> JSON {
      .number(((startedAt.timeIntervalSince1970 + Double(seconds)) * 1_000).rounded())
    }
    func work(_ phase: String) -> JSON { .number(Self.work(phase, total)) }
    let decoding = Self.count("decode", second), now = at(total)
    let process: JSON = [
      "pid": .number(Double(pid)), "ts": now, "status": "running", "startedAt": at(0), "version": "0.0.34",
      "gpuName": "Apple M5 Max",
      "work": [
        "ms": ["decode": work("decode"), "prefill": work("prefill"), "waiting": work("queued"), "prepare": 0]
      ],
      "mem": [
        "active": .number(38.2e9 + wave * 2e7), "peak": 52.9e9, "cache": 6.1e9, "wiredLimit": 103.1e9, "rss": 47.6e9,
      ],
      "rates": [
        "outputTps": decoding > 0 ? .number(Self.speeds[decoding] + wave) : nil,
        "prefillTps": Self.count("prefill", second) > 0 ? .number(1_840 + wave * 9) : nil,
      ],
      "loading": [],
      "counters": [
        "ok": .number(Double(total / 60 * Self.turns.count)), "error": 0,
        "outputTokens": .number((Self.work("decode", total) * 0.045).rounded()),
      ],
      "models": .array(
        Self.names.map { name in
          let own = Self.turns.filter { $0.model == name }.compactMap { $0.phase(second) }
          let queued = own.count { $0 == "queued" }
          return [
            "name": .string(name), "ctxWindow": name == DemoData.defaultModel ? 262_144 : 131_072,
            "inFlight": .number(Double(own.count - queued)), "queued": .number(Double(queued)), "maxConcurrent": 4,
          ]
        }),
      "turns": .array(
        Self.turns.compactMap { turn in
          guard let phase = turn.phase(second) else { return nil }
          let written = max(0, second - turn.decode.lowerBound)
          let read = Double(second - turn.prefill.lowerBound) / Double(turn.prefill.count)
          return [
            // A new id each minute: these are other answers.
            "traceId": .string("\(turn.id)\(total / 60)"), "modelId": .string(turn.model), "phase": .string(phase),
            "startedAt": at(total - second + turn.start), "promptTokens": .number(Double(turn.prompt)),
            "prefillDone": phase == "prefill" ? .number((Double(turn.prompt) * read).rounded()) : nil,
            "prefillTotal": phase == "prefill" ? .number(Double(turn.prompt)) : nil,
            "generatedTokens": phase == "decode" ? .number(Double(written * 45)) : nil,
            "decodeElapsedMs": phase == "decode" ? .number(Double(written) * 1_000) : nil,
          ]
        }),
    ]
    return ["type": "runtime", "snapshot": ["now": now, "status": "running", "processes": [process]]]
  }
}
