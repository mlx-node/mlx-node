#if DEBUG
  import PortatoKit
  import UIKit

  /// One scripted conversation as the host keeps it.
  nonisolated struct DemoThread {
    var id: String
    var isWork: Bool
    var title: String
    var mode = "ask"
    var model = "Qwen3.8-27B-Q8"
    var thinking = "high"
    var entries: [JSON] = []
    var interactions: [JSON] = []
    var marks: [JSON] = []
    var queue: [JSON] = []
    var isBusy = false
    var isHot = false
    var neverRules = 0
    var fork: JSON = nil
    var live: JSON = [:]
    var runs: [JSON] = []
    var commands: JSON = nil
    var lastEnd: JSON = nil
    var mail: [String: JSON] = [:]
    var seq = 1

    init(id: String, isWork: Bool, title: String) {
      self.id = id
      self.isWork = isWork
      self.title = title
    }

    var conversation: JSON {
      [
        "id": .string(id), "mode": isWork ? "work" : "chat", "title": .string(title),
        "cwd": isWork ? "/Users/mia/Code/garden-app" : nil, "modelId": .string(model),
        "createdAt": DemoData.time(900), "updatedAt": DemoData.time(20), "permissionMode": .string(mode),
        "thinking": .string(thinking), "userHooks": true, "turns": 2, "hot": .bool(isHot),
        "neverRules": .number(Double(neverRules)), "forkOf": fork,
      ]
    }

    var sync: JSON {
      [
        "type": "sync", "seq": .number(Double(seq)), "conversation": conversation, "entries": .array(entries),
        "turns": [],
        "turn": isBusy ? ["turnId": "t", "phase": "running", "startedAt": DemoData.time(12)] : nil,
        "interactions": .array(interactions), "permissionMarks": .array(marks), "notices": [], "runs": .array(runs),
        "live": live, "commands": commands, "lastEnd": lastEnd, "contextUsed": 96_400,
        "queue": ["items": .array(queue), "count": .number(Double(queue.count))],
      ]
    }
  }

  nonisolated enum DemoData {
    static func time(_ secondsAgo: Double) -> JSON {
      .number(((Date.now.timeIntervalSince1970 - secondsAgo) * 1_000).rounded())
    }

    static func entry(_ kind: String, _ ago: Double, end: Double? = nil, _ fields: [String: JSON]) -> JSON {
      var all = fields
      all["kind"] = .string(kind)
      all["ts"] = time(ago)
      if let end { all["endTs"] = time(end) }
      return .object(all)
    }

    static func parse(_ text: String) -> JSON {
      do { return try JSON(text: text) } catch { fatalError("The demo JSON does not parse: \(text.prefix(80))") }
    }

    // MARK: Host

    static let models = parse(
      #"""
      [{"id":"DaisyRose-27B-Q4_K_XL","base":"DaisyRose-27B","variant":"Q4_K_XL","contextTokens":262144,
        "sizeBytes":17609365914,"images":false,"thinking":{"levels":[]}},
       {"id":"Qwen4-35B-A3B-UD-Q4_K_M","base":"Qwen4-35B-A3B","variant":"UD-Q4_K_M","contextTokens":1048576,
        "sizeBytes":46170898432,"images":true,"thinking":{"levels":["none","low","medium","high"],"default":"medium"},
        "recommended":true,"recommendedOrder":0,"description":"35B MoE (3B active) with vision, 1M context"},
       {"id":"Qwen4-35B-A3B-UD-Q4_K_XL","base":"Qwen4-35B-A3B","variant":"UD-Q4_K_XL","contextTokens":1048576,
        "sizeBytes":47459926016,"images":true,"thinking":{"levels":["none","low","medium","high"],"default":"medium"},
        "recommended":true,"recommendedOrder":0},
       {"id":"Qwen4-35B-A3B-UD-Q6_K","base":"Qwen4-35B-A3B","variant":"UD-Q6_K","contextTokens":1048576,
        "sizeBytes":51969916928,"images":true,"thinking":{"levels":["none","low","medium","high"],"default":"medium"},
        "recommended":true,"recommendedOrder":0,"recommendedBuild":true},
       {"id":"Inkling-2-Mini-UD-Q4_K_M","base":"Inkling-2-Mini","variant":"UD-Q4_K_M","contextTokens":1048576,
        "sizeBytes":17717986918,"images":true,"thinking":{"levels":[]},"recommended":true,"recommendedOrder":1},
       {"id":"inkling-2-mini","base":"Inkling-2-Mini","variant":"NVFP4","contextTokens":1048576,
        "sizeBytes":20200000000,"images":true,"thinking":{"levels":[]},"recommended":true,"recommendedOrder":1,
        "recommendedBuild":true},
       {"id":"Qwen3.8-27B-Q8","base":"Qwen3.8-27B","variant":"Q8","contextTokens":262144,"sizeBytes":30923764531,
        "images":true,"thinking":{"levels":["none","low","medium","high"],"default":"medium"},"recommended":true,
        "recommendedOrder":2},
       {"id":"Qwen3.8-27B-UD-Q4_K_XL","base":"Qwen3.8-27B","variant":"UD-Q4_K_XL","contextTokens":262144,
        "sizeBytes":18609365914,"images":true,"thinking":{"levels":["none","low","medium","high"],"default":"medium"},
        "recommended":true,"recommendedOrder":2,"recommendedBuild":true},
       {"id":"Hy4-flash-Q4_K_M","base":"Hy4-flash","variant":"Q4_K_M","contextTokens":262144,
        "sizeBytes":169400000000,"images":true,"thinking":{"levels":[]},"recommended":true,"recommendedOrder":4,
        "recommendedBuild":true},
       {"id":"Gemma-4-12B-FP4","base":"Gemma-4-12B","variant":"FP4","contextTokens":131072,"sizeBytes":8375186227,
        "images":true,"thinking":{"levels":[]}},
       {"id":"LFM2.5-8B-Q8","base":"LFM2.5-8B","variant":"Q8","contextTokens":131072,"sizeBytes":9126805504,
        "images":false,"thinking":{"levels":["none","max"],"default":"max"}}]
      """#)

    static func host(isEngineOn: Bool, busy: [String]) -> JSON {
      let active: [JSON] = [
        ["conversationId": "work-approval", "mode": "work", "busy": true, "waiting": true, "asks": 1],
        ["conversationId": "work-rows", "mode": "work", "busy": true, "waiting": false, "asks": 0],
        ["conversationId": "chat-table", "mode": "chat", "busy": true, "waiting": false, "asks": 0],
      ]
      return [
        "type": "state",
        "state": [
          "inference": isEngineOn ? "ready" : "stopped", "loading": [],
          "resident": isEngineOn ? [["modelId": "Qwen3.8-27B-Q8", "sizeBytes": 30_923_764_531]] : [],
          "requests": [
            ["session": "work-reading", "phase": "prefill", "prefillDone": 12_400, "prefillTotal": 48_000]
          ],
          "models": models, "defaultModelId": "Qwen3.8-27B-Q8", "agent": ["binary": "ok"],
          "active": .array(active), "unlisted": [], "permissionDefault": "ask", "scratchRoot": "/Users/mia/Portato",
          "tempRoot": "/tmp", "tempTop": "/private/tmp", "gmail": gmail, "providers": providers,
        ],
      ]
    }

    static func list(work: Bool) -> JSON {
      let rows: [(String, String, Double, String?)] =
        work
        ? [
          ("work-approval", "Fix the watering reminder", 40, "garden-app"),
          ("work-rows", "Move the settings to one file", 260, "garden-app"),
          ("work-plan", "Plan the photo import", 7_400, "garden-app"),
          ("work-question", "Rename photos by date", 90_000, nil),
          ("work-mcp", "Update the release notes for the next version of the website", 200_000, "website"),
          ("work-web", "Why does the build fail on Linux?", 900_000, "mlx-node"),
        ]
        : [
          ("chat-table", "Compare three small cameras", 25, nil),
          ("chat-stream", "How does a heat pump work?", 1_900, nil),
          ("chat-photo", "What plant is this?", 12_000, nil),
          ("chat-mail", "Answer the landlord", 14_000, nil),
          ("chat-a", "", 93_000, nil),
          ("chat-b", "A week of easy dinners", 260_000, nil),
          ("chat-c", "Explain compound interest", 2_500_000, nil),
        ]
      return .array(
        rows.map { id, title, ago, folder in
          [
            "id": .string(id), "mode": work ? "work" : "chat", "title": .string(title),
            "cwd": folder.map { .string("/Users/mia/Code/\($0)") } ?? "/Users/mia/Portato/one",
            "noFolder": .bool(work && folder == nil),
            "modelId": ago > 100_000 ? "LFM2.5-8B-Q8" : "Qwen3.8-27B-Q8", "createdAt": time(ago),
            "updatedAt": time(ago), "permissionMode": "ask", "turns": 3,
          ]
        })
    }

    static func folders(_ path: String) -> JSON {
      let query = URLComponents(string: path)?.queryItems?.first { $0.name == "path" }?.value
      let home = "/Users/mia"
      let here = query ?? home
      let names = here == home ? ["Code", "Documents", "Downloads", "Pictures"] : ["garden-app", "mlx-node", "website"]
      let entries = here == home || here.hasSuffix("Code") ? names : ["src", "tests"]
      return [
        "path": .string(here), "parent": here == "/" ? nil : .string((here as NSString).deletingLastPathComponent),
        "home": .string(home),
        "entries": .array(
          entries.map {
            [
              "name": .string($0), "path": .string("\(here)/\($0)"), "isDirectory": true,
              "isGitRepo": .bool(here.hasSuffix("Code")),
            ]
          }),
      ]
    }

    static func picture() async -> JSON {
      let data = await MainActor.run { UIImage(named: "Mascot")?.jpegData(compressionQuality: 0.8) } ?? Data()
      return ["pictures": [["data": .string(data.base64EncodedString())]]]
    }

    // MARK: Engine

    private static let engineStart = Date.now

    private static func lanes(_ second: Int) -> (decode: Double, prefill: Double, waiting: Double) {
      switch second % 60 {
      case ..<9: (0, 0, 0)
      case ..<15: (0, 1, 0)
      case ..<30: (2, 0, 0)
      case ..<36: (1, 1, 0)
      case ..<52: (1, 1, 1)
      default: (2, 0, 0)
      }
    }

    static func engine(second: Int, isOn: Bool) -> JSON {
      guard isOn else {
        return ["type": "runtime", "snapshot": ["now": time(0), "status": "stopped", "processes": []]]
      }
      let wave = sin(Double(second) / 7) * 14 + sin(Double(second) / 2.3) * 5
      let isIdle = second % 60 < 9
      let output: JSON = isIdle ? nil : .number(72 + wave)
      // The first 100 readings lie before the start of the app.
      let now = JSON.number((engineStart.timeIntervalSince1970 - 100 + Double(second)) * 1_000)
      let work = (0..<second).map(lanes).reduce(into: (decode: 0.0, prefill: 0.0, waiting: 0.0)) { sum, lanes in
        sum.decode += lanes.decode
        sum.prefill += lanes.prefill
        sum.waiting += lanes.waiting
      }
      let process: JSON = [
        "pid": 4_021, "ts": now,
        "work": [
          "ms": [
            "decode": .number(work.decode * 1_000), "prefill": .number(work.prefill * 1_000),
            "waiting": .number(work.waiting * 1_000), "prepare": .number(work.prefill * 150), "running": 0,
            "loading": 0,
          ],
        ],
        "status": "running", "startedAt": time(9_300), "version": "0.0.34", "gpuName": "Apple M5 Max",
        "mem": [
          "active": .number(38.2e9 + wave * 1e7), "peak": 52.9e9, "cache": 6.1e9, "wiredLimit": 103.1e9, "rss": 47.6e9,
        ],
        "rates": ["outputTps": output, "prefillTps": isIdle ? nil : 1_840.0], "loading": [],
        "counters": ["ok": 214, "error": 2, "outputTokens": .number(186_402 + Double(second) * 70)],
        "models": [
          ["name": "Qwen3.8-27B-Q8", "ctxWindow": 262_144, "inFlight": 3, "queued": 1, "maxConcurrent": 4],
          ["name": "LFM2.5-8B-Q8", "ctxWindow": 131_072, "inFlight": 0, "queued": 0, "maxConcurrent": 4],
        ],
        "turns": [
          [
            "traceId": "a", "modelId": "Qwen3.8-27B-Q8", "phase": "decode", "startedAt": time(20),
            "promptTokens": 8_412, "generatedTokens": .number(Double(400 + second * 70)),
            "decodeElapsedMs": .number(Double(6_000 + second * 1_000)),
          ],
          [
            "traceId": "b", "modelId": "Qwen3.8-27B-Q8", "phase": "prefill", "startedAt": time(4),
            "promptTokens": 48_000, "prefillDone": .number(Double(min(48_000, 2_000 + second * 400))),
            "prefillTotal": 48_000,
          ],
          ["traceId": "c", "modelId": "Qwen3.8-27B-Q8", "phase": "queued", "startedAt": time(2), "promptTokens": 912],
        ],
      ]
      return ["type": "runtime", "snapshot": ["now": now, "status": "running", "processes": [process]]]
    }
  }
#endif
