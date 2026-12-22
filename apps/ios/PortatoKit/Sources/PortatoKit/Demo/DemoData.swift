import Foundation

/// What the demo host starts with.
struct DemoScene: Sendable {
  var threads = DemoData.threads
  var isEngineOn = true
  var isOffline = false
  var images = DemoImages.Start.gallery
  var personal = DemoPersonal.Start.ready
  var gmail: JSON = ["sendsEnded": 0, "accounts": []]
  /// Answers that the engine reads now.
  var requests: JSON = []
  /// The name of a debug screen; empty in the demo that people see.
  var screen = ""
}

extension SavedHost {
  static let demo = SavedHost(
    id: "demo", name: "Demo computer", addresses: [], port: 0, fingerprint: "", identityPublicKeyPem: "",
    deviceKind: "mac", hasRelay: false, pairedAt: .distantPast)
}

/// The facts of the demo host, in the shapes of the dashboard's routes.
enum DemoData {
  static func time(_ date: Date) -> JSON { .number((date.timeIntervalSince1970 * 1_000).rounded()) }
  static func time(_ secondsAgo: Double) -> JSON { time(.now - secondsAgo) }

  static func entry(_ kind: String, _ ago: Double, end: Double? = nil, _ fields: [String: JSON]) -> JSON {
    var all = fields
    all["kind"] = .string(kind)
    all["ts"] = time(ago)
    if let end { all["endTs"] = time(end) }
    return .object(all)
  }

  static func tool(
    _ id: String, _ name: String, _ input: JSON, _ ago: Double, output: String? = nil, status: String = "completed",
    _ more: [String: JSON] = [:]
  ) -> JSON {
    var fields = more
    fields["id"] = .string(id)
    fields["name"] = .string(name)
    fields["title"] = fields["title"] ?? .string(name)
    fields["status"] = .string(status)
    fields["input"] = .string(input.encodedText())
    if let output { fields["output"] = .string(output) }
    return entry("tool", ago, end: status == "completed" || status == "failed" ? ago - 1 : nil, fields)
  }

  static func turn(_ ago: Double = 0) -> JSON { ["turnId": "t", "phase": "running", "startedAt": time(ago)] }

  static func parse(_ text: String) -> JSON { (try? JSON(text: text)) ?? .null }

  // MARK: Models and providers

  static let defaultModel = "Qwen3.8-27B-Q8"

  static let models = parse(
    #"""
    [{"id":"Qwen4-35B-A3B-UD-Q4_K_M","base":"Qwen4-35B-A3B","variant":"UD-Q4_K_M","contextTokens":1048576,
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

  static let providers: JSON = [
    "search": "duckduckgo", "firecrawl": false, "keychain": "ok",
    "providers": [
      ["id": "duckduckgo", "role": "search", "auth": "none", "configured": true],
      ["id": "exa", "role": "search", "auth": "key", "configured": false],
      ["id": "deepseek", "role": "search", "auth": "key", "configured": false],
      ["id": "brave", "role": "search", "auth": "key", "configured": false],
      ["id": "firecrawl", "role": "crawl", "auth": "key", "configured": false],
    ],
  ]

  // MARK: Folders

  static let home = "/Users/mia"
  static let garden = home + "/Code/garden-app"
  static let website = home + "/Code/website"

  private static let folders = [
    home: ["Code", "Documents", "Downloads", "Pictures"], home + "/Code": ["garden-app", "website"],
    garden: ["src", "tests"], website: ["pages"], "/": ["Users"], "/Users": ["mia"],
  ]

  static func listing(of folder: String?) -> JSON {
    let here = folder ?? home
    let parent = (here as NSString).deletingLastPathComponent
    return [
      "path": .string(here), "parent": here == "/" ? .null : .string(parent), "home": .string(home),
      "entries": .array(
        (folders[here] ?? []).map {
          let path = here == "/" ? "/\($0)" : "\(here)/\($0)"
          return [
            "name": .string($0), "path": .string(path), "isDirectory": true, "isGitRepo": .bool(branches[path] != nil),
          ]
        }),
    ]
  }

  static func check(_ folder: String) -> JSON {
    if folder == home || folder == "/" { return ["ok": false, "problem": folder == "/" ? "root" : "home"] }
    return ["ok": true, "path": .string(folder), "name": .string((folder as NSString).lastPathComponent)]
  }

  private static let branches = [
    garden: ["main", "reminders", "photo-import"], website: ["main", "release-notes"],
  ]

  static func git(in folder: String, on branch: String?, busy: Int) -> JSON {
    guard let names = branches[folder] else { return ["kind": "none"] }
    let current = branch ?? names[0]
    return [
      "kind": "repo", "head": ["branch": .string(current)], "total": .number(Double(names.count)),
      "busy": .number(Double(busy)), "changes": 0,
      "branches": .array(names.map { ["name": .string($0), "current": .bool($0 == current)] }),
    ]
  }
}
