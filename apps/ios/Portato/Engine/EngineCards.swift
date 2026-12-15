import PortatoKit
import SwiftUI

/// What the engine does now, its two speeds, and the charts of the last two minutes.
struct SpeedCard: View {
  let engine: EngineLive
  let history: EngineHistory
  @Environment(\.dynamicTypeSize) private var size

  var body: some View {
    let lanes = engine.lanes
    VStack(alignment: .leading, spacing: 16) {
      FlowLayout(spacing: 8) {
        state(lanes)
        if lanes.total > 0 {
          Text(words(lanes)).font(.ui(.footnote)).foregroundStyle(Theme.secondary).monospacedDigit()
        }
      }
      let layout = size.isAccessibilitySize
        ? AnyLayout(VStackLayout(alignment: .leading, spacing: 12)) : AnyLayout(HStackLayout(spacing: 12))
      layout {
        reading("Output rate", engine.outputTps, isOn: lanes.decode > 0)
        reading("Prefill speed", engine.prefillTps, isOn: lanes.prefill > 0)
      }
      EngineCharts(history: history)
    }
    .padding(16)
    .card()
  }

  private func state(_ lanes: EngineLive.Lanes) -> StateBadge {
    let both = AnyShapeStyle(
      LinearGradient(
        stops: [.init(color: Theme.prefill, location: 0.5), .init(color: Theme.decode, location: 0.5)],
        startPoint: .leading, endPoint: .trailing))
    if lanes.decode > 0, lanes.prefill > 0 {
      return StateBadge(text: "Prefill + decode", tone: .info, dot: both, isLive: true)
    }
    if lanes.decode > 0 {
      return StateBadge(text: "Decode", tone: .info, dot: AnyShapeStyle(Theme.decode), isLive: true)
    }
    if lanes.prefill > 0 {
      return StateBadge(text: "Prefill", tone: .info, dot: AnyShapeStyle(Theme.prefill), isLive: true)
    }
    if lanes.other > 0 {
      return StateBadge(text: "Working", tone: .info, dot: AnyShapeStyle(Theme.otherWork), isLive: true)
    }
    if lanes.waiting > 0 { return StateBadge(text: "Waiting", dot: AnyShapeStyle(Theme.waiting), isOutlined: true) }
    if !engine.loading.isEmpty {
      return StateBadge(text: "Loading", tone: .info, dot: AnyShapeStyle(Theme.otherWork), isLive: true)
    }
    return engine.models.contains { $0.queued > 0 }
      ? StateBadge(text: "Queued", dot: AnyShapeStyle(Theme.waiting), isOutlined: true) : StateBadge(text: "Idle")
  }

  private func words(_ lanes: EngineLive.Lanes) -> String {
    guard lanes.total > 1 else { return "1 lane" }
    let parts = [(lanes.decode, "decode"), (lanes.prefill, "prefill"), (lanes.other, "other"), (lanes.waiting, "waiting")]
    return (["\(lanes.total) lanes"] + parts.filter { $0.0 > 0 }.map { "\($0.0) \($0.1)" }).joined(separator: " · ")
  }

  /// A speed is gray when no lane is in its phase now: it is the mean of the last seconds.
  private func reading(_ label: String, _ value: Double?, isOn: Bool) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(label).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      HStack(alignment: .firstTextBaseline, spacing: 5) {
        Text(value.map(Formats.rate) ?? "—").font(.display(.title, .regular)).displayTracking(28)
          .monospacedDigit().lineLimit(1).minimumScaleFactor(0.7)
          .foregroundStyle(value != nil && isOn ? Theme.foreground : Theme.tertiary)
          .contentTransition(.numericText(value: value ?? 0))
        if value != nil { Text("tok/s").font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
      }
      .motion(Motion.smooth, value: value)
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(label)
    .accessibilityValue(value.map { "\(Formats.rate($0)) tokens per second" } ?? "Nothing runs")
  }
}

struct MemoryCard: View {
  let engine: EngineLive

  private var used: Double { engine.memoryActive + engine.memoryCache }
  private var scale: Double { max(engine.memoryLimit, engine.memoryPeak, used, 1) }

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      HStack(alignment: .firstTextBaseline) {
        CardHeading(title: "Memory")
        Spacer()
        Text("Total").foregroundStyle(Theme.secondary)
        Text(Formats.bytes(used)).monospacedDigit().contentTransition(.numericText())
      }
      .font(.ui(.footnote))
      bar
      VStack(spacing: 8) {
        row("MLX active", engine.memoryActive, Theme.series[0])
        row("MLX cache (reusable)", engine.memoryCache, Theme.series[1])
      }
      VStack(spacing: 0) {
        fact("Peak", engine.memoryPeak, "highest since start")
        if engine.memoryLimit > 0 { fact("Wired limit", engine.memoryLimit) }
        if engine.memoryProcess > 0 { fact("Process RSS", engine.memoryProcess) }
      }
    }
    .padding(16)
    .card()
  }

  private var bar: some View {
    VStack(alignment: .leading, spacing: 6) {
      GeometryReader { proxy in
        let width = proxy.size.width / scale
        HStack(spacing: 2) {
          segment(width * engine.memoryActive, Theme.series[0], Theme.dynamic(0xA8C7F1, 0x2A4567))
          segment(width * engine.memoryCache, Theme.series[1], Theme.dynamic(0xFDC2AD, 0x643525))
          Spacer(minLength: 0)
        }
        .background(Theme.muted)
        .clipShape(.rect(cornerRadius: 8, style: .continuous))
        .overlay(alignment: .leading) {
          PeakLine().stroke(Theme.secondary, style: StrokeStyle(lineWidth: 1, dash: [3, 2]))
            .frame(width: 1).padding(.vertical, -3)
            .offset(x: min(proxy.size.width - 1, width * engine.memoryPeak))
        }
      }
      .frame(height: 28)
      .motion(Motion.smooth, value: engine.memoryActive)
      .motion(Motion.smooth, value: engine.memoryCache)
      HStack(spacing: 6) {
        PeakLine().stroke(Theme.secondary, style: StrokeStyle(lineWidth: 1, dash: [3, 2]))
          .frame(width: 1, height: 14).rotationEffect(.degrees(90)).frame(width: 14, height: 10)
        Text("Peak")
      }
      .font(.ui(.caption)).foregroundStyle(Theme.secondary)
    }
    .accessibilityHidden(true)
  }

  private func segment(_ width: CGFloat, _ color: Color, _ soft: Color) -> some View {
    soft.overlay(alignment: .trailing) { color.frame(width: 3) }
      .clipShape(.rect(cornerRadius: 4, style: .continuous))
      .frame(width: max(0, width))
  }

  private func row(_ name: String, _ bytes: Double, _ color: Color) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      RoundedRectangle(cornerRadius: 3, style: .continuous).fill(color).frame(width: 10, height: 10)
      Text(name).foregroundStyle(Theme.secondary)
      Spacer(minLength: 8)
      Text(Formats.bytes(bytes)).contentTransition(.numericText())
      if engine.memoryLimit > 0 {
        Text(Formats.percent(bytes / engine.memoryLimit)).foregroundStyle(Theme.secondary)
          .frame(minWidth: 40, alignment: .trailing)
      }
    }
    .font(.ui(.footnote))
    .monospacedDigit()
    .accessibilityElement(children: .combine)
  }

  private func fact(_ name: String, _ bytes: Double, _ note: String? = nil) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
      Text(name).foregroundStyle(Theme.secondary)
      Spacer(minLength: 8)
      if let note { Text(note).foregroundStyle(Theme.tertiary) }
      Text(Formats.bytes(bytes)).monospacedDigit()
    }
    .font(.ui(.footnote))
    .padding(.vertical, 9)
    .overlay(alignment: .top) { Theme.borderSubtle.frame(height: 1) }
    .accessibilityElement(children: .combine)
  }
}

private struct PeakLine: Shape {
  nonisolated func path(in rect: CGRect) -> Path {
    Path { path in
      path.move(to: CGPoint(x: rect.midX, y: rect.minY))
      path.addLine(to: CGPoint(x: rect.midX, y: rect.maxY))
    }
  }
}

struct TurnsCard: View {
  let engine: EngineLive

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      HStack(alignment: .firstTextBaseline) {
        CardHeading(title: "In flight")
        Spacer(minLength: 8)
        Text(summary).font(.ui(.footnote)).foregroundStyle(Theme.secondary).monospacedDigit()
      }
      ForEach(engine.turns) { turn in
        if turn.id != engine.turns.first?.id { Theme.borderSubtle.frame(height: 1) }
        VStack(alignment: .leading, spacing: 8) {
          HStack(alignment: .firstTextBaseline) {
            ModelName(model: turn.model)
            Spacer(minLength: 8)
            phase(turn)
          }
          if turn.phase == "prefill", let done = turn.prefillDone, let total = turn.prefillTotal, total > 0 {
            Meter(value: Double(done) / Double(total))
          }
          Text(facts(turn)).font(.ui(.footnote)).monospacedDigit().foregroundStyle(Theme.secondary)
        }
        .accessibilityElement(children: .combine)
      }
    }
    .padding(16)
    .card()
  }

  private var summary: String {
    let models = Set(engine.turns.map(\.model)).count
    return "\(Formats.counted(engine.turns.count, "turn", "turns")) on \(Formats.counted(models, "model", "models"))"
  }

  private func phase(_ turn: EngineLive.Turn) -> StateBadge {
    switch turn.phase {
    case "queued", "slot": StateBadge(text: "Waiting", dot: AnyShapeStyle(Theme.waiting), isOutlined: true)
    case "prepare": StateBadge(text: "Preparing", tone: .info, dot: AnyShapeStyle(Theme.otherWork), isLive: true)
    case "prefill": StateBadge(text: "Prefill", tone: .info, dot: AnyShapeStyle(Theme.prefill), isLive: true)
    case "decode": StateBadge(text: "Decode", tone: .info, dot: AnyShapeStyle(Theme.decode), isLive: true)
    default: StateBadge(text: "Running", dot: AnyShapeStyle(Theme.otherWork))
    }
  }

  private func facts(_ turn: EngineLive.Turn) -> String {
    var parts: [String] = []
    if turn.phase == "prefill", let done = turn.prefillDone, let total = turn.prefillTotal {
      parts.append("\(Formats.count(done)) / \(Formats.count(total)) tokens")
    } else if let generated = turn.generated, generated > 0 {
      parts.append("\(Formats.count(generated)) tokens out")
      if let ms = turn.decodeMs, ms > 500 { parts.append("\(Formats.rate(Double(generated) / ms * 1_000)) tok/s") }
    } else if let prompt = turn.promptTokens {
      parts.append("\(Formats.count(prompt)) tokens in")
    }
    let window = engine.models.first { $0.name == turn.model }?.contextWindow ?? 0
    if let prompt = turn.promptTokens, window > 0 {
      parts.append("\(Formats.percent(Double(prompt + (turn.generated ?? 0)) / Double(window))) of context")
    }
    return parts.isEmpty ? "Waits for the model" : parts.joined(separator: " · ")
  }
}

struct ModelsCard: View {
  let models: [EngineLive.Model]

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      CardHeading(title: "Loaded models")
      ForEach(models) { model in
        if model.id != models.first?.id { Theme.borderSubtle.frame(height: 1) }
        HStack(alignment: .firstTextBaseline, spacing: 12) {
          VStack(alignment: .leading, spacing: 3) {
            ModelName(model: model.name)
            Text("\(Formats.tokens(model.contextWindow)) context").foregroundStyle(Theme.secondary)
              .padding(.leading, 16)
          }
          Spacer(minLength: 0)
          VStack(alignment: .trailing, spacing: 3) {
            Text(model.inFlight == 0 ? "Idle" : "\(model.inFlight) of \(max(model.inFlight, model.maxConcurrent)) running")
              .foregroundStyle(model.inFlight == 0 ? Theme.tertiary : Theme.foreground)
            if model.queued > 0 { Text("\(Formats.count(model.queued)) queued").foregroundStyle(Theme.secondary) }
          }
        }
        .font(.ui(.footnote))
        .accessibilityElement(children: .combine)
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(16)
    .card()
  }
}

struct CountersCard: View {
  let engine: EngineLive

  var body: some View {
    HStack(alignment: .top, spacing: 12) {
      tile("Turns since start", engine.answersDone, engine.answersFailed > 0 ? "\(engine.answersFailed) failed" : nil)
      tile("Tokens generated", engine.outputTokens, nil)
    }
    .fixedSize(horizontal: false, vertical: true)
  }

  private func tile(_ label: String, _ value: Int, _ note: String?) -> some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(label).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      Text(Formats.short(value)).font(.display(.title2)).displayTracking(22).monospacedDigit()
        .contentTransition(.numericText(value: Double(value)))
        .motion(Motion.smooth, value: value)
      if let note { Text(note).font(.ui(.footnote)).foregroundStyle(Theme.danger) }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    .padding(16)
    .card()
    .accessibilityElement(children: .combine)
  }
}
