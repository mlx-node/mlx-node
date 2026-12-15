import Charts
import PortatoKit
import SwiftUI

/// The output speed as a number and as the line of the last two minutes.
struct SpeedCard: View {
  let engine: EngineLive
  let history: [Double]
  @Environment(\.dynamicTypeSize) private var size

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      CardHeading(title: "Speed").frame(maxWidth: .infinity, alignment: .leading)
      let layout = size.isAccessibilitySize
        ? AnyLayout(VStackLayout(alignment: .leading, spacing: 12))
        : AnyLayout(HStackLayout(alignment: .lastTextBaseline, spacing: 24))
      layout {
        number(engine.outputTps, "Output", .title.weight(.semibold))
        number(engine.prefillTps, "Prefill", .title3.weight(.medium))
      }
      chart
    }
    .padding(16)
    .card()
  }

  private func number(_ value: Double?, _ label: String, _ font: Font) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      HStack(alignment: .firstTextBaseline, spacing: 4) {
        if let value {
          Text(Formats.rate(value)).font(font).monospacedDigit().lineLimit(1)
            .contentTransition(.numericText(value: value))
          Text("tok/s").font(.footnote).foregroundStyle(Theme.secondary)
        } else {
          Text("Idle").font(font).foregroundStyle(Theme.tertiary)
        }
      }
      .motion(Motion.smooth, value: value)
      Text(label).font(.footnote).foregroundStyle(Theme.secondary)
    }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("\(label) speed")
    .accessibilityValue(value.map { "\(Formats.rate($0)) tokens per second" } ?? "Idle")
  }

  private var chart: some View {
    let points = Array(history.enumerated())
    let start = 120 - points.count
    return Chart(points, id: \.offset) { index, value in
      AreaMark(x: .value("Second", start + index), y: .value("Speed", value))
        .foregroundStyle(Theme.info.opacity(0.14))
      LineMark(x: .value("Second", start + index), y: .value("Speed", value))
        .foregroundStyle(Theme.info)
        .lineStyle(StrokeStyle(lineWidth: 1.5, lineCap: .round, lineJoin: .round))
    }
    .chartXScale(domain: 0...119)
    .chartYScale(domain: 0...max(10, (history.max() ?? 0) * 1.1))
    .chartXAxis(.hidden)
    .chartYAxis(.hidden)
    .chartLegend(.hidden)
    .frame(height: 64)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Output speed of the last two minutes")
    .accessibilityValue("Up to \(Formats.rate(history.max() ?? 0)) tokens per second")
  }
}

struct MemoryCard: View {
  let engine: EngineLive

  private var limit: Double { max(engine.memoryLimit, engine.memoryActive + engine.memoryCache, 1) }

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      HStack(alignment: .firstTextBaseline) {
        CardHeading(title: "Memory")
        Spacer()
        if engine.memoryLimit > 0 {
          Text("\(Formats.bytes(engine.memoryLimit)) limit").font(.footnote).foregroundStyle(Theme.tertiary)
        }
      }
      GeometryReader { proxy in
        HStack(spacing: 2) {
          Theme.info.frame(width: proxy.size.width * engine.memoryActive / limit)
          Theme.info.opacity(0.35).frame(width: proxy.size.width * engine.memoryCache / limit)
          Spacer(minLength: 0)
        }
      }
      .frame(height: 10)
      .background(Theme.muted)
      .clipShape(.capsule)
      .motion(Motion.smooth, value: engine.memoryActive)
      .accessibilityHidden(true)
      FlowLayout(spacing: 16) {
        legend("Active", engine.memoryActive, Theme.info)
        legend("Cache", engine.memoryCache, Theme.info.opacity(0.35))
        legend("Peak", engine.memoryPeak, nil)
      }
    }
    .padding(16)
    .card()
  }

  private func legend(_ name: String, _ bytes: Double, _ color: Color?) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 6) {
      if let color { StatusDot(color: color) }
      Text(name).foregroundStyle(Theme.secondary)
      Text(Formats.bytes(bytes)).monospacedDigit().contentTransition(.numericText())
    }
    .font(.footnote)
    .accessibilityElement(children: .combine)
  }
}

struct NowCard: View {
  let turns: [EngineLive.Turn]

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      CardHeading(title: "Now")
      ForEach(turns) { turn in
        VStack(alignment: .leading, spacing: 6) {
          HStack(alignment: .firstTextBaseline) {
            Text(PlainText.oneLine(PlainText.lastPart(turn.model))).font(.subheadline.weight(.medium)).lineLimit(1)
            Spacer(minLength: 8)
            Text(phase(turn)).font(.footnote).foregroundStyle(Theme.info).shimmer(turn.phase != "queued")
          }
          if turn.phase == "prefill", let done = turn.prefillDone, let total = turn.prefillTotal, total > 0 {
            ProgressView(value: min(1, Double(done) / Double(total))).tint(Theme.info)
          }
          Text(facts(turn)).font(.footnote).monospacedDigit().foregroundStyle(Theme.secondary)
        }
        .accessibilityElement(children: .combine)
      }
    }
    .padding(16)
    .card()
  }

  private func phase(_ turn: EngineLive.Turn) -> String {
    switch turn.phase {
    case "queued", "slot": "Waiting"
    case "prepare": "Preparing"
    case "prefill": "Reading"
    case "decode": "Writing"
    default: "Running"
    }
  }

  private func facts(_ turn: EngineLive.Turn) -> String {
    if turn.phase == "prefill", let done = turn.prefillDone, let total = turn.prefillTotal {
      return "\(Formats.count(done)) of \(Formats.count(total)) tokens read"
    }
    var parts: [String] = []
    if let prompt = turn.promptTokens { parts.append("\(Formats.count(prompt)) tokens in") }
    if let generated = turn.generated, generated > 0 {
      parts.append("\(Formats.count(generated)) out")
      if let ms = turn.decodeMs, ms > 500 { parts.append("\(Formats.rate(Double(generated) / ms * 1_000)) tok/s") }
    }
    return parts.isEmpty ? "Waits for the model" : parts.joined(separator: " · ")
  }
}

struct ModelsCard: View {
  let models: [EngineLive.Model]

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      CardHeading(title: "Models in memory")
      ForEach(models) { model in
        if model.id != models.first?.id { Divider().overlay(Theme.border) }
        VStack(alignment: .leading, spacing: 2) {
          Text(PlainText.oneLine(PlainText.lastPart(model.name))).font(.subheadline.weight(.medium))
          Text(facts(model)).font(.footnote).monospacedDigit().foregroundStyle(Theme.secondary)
        }
        .accessibilityElement(children: .combine)
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(16)
    .card()
  }

  private func facts(_ model: EngineLive.Model) -> String {
    var parts = ["\(Formats.tokens(model.contextWindow)) context"]
    parts.append(model.inFlight == 0 ? "idle" : Formats.counted(model.inFlight, "answer", "answers"))
    if model.queued > 0 { parts.append("\(Formats.count(model.queued)) waiting") }
    return parts.joined(separator: " · ")
  }
}

struct CountersCard: View {
  let engine: EngineLive

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      CardHeading(title: "Since the engine started")
      FlowLayout(spacing: 24) {
        counter(engine.answersDone, "Answers")
        counter(engine.outputTokens, "Output tokens")
      }
    }
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(16)
    .card()
  }

  private func counter(_ value: Int, _ label: String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(Formats.count(value)).font(.title3.weight(.medium)).monospacedDigit()
        .contentTransition(.numericText(value: Double(value)))
        .motion(Motion.smooth, value: value)
      Text(label).font(.footnote).foregroundStyle(Theme.secondary)
    }
    .accessibilityElement(children: .combine)
  }
}
