import PortatoKit
import SwiftUI

/// The host's engine, live.
struct EngineView: View {
  let session: HostSession

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(spacing: 12) {
          if let engine = session.engine {
            EngineStatusCard(session: session, engine: engine)
            if engine.status == .running || engine.status == .loading {
              SpeedCard(engine: engine, history: session.outputHistory)
              if engine.memoryActive > 0 || engine.memoryCache > 0 { MemoryCard(engine: engine) }
              if !engine.turns.isEmpty { NowCard(turns: engine.turns) }
              if !engine.models.isEmpty { ModelsCard(models: engine.models) }
              CountersCard(engine: engine)
            }
          } else {
            placeholder
          }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .readableWidth()
        .motion(Motion.smooth, value: session.engine?.status)
        .motion(Motion.smooth, value: session.engine?.turns.map(\.id))
      }
      .background(Theme.background)
      .navigationTitle("Engine")
      .toolbar { ToolbarItem(placement: .topBarLeading) { HostMenu(session: session) } }
      .linkBanner(session)
      .task { await session.watchEngine() }
    }
  }

  private var placeholder: some View {
    ForEach(0..<3, id: \.self) { _ in
      VStack(alignment: .leading, spacing: 8) {
        Text("Engine reading").font(.body.weight(.medium))
        Text("The numbers of the engine come here").font(.footnote)
      }
      .frame(maxWidth: .infinity, alignment: .leading)
      .padding(16)
      .card()
      .redacted(reason: .placeholder)
      .shimmer()
    }
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Loading the engine")
  }
}

struct EngineStatusCard: View {
  let session: HostSession
  let engine: EngineLive
  @State private var problem: String?
  @State private var isStopping = false
  @Environment(\.dynamicTypeSize) private var size

  private var load: HostState.Load? { engine.loading.first }

  private var state: (text: String, tone: Tone, isPulsing: Bool) {
    if let load, engine.status == .running || engine.status == .loading {
      return ("Loading \(PlainText.oneLine(PlainText.lastPart(load.modelId)))", .info, true)
    }
    switch engine.status {
    case .running: return ("Running", .success, false)
    case .loading: return ("Loading", .info, true)
    case .starting: return ("Starting", .warning, true)
    case .restarting: return ("Restarting", .warning, true)
    case .failed: return ("Failed", .danger, false)
    case .untrusted: return ("Not the engine of this app", .danger, false)
    case .unresponsive: return ("Does not answer", .warning, false)
    case .stopped: return ("Stopped", .neutral, false)
    }
  }

  private var canStart: Bool { engine.status == .stopped || engine.status == .failed }
  private var running: Int { engine.turns.count }

  var body: some View {
    VStack(alignment: .leading, spacing: 12) {
      let layout = size.isAccessibilitySize
        ? AnyLayout(VStackLayout(alignment: .leading, spacing: 12)) : AnyLayout(HStackLayout(spacing: 12))
      layout {
        VStack(alignment: .leading, spacing: 4) {
          HStack(alignment: .firstTextBaseline, spacing: 8) {
            StatusDot(color: state.tone == .neutral ? Theme.tertiary : state.tone.color, isPulsing: state.isPulsing)
            Text(state.text).font(.body.weight(.semibold))
          }
          if !facts.isEmpty {
            Text(facts).font(.footnote).foregroundStyle(Theme.secondary).monospacedDigit()
          }
        }
        .accessibilityElement(children: .combine)
        Spacer(minLength: 0)
        button
      }
      if let load {
        ProgressView(value: load.progress).tint(Theme.info).accessibilityLabel("Load progress")
        if load.progress != nil {
          Text("The first load after an update prepares the GPU. It can take a couple of minutes.")
            .font(.footnote).foregroundStyle(Theme.tertiary)
        }
      }
      if let failure = engine.failure, engine.status == .failed { ProblemLine(text: PlainText.visible(failure)) }
      if let problem { ProblemLine(text: problem) }
    }
    .padding(16)
    .card()
    .alert("Stop the engine on \(session.host.name)?", isPresented: $isStopping) {
      Button("Stop engine", role: .destructive) { Task { await stop() } }
      Button("Cancel", role: .cancel) {}
    } message: {
      Text(
        """
        \(Formats.counted(running, "answer is", "answers are")) running. The answers of every device that uses this \
        engine stop now.
        """
      )
    }
  }

  @ViewBuilder private var button: some View {
    if canStart {
      AsyncButton("Start engine") {
        do throws(RemoteError) {
          try await session.startEngine()
          problem = nil
        } catch {
          problem = "Could not start the engine on \(session.host.name). \(error.message)"
        }
      }
      .buttonStyle(.portato(.primary, wide: size.isAccessibilitySize))
      .disabled(!session.link.isOnline)
    } else if engine.status != .untrusted {
      AsyncButton("Stop") { if running > 0 { isStopping = true } else { await stop() } }
        .buttonStyle(.portato(.secondary, wide: size.isAccessibilitySize))
        .disabled(!session.link.isOnline)
        .accessibilityLabel("Stop engine")
    }
  }

  private func stop() async {
    do throws(RemoteError) {
      try await session.stopEngine()
      problem = nil
    } catch {
      problem = "Could not stop the engine on \(session.host.name). \(error.message)"
    }
  }

  private var facts: String {
    guard !canStart else { return "The inference engine is not running." }
    return [
      engine.gpuName.map(PlainText.oneLine), engine.version.map { "v\(PlainText.oneLine($0))" },
      engine.startedAt.map { "up \(Formats.uptime(engine.at.timeIntervalSince($0)))" },
    ].compactMap { $0 }.joined(separator: " · ")
  }
}
