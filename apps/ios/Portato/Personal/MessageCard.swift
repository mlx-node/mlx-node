import PortatoKit
import SwiftUI

/// Something Personal said by itself, with what the person can do about it.
struct MessageCard: View {
  let message: PersonalMessage
  let actions: PersonalActions
  /// The page of the message shows its report too.
  var isWhole = false
  /// The report did not load.
  var hasFailed = false

  @Environment(\.dynamicTypeSize) private var type
  /// The person turned its job on again from this card.
  @State private var isOnAgain = false
  private var store: PersonalStore { actions.store }
  private var isOpen: Bool { message.state != .done }
  /// The job that the card can still go to.
  private var job: String? { message.isJobGone ? nil : message.jobId }
  private var isRepeating: Bool { job != nil && (message.kind == .routine || message.kind == .monitor) }

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      heading
      if !message.text.isEmpty { MessageText(text: message.text) }
      if !message.points.isEmpty { points }
      if let question = message.question {
        Text(PlainText.words(question)).font(.ui(.body, .medium)).fixedSize(horizontal: false, vertical: true)
      }
      if isOpen, let actBy = message.actBy {
        Label(PersonalWords.by(actBy), systemImage: "calendar")
          .font(.ui(.footnote)).foregroundStyle(actBy > .now ? Theme.warning : Theme.tertiary)
      }
      if !message.sources.isEmpty { SourceChips(sources: message.sources) }
      if message.hasReport { report }
      if message.kind != .hello { end }
    }
    .padding(14)
    .frame(maxWidth: .infinity, alignment: .leading)
    .card(radius: Theme.panelRadius)
    .accessibilityElement(children: .contain)
    .motion(Motion.smooth, value: message.state)
  }

  private var heading: some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      Image(systemName: PersonalWords.icon(message.kind))
        .foregroundStyle(message.kind == .problem ? Theme.warning : Theme.secondary).accessibilityHidden(true)
      SideBySide(spacing: 8) {
        Text(title).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true)
          .frame(maxWidth: .infinity, alignment: .leading)
          .accessibilityAddTraits(.isHeader)
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          if store.isUnread(message.id) {
            Circle().fill(Theme.accentStrong).frame(width: 8, height: 8).accessibilityLabel("New")
          }
          Text(isWhole ? PersonalWords.line(PersonalWords.time(message.at)) : PersonalWords.clock(message.at))
            .font(.ui(.caption)).foregroundStyle(Theme.tertiary).monospacedDigit()
        }
        // A long title does not break the time. A large type can.
        .fixedSize(horizontal: !type.isAccessibilitySize, vertical: true)
      }
    }
  }

  private var title: String {
    let name = PersonalWords.name(message.kind), title = PlainText.wordsLine(message.title)
    if message.kind == .hello { return title.isEmpty ? PersonalWords.name(store.state) : title }
    return title.isEmpty || title == name ? name : "\(name) · \(title)"
  }

  private var points: some View {
    VStack(alignment: .leading, spacing: 8) {
      ForEach(Array(message.points.enumerated()), id: \.offset) { index, point in
        VStack(alignment: .leading, spacing: 4) {
          if let open = opens(point) {
            Button(action: open) {
              line(index, point) {
                Image(systemName: "chevron.right").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
                  .accessibilityHidden(true)
              }
              .frame(minHeight: 44)
              .contentShape(.rect)
            }
            .buttonStyle(.row)
            .accessibilityHint("Shows where it comes from")
          } else {
            line(index, point) { EmptyView() }
          }
          if let source = point.source { SourceChips(sources: [source]).padding(.leading, 16) }
        }
      }
    }
  }

  private func line(_ index: Int, _ point: MessagePoint, @ViewBuilder end: () -> some View) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 8) {
      Text("\(index + 1)").foregroundStyle(Theme.tertiary).monospacedDigit().accessibilityHidden(true)
      VStack(alignment: .leading, spacing: 4) {
        Text(PlainText.words(point.text)).fixedSize(horizontal: false, vertical: true)
        if let actBy = point.actBy {
          Text(PersonalWords.by(actBy)).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
      }
      .multilineTextAlignment(.leading)
      .frame(maxWidth: .infinity, alignment: .leading)
      end()
    }
  }

  /// The run that found it says more than its routine.
  private func opens(_ point: MessagePoint) -> (() -> Void)? {
    if let run = point.runId { return { actions.openRun(run) } }
    if let job = point.jobId { return { actions.openJob(job) } }
    return nil
  }

  // MARK: Report

  @ViewBuilder private var report: some View {
    if isWhole {
      Divider().overlay(Theme.border)
      if let report = message.report {
        MessageText(text: report)
      } else if hasFailed {
        // The page says why.
      } else if !actions.session.link.isOnline {
        MissingLine(host: actions.session.host.name, name: "The report")
      } else {
        ProgressView().frame(maxWidth: .infinity).padding(12).accessibilityLabel("Loading the report")
      }
    } else {
      Button {
        actions.openMessage(message.id)
      } label: {
        HStack(spacing: 6) {
          Text("Read the report")
          Image(systemName: "chevron.right").font(.ui(.caption)).accessibilityHidden(true)
        }
        .font(.ui(.subheadline, .medium)).frame(minHeight: 44).contentShape(.rect)
      }
      .buttonStyle(.row)
    }
  }

  // MARK: Answers

  @ViewBuilder private var end: some View {
    if let reply = message.reply, !reply.isEmpty {
      Text("You: \(PlainText.words(reply))").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
    if isOpen {
      if message.state == .later, let until = message.laterUntil {
        Label("Comes back \(PersonalWords.time(until))", systemImage: "clock")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      if isOnAgain { settled("It is on again") }
      buttons
    } else {
      settled(store.quieted.contains(message.id) ? "Comes \(less)" : "Done")
    }
  }

  private var less: String { PersonalWords.less(isBriefOff: store.isBriefOff) }

  private func settled(_ text: String) -> some View {
    Label(text, systemImage: "checkmark").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
  }

  private var buttons: some View {
    FlowLayout(spacing: 8) {
      if message.question != nil {
        Button("Answer") { actions.ask(PersonalSubject(message)) }.buttonStyle(.portato(.primary, wide: false))
      }
      AsyncButton("Done") { await actions.answer(message, .done) }.buttonStyle(.portato(.secondary, wide: false))
      later
      if isRepeating, message.hasEndedJob, let job {
        AsyncButton("Turn on again") { isOnAgain = await actions.turnOn(job, "It is on again") }
          .buttonStyle(.portato(.secondary, wide: false))
          .disabled(!actions.session.link.isOnline)
      }
      if job != nil { more }
    }
  }

  /// A card can stay on the screen for the whole day.
  private var later: some View {
    TimelineView(.everyMinute) { context in
      Menu("Later") {
        Button("In an hour") { answer(.later(.hour)) }
        Button(store.times(at: context.date).isEveningOver ? "In 2 hours" : "This evening") { answer(.later(.evening)) }
        Button("Tomorrow") { answer(.later(.tomorrow)) }
      }
      .menuStyle(.button)
      .buttonStyle(.portato(.secondary, wide: false))
    }
  }

  private var more: some View {
    Menu {
      if let job {
        Button("Open its \(PersonalWords.name(store.job(job)?.kind ?? .routine).lowercased())", systemImage: "arrow.forward") {
          actions.openJob(job)
        }
      }
      if isRepeating, !message.hasEndedJob {
        Button {
          answer(.quieter)
        } label: {
          Label("Less of this", systemImage: "speaker.slash")
          Text("Comes \(less)")
        }
      }
    } label: {
      Image(systemName: "ellipsis").frame(width: 44, height: 44).contentShape(.rect)
    }
    .buttonStyle(.row)
    .foregroundStyle(Theme.secondary)
    .accessibilityLabel("More")
  }

  private func answer(_ answer: MessageAnswer) { Task { await actions.answer(message, answer) } }
}

/// Markdown of a message. The computer takes every link out of it, and nothing in it opens a page here either.
struct MessageText: View {
  let text: String

  var body: some View {
    MarkdownView(blocks: blocks)
      .environment(\.openURL, OpenURLAction { _ in .discarded })
      .contextMenu {
        Button("Copy", systemImage: "square.on.square") { UIPasteboard.general.string = text }
        ShareLink(item: text)
      }
  }

  private var blocks: [MarkdownBlock] {
    var document = MarkdownDocument()
    document.update(text, isStreaming: false)
    return document.blocks
  }
}

/// The pages behind a message. Each shows its host, so that the person sees where a tap goes.
struct SourceChips: View {
  let sources: [PersonalSource]

  var body: some View {
    // The touch areas bring the space between the rows.
    FlowLayout(spacing: 8, lineSpacing: 0) {
      ForEach(Array(sources.enumerated()), id: \.offset) { _, source in
        if let url = source.url {
          Link(destination: url) { chip("safari", name(source, url)) }.buttonStyle(.row)
            .accessibilityHint("Opens the page in the browser")
        } else {
          chip("doc.text", PlainText.wordsLine(source.title))
        }
      }
    }
    .padding(.vertical, -6)
  }

  private func name(_ source: PersonalSource, _ url: URL) -> String {
    let host = PlainText.oneLine(url.host() ?? url.absoluteString)
    let title = PlainText.wordsLine(source.title)
    return title.isEmpty || title == host ? host : "\(host) · \(PlainText.cutMiddle(title, to: 40))"
  }

  private func chip(_ icon: String, _ text: String) -> some View {
    HStack(spacing: 6) {
      Image(systemName: icon).foregroundStyle(Theme.secondary).accessibilityHidden(true)
      Text(text).lineLimit(1)
    }
    .font(.ui(.footnote))
    .padding(.horizontal, 11)
    .frame(minHeight: 32)
    .background(Theme.muted, in: .capsule)
    .frame(minHeight: 44)
    .contentShape(.rect)
  }
}
