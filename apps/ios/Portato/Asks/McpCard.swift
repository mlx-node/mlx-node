import PortatoKit
import SwiftUI

/// An MCP server asks for input, or asks the person to open a page.
struct McpCard: View {
  let ask: AskContext
  let request: McpAsk
  @State private var values: [Int: McpFieldValue]
  @State private var errors: [Int: String] = [:]
  @State private var reveal: AskReveal?
  @State private var arm = CardArm()
  @Environment(\.openURL) private var openURL

  init(ask: AskContext, body: McpAsk) {
    self.ask = ask
    request = body
    var values: [Int: McpFieldValue] = [:]
    if case .form(let fields, _) = body.content { for field in fields { values[field.id] = McpFieldValue(field) } }
    _values = State(initialValue: values)
  }

  private var server: String { PlainText.oneLine(request.server) }
  private var title: String {
    if case .link = request.content { return "\(server) asks you to open a page" }
    return "\(server) asks for input"
  }

  var body: some View {
    AskCard(icon: "powerplug", title: title, ask: ask, showsMeta: false, reveal: reveal) {
      AskNote("MCP server · \(server)\(request.run.map { " · \(PlainText.oneLine($0))" } ?? "")")
      if !request.message.isEmpty {
        VStack(alignment: .leading, spacing: 4) {
          Text("Message from the server").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          Text(PlainText.visible(request.message)).font(.ui(.subheadline)).fixedSize(horizontal: false, vertical: true)
        }
      }
      switch request.content {
      case .form(let fields, let leftOut): form(fields, leftOut)
      case .link(let url, let host, let isSecure, let isLookalike): link(url, host, isSecure, isLookalike)
      case .unusable: ProblemLine(text: "The app cannot show this request (\(why)).", tone: .warning)
      }
    } buttons: {
      if !errors.isEmpty {
        ProblemLine(text: errors.count == 1 ? "1 field needs a change." : "\(errors.count) fields need a change.")
      }
      AskButtons {
        AsyncButton("Decline") { _ = await ask.send(.mcpDecline, "Declined", .neutral) }
          .buttonStyle(.portato(.secondary))
        switch request.content {
        case .form(let fields, _):
          AsyncButton("Send") { await send(fields) }.buttonStyle(.portato())
        case .link(let url, _, _, _):
          AsyncButton("Open and continue") { await open(url) }.buttonStyle(.portato())
        case .unusable: EmptyView()
        }
      }
    }
  }

  private var why: String {
    switch request.unusableReason {
    case "field": "a field it does not know"
    case "address": "its address is not a safe web address"
    default: "its form is not readable"
    }
  }

  @ViewBuilder private func form(_ fields: [McpAsk.Field], _ leftOut: Int) -> some View {
    ForEach(fields) { field in
      McpFieldView(
        field: field,
        value: Binding(
          get: { values[field.id] ?? McpFieldValue(field) },
          set: {
            values[field.id] = $0
            errors[field.id] = nil
          }), error: errors[field.id]
      )
      .id(field.id)
    }
    if leftOut > 0 {
      AskNote(
        leftOut == 1
          ? "1 field the app cannot show was left out." : "\(leftOut) fields the app cannot show were left out.")
    }
    AskNote("This goes to the MCP server \"\(server)\", not to the model.")
    AskNote("Never type a password or a key here.")
  }

  @ViewBuilder private func link(_ url: String, _ host: String, _ isSecure: Bool, _ isLookalike: Bool) -> some View {
    Text("Site: \(PlainText.oneLine(host))").font(.ui(.subheadline, .medium))
    AskWell(title: "Address", text: url)
    if !isSecure { ProblemLine(text: "This address is not encrypted (http).", tone: .warning) }
    if isLookalike {
      ProblemLine(
        text: "This address uses letters that can look like other letters. Check the site name.", tone: .warning)
    }
    AskNote(
      "This opens on this device. The app does not see what you do there. Check the site name first.")
  }

  private func send(_ fields: [McpAsk.Field]) async {
    guard arm.isReady else { return }
    let missing = fields.filter { $0.required && values[$0.id]?.isEmpty != false }
    guard missing.isEmpty else {
      return show(Dictionary(uniqueKeysWithValues: missing.map { ($0.id, "This field is needed.") }))
    }
    let answer = fields.map { values[$0.id]?.answer($0) ?? .none }
    if let result = await ask.send(.mcpAccept(answer), "Sent", .success) { show(result.fieldErrors.mapValues(\.text)) }
  }

  private func show(_ found: [Int: String]) {
    errors = found
    if let first = found.keys.min() { reveal = AskReveal(part: first, turn: (reveal?.turn ?? 0) + 1) }
  }

  private func open(_ text: String) async {
    guard arm.isReady, let url = URL(string: text), ["https", "http"].contains(url.scheme?.lowercased()) else { return }
    if await ask.send(.mcpAccept([]), "Opened", .success) != nil { openURL(url) }
  }
}
