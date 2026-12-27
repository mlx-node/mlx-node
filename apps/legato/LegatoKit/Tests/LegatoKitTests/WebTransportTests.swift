import Foundation
import Synchronization
import Testing

@testable import LegatoKit

/// Each test has a host of its own, because the stub is one for the process.
struct WebTransportTests {
  private func transport(_ host: String) -> WebTransport {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [StubServer.self]
    return WebTransport(base: "https://\(host).test", configuration: configuration)
  }
  private let request = ModelRequest(path: "/v1/x?a=1", headers: ["X-Key": "k"], body: ["a": 1], limit: .seconds(20))

  @Test func sendsTheRequestAndGivesTheBodyInPieces() async throws {
    StubServer.answer("good", .init(status: 429, headers: ["Retry-After": "7"], body: "one\ntwo"))
    let reply = try await transport("good").send(request)
    #expect(reply.status == 429 && WebProblem.retryAfter(reply.headers) == .seconds(7))
    var pieces: [String] = []
    for try await piece in reply.body { pieces.append(String(decoding: piece, as: UTF8.self)) }
    #expect(pieces == ["one\n", "two"])
    let sent = try #require(StubServer.sent("good"))
    #expect(sent.httpMethod == "POST" && sent.url?.absoluteString == "https://good.test/v1/x?a=1")
    #expect(sent.value(forHTTPHeaderField: "X-Key") == "k" && sent.timeoutInterval == 20)
    #expect(sent.value(forHTTPHeaderField: "Content-Type") == "application/json")
  }

  /// A company writes the fields in the order of the schema: the sentence comes before the reason for it.
  @Test func theFieldsOfACheckHaveOneOrder() async throws {
    StubServer.answer("order", .init())
    let schema = ModelRequest(path: "/v1/x", body: CheckPrompt.answerSchema(.thorough), limit: .seconds(20))
    _ = try await transport("order").send(schema)
    let fields =
      #"{"at":{"type":"integer"},"corrected":{"type":"string"},"kind":{"enum":["mistake","clarity"],"type":"string"},"#
      + #""reason":{"type":"string"}}"#
    let wanted =
      #"{"additionalProperties":false,"properties":{"fixes":{"items":{"additionalProperties":false,"properties":"#
      + fields + #","required":["at","corrected","kind","reason"],"type":"object"},"type":"array"}},"#
      + #""required":["fixes"],"type":"object"}"#
    #expect(StubServer.body("order") == wanted)
  }

  @Test(arguments: [
    ("offline", URLError.Code.notConnectedToInternet, WritingProblem.offline), ("late", .timedOut, .timeout),
    ("dns", .cannotFindHost, .offline), ("tls", .serverCertificateUntrusted, .offline),
  ])
  func anErrorOfTheNetworkHasAName(_ host: String, _ code: URLError.Code, _ wanted: WritingProblem) async {
    StubServer.answer(host, .init(error: code))
    await #expect(throws: wanted) { _ = try await transport(host).send(request) }
  }

  @Test func aKeyDoesNotFollowARedirect() async throws {
    StubServer.answer("moved", .init(status: 302, headers: ["Location": "https://other.test/"], body: ""))
    let reply = try await transport("moved").send(request)
    #expect(reply.status == 302 && StubServer.sent("other") == nil)
  }
}

private final class StubServer: URLProtocol, @unchecked Sendable {
  struct Answer: Sendable {
    var status = 200
    var headers: [String: String] = [:]
    var body = ""
    var error: URLError.Code?
  }
  private static let state = Mutex<(answers: [String: Answer], sent: [String: URLRequest])>(([:], [:]))

  static func answer(_ host: String, _ answer: Answer) { state.withLock { $0.answers["\(host).test"] = answer } }
  static func sent(_ host: String) -> URLRequest? { state.withLock { $0.sent["\(host).test"] } }
  /// A session gives the body of a request as a stream.
  static func body(_ host: String) -> String? {
    guard let stream = sent(host)?.httpBodyStream else { return nil }
    stream.open()
    defer { stream.close() }
    var bytes = [UInt8](repeating: 0, count: 64 * 1024)
    let count = stream.read(&bytes, maxLength: bytes.count)
    return String(decoding: bytes.prefix(max(0, count)), as: UTF8.self)
  }

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func stopLoading() {}

  override func startLoading() {
    let host = request.url?.host() ?? ""
    let request = request
    let answer = Self.state.withLock { state in
      state.sent[host] = request
      return state.answers[host] ?? Answer(error: .cannotFindHost)
    }
    if let code = answer.error {
      client?.urlProtocol(self, didFailWithError: URLError(code))
      return
    }
    guard let url = request.url,
      let response = HTTPURLResponse(
        url: url, statusCode: answer.status, httpVersion: "HTTP/1.1", headerFields: answer.headers)
    else { return }
    if let next = answer.headers["Location"].flatMap(URL.init) {
      client?.urlProtocol(self, wasRedirectedTo: URLRequest(url: next), redirectResponse: response)
    }
    client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    client?.urlProtocol(self, didLoad: Data(answer.body.utf8))
    client?.urlProtocolDidFinishLoading(self)
  }
}
