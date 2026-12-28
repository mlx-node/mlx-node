import Foundation
import PortatoKit

/// The API of a company over the internet, or an engine at an address (`legato-lab`). It keeps no cookie, no cache and
/// no file.
final class WebTransport: ModelTransport {
  private let base: String
  private let session: URLSession

  /// `longest`: the seconds for a whole answer.
  init(base: String, configuration: URLSessionConfiguration = .ephemeral, longest: TimeInterval = 300) {
    self.base = base
    configuration.urlCache = nil
    configuration.httpCookieStorage = nil
    configuration.httpShouldSetCookies = false
    configuration.timeoutIntervalForResource = longest
    session = URLSession(configuration: configuration, delegate: StaysHere(), delegateQueue: nil)
  }

  /// The engine of Portato on this Mac. No proxy of the system may see its token, and a large model can take long for a
  /// long text.
  convenience init(ofThisMac address: String) {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.connectionProxyDictionary = [:]
    self.init(base: address, configuration: configuration, longest: 3600)
  }

  deinit { session.finishTasksAndInvalidate() }

  func send(_ request: ModelRequest) async throws -> ModelReply {
    guard let url = URL(string: base + request.path) else { throw WritingProblem.other("The address is wrong.") }
    var web = URLRequest(url: url)
    web.httpMethod = request.method
    // Also the longest wait between two pieces.
    web.timeoutInterval = request.limit / .seconds(1)
    for (name, value) in request.headers { web.setValue(value, forHTTPHeaderField: name) }
    if let body = request.body {
      web.setValue("application/json", forHTTPHeaderField: "Content-Type")
      // A company writes its answer in the order of the schema.
      web.httpBody = body.encodedData(sortsKeys: true)
    }
    do {
      let (bytes, response) = try await session.bytes(for: web)
      guard let response = response as? HTTPURLResponse else { throw WritingProblem.badAnswer }
      var headers: [String: String] = [:]
      for (name, value) in response.allHeaderFields {
        if let name = name as? String, let value = value as? String { headers[name.lowercased()] = value }
      }
      return ModelReply(status: response.statusCode, headers: headers, body: Self.pieces(bytes))
    } catch {
      throw Self.problem(error)
    }
  }

  private static func pieces(_ bytes: URLSession.AsyncBytes) -> AsyncThrowingStream<Data, any Error> {
    AsyncThrowingStream { sink in
      let task = Task {
        do {
          var piece = Data()
          for try await byte in bytes {
            piece.append(byte)
            // The events of an answer end with a line break.
            if byte == 10 || piece.count >= 16 * 1024 {
              sink.yield(piece)
              piece.removeAll(keepingCapacity: true)
            }
          }
          if !piece.isEmpty { sink.yield(piece) }
          sink.finish()
        } catch {
          sink.finish(throwing: problem(error))
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }

  private static func problem(_ error: any Error) -> any Error {
    if Task.isCancelled || error is CancellationError { return CancellationError() }
    guard let error = error as? URLError else { return error is WritingProblem ? error : WritingProblem.offline }
    return switch error.code {
    case .cancelled: CancellationError()
    case .timedOut: WritingProblem.timeout
    default: WritingProblem.offline
    }
  }
}

/// Follows no redirect: a key goes to the address that the person knows, and to no other one.
private final class StaysHere: NSObject, URLSessionTaskDelegate {
  func urlSession(
    _ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest
  ) async -> URLRequest? { nil }
}

/// What the providers have in common in their answers with an error.
enum WebProblem {
  static func retryAfter(_ headers: [String: String]) -> Duration? {
    if let text = headers["retry-after-ms"], let milliseconds = Double(text), (0...86_400_000).contains(milliseconds) {
      return .milliseconds(Int(milliseconds))
    }
    guard let text = headers["retry-after"], let seconds = Double(text), (0...86_400).contains(seconds) else {
      return nil
    }
    return .milliseconds(Int(seconds * 1000))
  }

  /// A key that no header can carry is a wrong key.
  static func isUsable(_ key: String) -> Bool {
    !key.isEmpty && key.utf8.allSatisfy { (0x21...0x7E).contains($0) }
  }
}
