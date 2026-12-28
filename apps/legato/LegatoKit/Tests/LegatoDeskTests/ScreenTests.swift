#if os(macOS)
  import AppKit
  import Testing
  import VisionKit

  @testable import LegatoDesk

  struct ParagraphTests {
    private func join(_ text: String) -> String {
      Paragraphs.join(text) { ["long", "term", "infor"].contains($0) }
    }

    /// Each one is what the analyzer gave for a picture with one paragraph.
    @Test(arguments: [
      (
        "Bringen Sie einen warmen Mantel mit, weil der Wind stark ist. Die Fähre verlässt den Hafen um neun\nUhr.",
        "Bringen Sie einen warmen Mantel mit, weil der Wind stark ist. Die Fähre verlässt den Hafen um neun Uhr."
      ),
      (
        "\n夕方の上のデッキは風が強いので、暖かい\n\nコートを持ってきてください。フェリーは九\n\n時に港を出て、遅くに戻ります。船には小さ\n\nなカフェがあり、お茶とスープがあります。",
        "夕方の上のデッキは風が強いので、暖かいコートを持ってきてください。フェリーは九時に港を出て、遅くに戻ります。船には小さなカフェがあり、お茶とスープがあります。"
      ),
      (
        "The upper deck is windy in the evening. Bring a warm coat, because the\nferry leaves at nine.",
        "The upper deck is windy in the evening. Bring a warm coat, because the ferry leaves at nine."
      ),
      ("저녁에는 위층 갑판에 바람이 많이 부니\n따뜻한 외투를 가져오세요.", "저녁에는 위층 갑판에 바람이 많이 부니 따뜻한 외투를 가져오세요."),
      ("傍晚的上层甲板风很大，请带一件厚外套\n，因为很晚才回来。", "傍晚的上层甲板风很大，请带一件厚外套，因为很晚才回来。"),
      ("Please bring some infor-\nmation about the ferry.", "Please bring some information about the ferry."),
      ("The harbor needs a long-\nterm repair.", "The harbor needs a long-term repair."),
    ])
    func theLinesOfAParagraphBecomeOne(text: String, joined: String) { #expect(join(text) == joined) }

    @Test(arguments: [
      "New window\nOpen file\nSave as\nClose window",
      "Things to bring for the evening on the ferry\n• a warm coat\n• tickets\n2. tea",
      "The ferry leaves the harbor at nine.\nThere is a small café on board with tea.",
      "How to dress on a windy evening\nBring a warm coat, because the ferry leaves at nine and comes back very late.",
      "傍晚乘坐渡轮的时候需要注意的事项\n傍晚的上层甲板风很大，请带一件厚外套，因为渡轮九点离开港口，很晚才会回来。",
      "ファイルを開く\n新しいウィンドウ\n保存", "What everybody on board needs to bring:\nwarm coats and tickets",
    ])
    func whatStandsApartStaysApart(text: String) { #expect(join(text) == text) }

    /// The analyzer keeps such lines apart.
    @Test(arguments: [
      "git clone https://example.com/harbour/ferry.git\ncd ferry",
      "npm install --save-dev typescript\nnpm run build -- --production\nnpm start",
      "ines.example@harbour.example.com\nferry.tickets@harbour.example.com",
      "func coat(for wind: Wind) -> Coat {\n    guard let coat = wardrobe.first else {\n        return jacket\n    }",
      "import wardrobe.coats as coats\nfor coat in coats.all():\n    print(coat)",
    ])
    func theLinesOfCodeAndAddressesStay(text: String) { #expect(join(text) == text) }

    @Test func aShortFormOrAMissingSpaceIsNoCode() {
      #expect(
        join("Bring a warm coat, e.g. a jacket.The wind is strong and the\nferry leaves at nine.")
          == "Bring a warm coat, e.g. a jacket.The wind is strong and the ferry leaves at nine.")
    }

    @Test func emptyLinesGo() { #expect(join("\nNew window \n\n\n Open file\n") == "New window\nOpen file") }
  }

  /// On the virtual Mac of the CI, macOS 27.0 cannot compile its own model for text (`e5rt_e5_compiler_compile call
  /// failed`). The analyzer then gives an empty text and no error. macOS 26 reads the text there.
  private let readsPictures: Bool = {
    guard #available(macOS 27, *) else { return true }
    var isVirtual: Int32 = 0
    var size = MemoryLayout<Int32>.size
    return sysctlbyname("kern.hv_vmm_present", &isVirtual, &size, nil, 0) != 0 || isVirtual == 0
  }()

  @MainActor
  @Suite(.enabled(if: ImageAnalyzer.isSupported))
  struct RecognitionTests {
    private func picture(of text: String, size: CGFloat = 15) throws -> CGImage {
      let words = NSAttributedString(string: text, attributes: [.font: NSFont.systemFont(ofSize: size)])
      let frame = words.boundingRect(with: CGSize(width: 320, height: 1000), options: .usesLineFragmentOrigin)
      let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
      let context = try #require(
        CGContext(
          data: nil, width: 360, height: Int(frame.height) + 40, bitsPerComponent: 8, bytesPerRow: 0, space: space,
          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
      context.setFillColor(.white)
      context.fill(CGRect(x: 0, y: 0, width: 360, height: 1000))
      NSGraphicsContext.saveGraphicsState()
      defer { NSGraphicsContext.restoreGraphicsState() }
      NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
      words.draw(with: CGRect(x: 20, y: 20, width: 320, height: frame.height), options: .usesLineFragmentOrigin)
      return try #require(context.makeImage())
    }

    @Test(
      .enabled(if: readsPictures),
      arguments: ["Bring a warm coat, because the ferry leaves the harbor at nine.", "请带一件厚外套，因为渡轮九点离开港口。"])
    func aSmallPictureIsRead(text: String) async throws {
      // As on a display without Retina.
      #expect(try await ScreenText().text(in: picture(of: text, size: 10)) == text)
    }

    @Test func theWordsAreTheOnesOfTheLanguage() {
      let english = ScreenText.words(of: "The harbor needs a new roof, and it takes long.")
      #expect(english("long") && english("term") && !english("infor"))
      #expect(ScreenText.words(of: "Der Hafen braucht ein neues Dach, und das dauert lange.")("Wetter"))
      #expect(!ScreenText.words(of: "请带一件厚外套，因为渡轮九点离开港口。")("long"))
    }

    @Test func aPictureWithoutTextSaysSo() async throws {
      let empty = try picture(of: " ")
      await #expect(throws: PictureProblem.noText) { try await ScreenText().text(in: empty) }
    }

    @Test(.enabled(if: readsPictures)) func aFileIsReadAndTurned() async throws {
      let file = URL.temporaryDirectory.appending(path: "legato-\(UUID().uuidString).png")
      defer { try? FileManager.default.removeItem(at: file) }
      let picture = try picture(of: "The ferry leaves at nine")
      let space = try #require(picture.colorSpace)
      let context = try #require(
        CGContext(
          data: nil, width: picture.height, height: picture.width, bitsPerComponent: 8, bytesPerRow: 0, space: space,
          bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
      context.rotate(by: .pi / 2)
      context.draw(picture, in: CGRect(x: 0, y: -picture.height, width: picture.width, height: picture.height))
      let target = try #require(CGImageDestinationCreateWithURL(file as CFURL, "public.png" as CFString, 1, nil))
      let turned = try #require(context.makeImage())
      CGImageDestinationAddImage(target, turned, [kCGImagePropertyOrientation: 6] as CFDictionary)
      #expect(CGImageDestinationFinalize(target))
      #expect(try await ScreenText().text(inFile: file) == "The ferry leaves at nine")

      try Data("Not a picture".utf8).write(to: file)
      await #expect(throws: PictureProblem.notAPicture) { try await ScreenText().text(inFile: file) }
    }
  }
#endif
