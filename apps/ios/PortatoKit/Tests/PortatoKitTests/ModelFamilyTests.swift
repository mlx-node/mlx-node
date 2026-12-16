import Testing

@testable import PortatoKit

@Suite struct ModelFamilyTests {
  private func model(_ base: String, _ variant: String, _ size: Double, order: Int? = nil, best: Bool = false) -> JSON {
    var fields: [String: JSON] = [
      "id": .string("\(base)-\(variant)"), "base": .string(base), "variant": .string(variant), "sizeBytes": .number(size),
    ]
    if let order { (fields["recommended"], fields["recommendedOrder"]) = (.bool(true), .number(Double(order))) }
    if best { fields["recommendedBuild"] = .bool(true) }
    return .object(fields)
  }

  @Test func recommendedModelsComeFirstEachWithItsRecommendedBuildFirst() {
    let state = HostState([
      "models": [
        model("DaisyRose-27B", "Q4_K_XL", 17), model("Inkling-2-Mini", "UD-Q4_K_M", 17, order: 1),
        model("Qwen4-35B-A3B", "UD-Q4_K_XL", 47, order: 0), model("Qwen4-35B-A3B", "UD-Q4_K_S", 45, order: 0),
        model("Qwen4-35B-A3B", "UD-Q6_K", 52, order: 0, best: true), model("agents-a1", "BF16", 70),
      ]
    ])
    #expect(state.families.map(\.base) == ["Qwen4-35B-A3B", "Inkling-2-Mini", "agents-a1", "DaisyRose-27B"])
    #expect(state.families[0].builds.map(\.variant) == ["UD-Q6_K", "UD-Q4_K_S", "UD-Q4_K_XL"])
    #expect(state.families.map(\.isRecommended) == [true, true, false, false])
  }
}
