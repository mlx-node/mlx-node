use mlx_core::grpo::rewards::{
    JsonSchemaReward, LengthReward, RewardFunction, RewardRegistry, ToolUseReward, XMLFormatReward,
};

#[test]
fn test_tool_use_reward_valid() {
    let reward = ToolUseReward::new(&["search", "calculate"], true);

    let completion =
        r#"<tool_call><name>search</name><arguments>{"query": "test"}</arguments></tool_call>"#;
    let score = reward.score("prompt", completion);
    assert!((score - 1.0).abs() < 0.001);
}

#[test]
fn test_tool_use_reward_missing() {
    let reward = ToolUseReward::new(&["search"], true);

    let completion = "No tool call here";
    let score = reward.score("prompt", completion);
    assert!((score - 0.0).abs() < 0.001);
}

#[test]
fn test_tool_use_reward_invalid_tool() {
    let reward = ToolUseReward::new(&["search"], true);

    let completion = r#"<tool_call><name>unknown</name></tool_call>"#;
    let score = reward.score("prompt", completion);
    assert!(score < 0.0); // Penalty
}

#[test]
fn test_xml_format_reward() {
    let reward = XMLFormatReward::new(&["thinking", "answer"]);

    let good = "<thinking>Let me think</thinking><answer>42</answer>";
    let score = reward.score("prompt", good);
    assert!((score - 1.0).abs() < 0.001);

    let partial = "<thinking>Let me think</thinking>";
    let score = reward.score("prompt", partial);
    assert!((score - 0.5).abs() < 0.001);
}

#[test]
fn test_length_reward() {
    let reward = LengthReward::new(10, 50, true);

    // Perfect length
    let good = "This is about twenty five characters";
    let score = reward.score("prompt", good);
    assert!((score - 1.0).abs() < 0.001);

    // Too short
    let short = "Hi";
    let score = reward.score("prompt", short);
    assert!(score < 0.5);

    // Too long - 60 chars with max=50 gives penalty of 0.2, score ~0.9
    let long = "a".repeat(60);
    let score = reward.score("prompt", &long);
    assert!(
        (0.5..1.0).contains(&score),
        "Too long score {} should be in [0.5, 1.0)",
        score
    );
}

#[test]
fn test_json_schema_reward() {
    let reward = JsonSchemaReward::new(&["name", "value"]);

    let valid = r#"{"name": "test", "value": 42}"#;
    let score = reward.score("prompt", valid);
    assert!((score - 1.0).abs() < 0.001);

    let partial = r#"{"name": "test"}"#;
    let score = reward.score("prompt", partial);
    assert!((score - 0.5).abs() < 0.001);
}

#[test]
fn test_reward_registry() {
    let mut registry = RewardRegistry::new();
    registry.register_builtin("length", LengthReward::new(10, 100, true), 1.0);
    registry.register_builtin("xml", XMLFormatReward::new(&["answer"]), 1.0);

    let completion = "<answer>This is a good answer with proper length</answer>";
    let score = registry.score("prompt", completion);
    assert!(score > 0.8);
}

#[test]
fn test_combined_rewards_with_weights() {
    let mut registry = RewardRegistry::new();

    // Register tool use with weight 0.6
    registry.register_builtin("tool_use", ToolUseReward::new(&["search"], true), 0.6);

    // Register XML format with weight 0.4
    registry.register_builtin("xml", XMLFormatReward::new(&["result"]), 0.4);

    // Completion with both valid tool call and XML
    let completion = r#"<tool_call><name>search</name><arguments>{}</arguments></tool_call><result>Found it!</result>"#;
    let score = registry.score("prompt", completion);

    // Should be high score (both rewards satisfied)
    assert!(score > 0.8, "Score {} should be > 0.8", score);
}

#[test]
fn test_batch_scoring() {
    let mut registry = RewardRegistry::new();
    registry.register_builtin("length", LengthReward::new(5, 50, true), 1.0);

    let prompts: Vec<String> = vec!["p1".to_string(), "p2".to_string(), "p3".to_string()];
    let completions: Vec<String> = vec![
        "good length text".to_string(),
        "ab".to_string(),
        "also good completion here".to_string(),
    ];
    let scores = registry.score_batch(&prompts, &completions);

    assert_eq!(scores.len(), 3);
    assert!(
        (scores[0] - 1.0).abs() < 0.001,
        "Score[0] {} should be ~1.0",
        scores[0]
    ); // good length
    assert!(
        scores[1] < 1.0,
        "Score[1] {} should be < 1.0 (too short)",
        scores[1]
    ); // too short
    assert!(
        (scores[2] - 1.0).abs() < 0.001,
        "Score[2] {} should be ~1.0",
        scores[2]
    ); // good length
}

#[test]
fn test_partial_weight_combination() {
    let mut registry = RewardRegistry::new();

    // Only register one reward with weight 1.0
    registry.register_builtin("xml", XMLFormatReward::new(&["thinking", "answer"]), 1.0);

    // Partial match (only thinking tag)
    let partial = "<thinking>Let me think</thinking>";
    let score = registry.score("prompt", partial);
    assert!(
        (score - 0.5).abs() < 0.001,
        "Partial XML score {} should be ~0.5",
        score
    );
}

#[test]
fn test_registry_names() {
    let mut registry = RewardRegistry::new();
    registry.register_builtin("length", LengthReward::new(10, 100, true), 1.0);
    registry.register_builtin("xml", XMLFormatReward::new(&["answer"]), 1.0);

    let names = registry.names();
    assert_eq!(names.len(), 2);
    assert!(names.contains(&"length".to_string()));
    assert!(names.contains(&"xml".to_string()));
}

#[test]
fn test_empty_registry() {
    let registry = RewardRegistry::new();
    assert!(registry.is_empty());

    // Scoring with empty registry should return 0
    let score = registry.score("prompt", "completion");
    assert!((score - 0.0).abs() < 0.001);
}
