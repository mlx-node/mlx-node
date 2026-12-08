use mlx_core::models::k2_horizon::model::normalize_k2_effort;

mod tests {
    use super::*;

    /// The generic layer's full effort vocabulary must project onto K2's
    /// three-tag set: render ctx, thinking budget, and the close token all
    /// read the normalized value, so a drift here desyncs the turn.
    #[test]
    fn test_normalize_k2_effort() {
        assert_eq!(normalize_k2_effort(Some("high")), Some("high".to_string()));
        assert_eq!(
            normalize_k2_effort(Some("medium")),
            Some("medium".to_string())
        );
        assert_eq!(normalize_k2_effort(Some("low")), Some("low".to_string()));
        // pi's "reasoning unset" sentinel and the minimal level both pick
        // the least thinking K2 can emit.
        assert_eq!(normalize_k2_effort(Some("none")), Some("low".to_string()));
        assert_eq!(
            normalize_k2_effort(Some("minimal")),
            Some("low".to_string())
        );
        // Over-ceiling levels clamp.
        assert_eq!(normalize_k2_effort(Some("xhigh")), Some("high".to_string()));
        assert_eq!(normalize_k2_effort(Some("max")), Some("high".to_string()));
        // Unset/foreign → None so the template's `default('high')` decides.
        assert_eq!(normalize_k2_effort(None), None);
        assert_eq!(normalize_k2_effort(Some("bogus")), None);
    }
}
