use mlx_core::models::privacy_filter::viterbi::{
    Calibration, build_transition_matrix, label_id, viterbi_decode,
};

mod tests {
    use super::*;

    fn id2label_fixture() -> Vec<String> {
        [
            "O",
            "B-account_number",
            "I-account_number",
            "E-account_number",
            "S-account_number",
            "B-private_address",
            "I-private_address",
            "E-private_address",
            "S-private_address",
            "B-private_date",
            "I-private_date",
            "E-private_date",
            "S-private_date",
            "B-private_email",
            "I-private_email",
            "E-private_email",
            "S-private_email",
            "B-private_person",
            "I-private_person",
            "E-private_person",
            "S-private_person",
            "B-private_phone",
            "I-private_phone",
            "E-private_phone",
            "S-private_phone",
            "B-private_url",
            "I-private_url",
            "E-private_url",
            "S-private_url",
            "B-secret",
            "I-secret",
            "E-secret",
            "S-secret",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    #[test]
    fn transition_legality_o_to_b_allowed() {
        let id2label = id2label_fixture();
        let t = build_transition_matrix(&id2label, &Calibration::default());
        let o = label_id(&id2label, "O");
        let b_email = label_id(&id2label, "B-private_email");
        assert!(
            t[o][b_email].is_finite(),
            "O → B-private_email should be finite"
        );
    }

    #[test]
    fn transition_legality_o_to_i_forbidden() {
        let id2label = id2label_fixture();
        let t = build_transition_matrix(&id2label, &Calibration::default());
        let o = label_id(&id2label, "O");
        let i_email = label_id(&id2label, "I-private_email");
        assert_eq!(
            t[o][i_email],
            f32::NEG_INFINITY,
            "O → I-private_email should be -inf"
        );
    }

    #[test]
    fn transition_legality_b_to_i_same_class_allowed_other_class_forbidden() {
        let id2label = id2label_fixture();
        let t = build_transition_matrix(&id2label, &Calibration::default());
        let b_email = label_id(&id2label, "B-private_email");
        let i_email = label_id(&id2label, "I-private_email");
        let i_phone = label_id(&id2label, "I-private_phone");
        assert!(
            t[b_email][i_email].is_finite(),
            "B-private_email → I-private_email should be finite"
        );
        assert_eq!(
            t[b_email][i_phone],
            f32::NEG_INFINITY,
            "B-private_email → I-private_phone should be -inf (cross-class)"
        );
    }

    #[test]
    fn calibration_bias_applied_to_inside_continue() {
        let cal = Calibration {
            transition_bias_inside_to_continue: 1.5,
            ..Calibration::default()
        };
        let t = build_transition_matrix(&id2label_fixture(), &cal);
        let b_email = label_id(&id2label_fixture(), "B-private_email");
        let i_email = label_id(&id2label_fixture(), "I-private_email");
        assert!((t[b_email][i_email] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn viterbi_decodes_known_trace() {
        let id2label = id2label_fixture();
        let n = id2label.len();
        let t = build_transition_matrix(&id2label, &Calibration::default());

        let o = label_id(&id2label, "O");
        let b_email = label_id(&id2label, "B-private_email");
        let i_email = label_id(&id2label, "I-private_email");
        let e_email = label_id(&id2label, "E-private_email");

        let target = [o, b_email, i_email, e_email, o];
        let mut emit: Vec<Vec<f32>> = vec![vec![0.0; n]; target.len()];
        for (t_idx, &lab) in target.iter().enumerate() {
            emit[t_idx][lab] = 10.0;
        }

        let path = viterbi_decode(&emit, &t);
        assert_eq!(path, target.to_vec());
    }
}
