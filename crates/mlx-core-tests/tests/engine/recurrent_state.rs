mod tests {
    use mlx_core::engine::recurrent_state::{
        HYBRID_LIVE_STATE_UNITS, RecurrentStateTable, reconcile_hybrid_prefix,
    };

    #[test]
    fn live_table_caps_eight_units_and_keeps_rows_isolated() {
        assert_eq!(HYBRID_LIVE_STATE_UNITS, 8);
        let mut table = RecurrentStateTable::new(HYBRID_LIVE_STATE_UNITS);
        for seq in 1..=8u32 {
            assert!(table.can_insert_live(seq));
            table
                .insert_live(seq, u64::from(seq) * 10, vec![seq * 11])
                .unwrap();
        }
        assert_eq!(table.live_len(), 8);
        assert_eq!(table.live_bytes(), 360);
        for seq in 1..=8u32 {
            assert_eq!(table.live(seq), Some(&vec![seq * 11]));
        }
        assert!(!table.can_insert_live(9));
        assert!(table.insert_live(9, 90, vec![99]).is_err());
        assert!(table.can_insert_live(8), "a live row replaces itself");
        table.live_mut(1).unwrap().push(12);
        assert_eq!(table.live(1), Some(&vec![11, 12]));
        assert_eq!(table.live(2), Some(&vec![22]));
    }

    /// A finished or cancelled row frees its unit for the next one.
    #[test]
    fn a_released_unit_admits_the_next_row() {
        let mut table = RecurrentStateTable::new(HYBRID_LIVE_STATE_UNITS);
        for seq in 1..=8u32 {
            table.insert_live(seq, 10, seq).unwrap();
        }
        assert!(table.insert_live(9, 10, 9).is_err());
        assert!(table.remove_live(2));
        assert!(table.can_insert_live(9));
        table.insert_live(9, 10, 9).unwrap();
        assert!(table.insert_live(10, 10, 10).is_err());
        assert_eq!(table.take_live(3), Some(3));
        table.insert_live(10, 10, 10).unwrap();
        assert_eq!(table.live_len(), 8);
    }

    /// A plan that grants fewer lanes caps the table there.
    #[test]
    fn a_lowered_cap_refuses_rows_past_it() {
        let mut table = RecurrentStateTable::new(HYBRID_LIVE_STATE_UNITS);
        table.set_max_live_units(2);
        table.insert_live(1, 10, 1).unwrap();
        table.insert_live(2, 10, 2).unwrap();
        assert!(table.insert_live(3, 10, 3).is_err());
        assert_eq!(RecurrentStateTable::<u32>::new(0).max_live_units(), 1);
    }

    #[test]
    fn hybrid_hit_is_the_minimum_group_agreement() {
        assert_eq!(reconcile_hybrid_prefix(&[4096, 1024, 2048]), 1024);
        assert_eq!(reconcile_hybrid_prefix(&[]), 0);
    }
}
